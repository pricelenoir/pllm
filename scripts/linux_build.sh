#!/usr/bin/env bash
# Builds and tests pllm's CPU path on Linux in a fresh Ubuntu 24.04 container.
#
#   scripts/linux_build.sh [platform=linux/amd64] [compiler=clang|gcc] [tests=unit|all]
#
# linux/amd64 compiles the portable (non-NEON) kernel paths that macOS never builds; on an Apple silicon Mac it runs
# under emulation (slow). linux/arm64 runs natively there and builds NEON without the `sdot` extension (`-march`
# defaults to armv8-a).
# The build uses a snapshot of the source (copied to a temp dir first, so the repo can be edited while it runs),
# mounted read-only at /src; models/ is mounted read-only at /src/models for the golden tests. The build lives inside
# the container.
set -euo pipefail
cd "$(dirname "$0")/.."
PLATFORM=${1:-linux/amd64}
COMPILER=${2:-clang}
TESTS=${3:-unit}
JOBS=${JOBS:-4}

if [[ $COMPILER == clang ]]; then
  PKGS="clang-18 libc++-18-dev libc++abi-18-dev"
  ENV="CC=clang-18 CXX=clang++-18 CXXFLAGS=-stdlib=libc++ LDFLAGS=-stdlib=libc++"
else
  PKGS="gcc-14 g++-14"
  ENV="CC=gcc-14 CXX=g++-14"
fi
FILTER=$([[ $TESTS == all ]] && echo "" || echo "echo '(golden tests skipped: pass all as the 3rd argument)'; exit 0;")

SNAP=$(mktemp -d)
trap 'rm -rf "$SNAP"' EXIT
rsync -a --exclude build --exclude .venv --exclude models --exclude .cache --exclude traces ./ "$SNAP"/
mkdir -p "$SNAP/models"

docker run --rm --platform "$PLATFORM" -v "$SNAP":/src:ro -v "$PWD/models":/src/models:ro -w /tmp ubuntu:24.04 bash -c "
  set -euo pipefail
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq cmake make git ca-certificates $PKGS > /dev/null
  echo \"== \$(uname -m), \$($ENV bash -c '\$CXX --version' | head -1), cmake \$(cmake --version | head -1 | cut -d' ' -f3)\"
  env $ENV cmake -S /src -B /tmp/build -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log || { cat /tmp/configure.log; exit 1; }
  cmake --build /tmp/build -j $JOBS > /tmp/build.log 2>&1 || { grep -A5 error /tmp/build.log | head -60; echo 'BUILD FAILED'; exit 1; }
  grep 'warning: ' /tmp/build.log | grep -v googletest | head -40 || true
  /tmp/build/unit_tests 2>&1 | grep -E 'FAILED|PASSED|Failure' | head -20
  $FILTER
  /tmp/build/golden_tests 2>&1 | grep -E 'FAILED|PASSED|Failure|SKIPPED' | head -20
"
