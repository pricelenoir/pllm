#!/usr/bin/env bash
# Type-checks pllm's CUDA code on a machine without the CUDA toolkit (e.g. a Mac):
#   1. src/kernels/cuda/backend.cu, device side (sm_89) and host side, with clang's CUDA front end against the
#      stub SDK in tests/cuda_stub/ (-fsyntax-only: nothing is generated or linked);
#   2. the host C++ that instantiates Qwen3<CudaBackend> (model, CLI, CUDA tests) with PLLM_CUDA=1.
# This catches syntax and type errors only. It isn't nvcc and runs nothing: `cmake --preset cuda && ctest --preset cuda`
# on a machine with an NVIDIA GPU is the test.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-clang++}
GTEST_INC=$(ls -d build/*/_deps/googletest-src/googletest/include 2>/dev/null | head -1 || true)
# .cu files compile as C++20 (nvcc 12.x max); everything else is C++23.
common=(-Isrc -Itests -DPLLM_CUDA=1 -DPLLM_METAL=0 -DPLLM_TRACE=0 -DPLLM_SOURCE_DIR=\"$PWD\" -Wall -Wextra)
cuda=(-x cuda --cuda-gpu-arch=sm_89 -nocudainc -nocudalib -Itests/cuda_stub -fsyntax-only)

echo "[1/3] backend.cu, device side (sm_89)"
$CXX -std=c++20 "${common[@]}" "${cuda[@]}" --cuda-device-only src/kernels/cuda/backend.cu
echo "[2/3] backend.cu, host side"
$CXX -std=c++20 "${common[@]}" "${cuda[@]}" --cuda-host-only src/kernels/cuda/backend.cu
echo "[3/3] host C++ with PLLM_CUDA=1"
for f in src/model/qwen3.cpp tools/pllm_main.cpp tools/serve.cpp bench/cuda_bench.cpp; do $CXX -std=c++23 "${common[@]}" -fsyntax-only "$f"; done
if [[ -n "$GTEST_INC" ]]; then
  for f in tests/golden/test_cuda_golden.cpp tests/unit/test_cuda_ops.cpp; do
    [[ -f "$f" ]] && $CXX -std=c++23 "${common[@]}" -isystem "$GTEST_INC" -fsyntax-only "$f"
  done
fi
echo "OK: CUDA code type-checks (nothing was run)"
