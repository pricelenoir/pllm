#!/usr/bin/env bash
# Does a request's output depend on the load? Runs N requests together, then each one alone, and compares the generated
# tokens request by request. The vLLM version is bench/vllm_determinism.py; both write the same JSONL, compared by
# bench/compare_tokens.py.
#
# Usage: bench/determinism_check.sh PROMPTS_FILE [requests=16] [max_tokens=64] [extra `pllm run` args...]
#   e.g. bench/determinism_check.sh prompts.txt 16 64 --temperature 0.8 --top-p 0.95   (sampled; seeds per request)
#        bench/determinism_check.sh prompts.txt 16 64 --ctx 512    (a small KV pool forces preemptions)
# PLLM=path overrides the binary (default build/cpu/pllm). Exits 1 if any request differs.
set -euo pipefail
cd "$(dirname "$0")/.."
PROMPTS=$1
N=${2:-16}
T=${3:-64}
shift $(($# < 3 ? $# : 3))
PLLM=${PLLM:-build/cpu/pllm}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
common=(run --prompts "$PROMPTS" --requests "$N" --max-tokens "$T" --ignore-eos --quiet "$@")

echo "batch: $N requests at once"
"$PLLM" "${common[@]}" --max-running "$N" --out "$W/batch.jsonl" 2>&1 | tail -1
echo "solo: each request alone"
for i in $(seq 0 $((N - 1))); do
  "$PLLM" "${common[@]}" --only "$i" --out "$W/solo_$i.jsonl" >/dev/null 2>"$W/err" || { cat "$W/err" >&2; exit 1; }
done
cat "$W"/solo_*.jsonl >"$W/solo.jsonl"
python3 bench/compare_tokens.py "$W/batch.jsonl" "$W/solo.jsonl"
