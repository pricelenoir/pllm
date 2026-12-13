#!/usr/bin/env bash
# Single-request CPU benchmarks: decode by thread count, tracing overhead, int8 vs bf16, prefill. Usage: bench/cpu_bench.sh [runs=5]
# Requires: build/cpu and build/cpu-traced built (cmake --preset X && cmake --build --preset X).
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-5}
MODEL=models/Qwen3-0.6B
PROMPT="The history of computing began with mechanical calculators"
LONG=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog.']*26))")  # ~260 tokens

run() {  # run <binary> <args...>  -> prints the [pllm] stats line
  "$@" 2>&1 >/dev/null | grep -m1 '^\[pllm\] load'  # first line: prefill + decode (the second is the engine summary)
}
median() { sort -n | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'; }
decode_of() { sed -E 's/.*decode ([0-9.]+) tok\/s.*/\1/'; }
prefill_of() { sed -E 's/.*\(([0-9.]+) tok\/s\).*/\1/'; }

echo "## decode, 128 tokens, greedy, --ignore-eos (median of $RUNS)"
for t in 1 2 4 6 8; do
  v=$(for i in $(seq "$RUNS"); do run build/cpu/pllm run --model $MODEL --prompt "$PROMPT" --max-tokens 128 --ignore-eos --quiet --threads $t | decode_of; done | median)
  echo "threads=$t decode_tok_s=$v"
done

echo "## tracing overhead, 6 threads, 128 tokens (median of $RUNS, interleaved runs)"
mkdir -p traces
a=(); b=()
for i in $(seq "$RUNS"); do
  a+=("$(run build/cpu/pllm run --model $MODEL --prompt "$PROMPT" --max-tokens 128 --ignore-eos --quiet --threads 6 | decode_of)")
  b+=("$(run build/cpu-traced/pllm run --model $MODEL --prompt "$PROMPT" --max-tokens 128 --ignore-eos --quiet --threads 6 --trace traces/bench.json | decode_of)")
done
echo "cpu        decode_tok_s=$(printf '%s\n' "${a[@]}" | median)  runs: ${a[*]}"
echo "cpu-traced decode_tok_s=$(printf '%s\n' "${b[@]}" | median)  runs: ${b[*]}"

echo "## int8 vs bf16 weights, 6 threads (median of $RUNS, interleaved runs)"
decode_bf16=(); decode_int8=(); prefill_bf16=(); prefill_int8=()
for i in $(seq "$RUNS"); do
  decode_bf16+=("$(run build/cpu/pllm run --model $MODEL --prompt "$PROMPT" --max-tokens 128 --ignore-eos --quiet --threads 6 --weights bf16 | decode_of)")
  decode_int8+=("$(run build/cpu/pllm run --model $MODEL --prompt "$PROMPT" --max-tokens 128 --ignore-eos --quiet --threads 6 --weights int8 | decode_of)")
  prefill_bf16+=("$(run build/cpu/pllm run --model $MODEL --prompt "$LONG" --max-tokens 2 --ignore-eos --quiet --threads 6 --weights bf16 | prefill_of)")
  prefill_int8+=("$(run build/cpu/pllm run --model $MODEL --prompt "$LONG" --max-tokens 2 --ignore-eos --quiet --threads 6 --weights int8 | prefill_of)")
done
echo "bf16 decode_tok_s=$(printf '%s\n' "${decode_bf16[@]}" | median) prefill_tok_s=$(printf '%s\n' "${prefill_bf16[@]}" | median)  decode runs: ${decode_bf16[*]}"
echo "int8 decode_tok_s=$(printf '%s\n' "${decode_int8[@]}" | median) prefill_tok_s=$(printf '%s\n' "${prefill_int8[@]}" | median)  decode runs: ${decode_int8[*]}"

echo "## prefill, ~260-token prompt, 6 threads (median of $RUNS)"
v=$(for i in $(seq "$RUNS"); do run build/cpu/pllm run --model $MODEL --prompt "$LONG" --max-tokens 2 --ignore-eos --quiet --threads 6 | prefill_of; done | median)
echo "prefill_tok_s=$v"
