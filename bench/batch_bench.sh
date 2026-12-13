#!/usr/bin/env bash
# Continuous-batching throughput on the CPU: B concurrent requests, 64 generated tokens each.
# Usage: bench/batch_bench.sh [runs=3] [threads=6]. Requires build/cpu. Prints aggregate tok/s per B (median),
# plus single-stream decode and ~260-token prefill for reference. Interleaves B values within each run so slow
# background load hits all of them alike.
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-3}
THREADS=${2:-6}
MODEL=models/Qwen3-0.6B
PROMPT="The history of computing began with mechanical calculators"
LONG=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog.']*26))")  # ~260 tokens
S=build/cpu/pllm
median() { sort -n | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'; }
one() {  # one <requests> -> aggregate tok/s
  if [ "$1" = 1 ]; then
    "$S" run --model $MODEL --prompt "$PROMPT" --max-tokens 64 --ignore-eos --quiet --threads "$THREADS" 2>&1 >/dev/null |
      sed -nE 's/.*decode ([0-9.]+) tok\/s.*/\1/p'
  else
    "$S" run --model $MODEL --prompt "$PROMPT" --max-tokens 64 --ignore-eos --quiet --threads "$THREADS" --requests "$1" 2>&1 >/dev/null |
      sed -nE 's/.* = ([0-9.]+) tok\/s.*/\1/p'
  fi
}
BS=(1 2 4 8 16)
res=("" "" "" "" "")  # one space-separated list per B (bash 3.2 has no associative arrays)
for i in $(seq "$RUNS"); do for j in 0 1 2 3 4; do res[$j]+="$(one "${BS[$j]}") "; done; done
echo "## batched decode, 64 tokens/request, threads=$THREADS (median of $RUNS; load avg: $(uptime | sed 's/.*averages*: //'))"
for j in 0 1 2 3 4; do echo "requests=${BS[$j]} tok_s=$(echo ${res[$j]} | tr ' ' '\n' | median)  runs: ${res[$j]}"; done
p=$(for i in $(seq "$RUNS"); do "$S" run --model $MODEL --prompt "$LONG" --max-tokens 2 --ignore-eos --quiet --threads "$THREADS" 2>&1 >/dev/null |
  sed -nE 's/.*\(([0-9.]+) tok\/s\).*/\1/p'; done | median)
echo "## prefill ~260 tokens: tok_s=$p"
