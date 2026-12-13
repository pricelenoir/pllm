#!/usr/bin/env bash
# Prefix cache on vs off on the CPU: the demo prompts behind a shared system prompt, one new request
# every 4 steps, 32 tokens each. Usage: bench/prefix_bench.sh [runs=5] [threads=6]. Requires build/cpu.
# Interleaves on/off within each run so background load hits both alike. Prints medians.
set -euo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-5}
THREADS=${2:-6}
S=build/cpu/pllm
median() { sort -n | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'; }
one() {  # one [extra flags] -> "tok_s ttft hit_rate"
  local out
  out=$("$S" run --prompts demo/prompts.txt --system-file demo/system.txt --max-tokens 32 --ignore-eos --stagger 4 \
    --quiet --threads "$THREADS" "$@" 2>&1 >/dev/null)
  echo "$(sed -nE 's/.* = ([0-9.]+) tok\/s \| mean TTFT ([0-9.]+) s.*/\1 \2/p' <<<"$out")" \
       "$(sed -nE 's/.*hit rate ([0-9]+)%.*/\1/p' <<<"$out")"
}
on_tps=""; on_ttft=""; off_tps=""; off_ttft=""; hit=""
for i in $(seq "$RUNS"); do
  read -r t f h <<<"$(one)"; on_tps+="$t "; on_ttft+="$f "; hit+="$h "
  read -r t f <<<"$(one --no-prefix-cache)"; off_tps+="$t "; off_ttft+="$f "
done
m() { echo $1 | tr ' ' '\n' | median; }
echo "## prefix cache, 12 requests, stagger 4, 32 tok each, threads=$THREADS (median of $RUNS; load avg: $(uptime | sed 's/.*averages*: //'))"
echo "on : tok_s=$(m "$on_tps") ttft_s=$(m "$on_ttft") hit_rate=$(m "$hit")%   runs: $on_tps| $on_ttft"
echo "off: tok_s=$(m "$off_tps") ttft_s=$(m "$off_ttft")                runs: $off_tps| $off_ttft"
