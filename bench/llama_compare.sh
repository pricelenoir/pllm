#!/usr/bin/env bash
# pllm vs llama.cpp on this machine, CPU only. Usage: bench/llama_compare.sh [rounds=3]
#
# Setup (once):
#   llama.cpp source release in .cache/llama.cpp, built CPU-only so both engines run their own NEON kernels:
#     cmake -S .cache/llama.cpp -B .cache/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF
#     cmake --build .cache/llama.cpp/build -j 4 --target llama-bench llama-quantize llama-batched-bench llama-perplexity
#   GGUF files (convert_hf_to_gguf.py needs `sentencepiece` in .venv), every matrix in one format (--pure, like pllm):
#     PYTHONPATH=.cache/llama.cpp/gguf-py:.cache/llama.cpp .venv/bin/python .cache/llama.cpp/convert_hf_to_gguf.py \
#         models/Qwen3-0.6B --outtype f16 --outfile models/gguf/qwen3-0.6b-f16.gguf
#     .cache/llama.cpp/build/bin/llama-quantize --pure models/gguf/qwen3-0.6b-f16.gguf models/gguf/qwen3-0.6b-q8_0-pure.gguf Q8_0
#     (same for Q4_0)
#
# Rounds alternate the two engines so thermal throttling hits both alike. Format pairs (same or near-same bytes):
# pllm bf16 / llama F16, pllm int8 / Q8_0, pllm int4 g32 + AWQ / Q4_0. 6 threads everywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
ROUNDS=${1:-3}
LB=.cache/llama.cpp/build/bin
G=models/gguf
MODEL=models/Qwen3-0.6B
AWQ=models/awq/qwen3-0.6b-int4-g32.safetensors
PROMPT="The history of computing began with mechanical calculators"
LONG=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog.']*26))")  # ~260 tokens
GGUF=("$G/qwen3-0.6b-f16.gguf" "$G/qwen3-0.6b-q8_0-pure.gguf" "$G/qwen3-0.6b-q4_0-pure.gguf")
PLLM=("--weights bf16" "--weights int8" "--weights int4 --awq $AWQ")
NAMES=(bf16/F16 int8/Q8_0 int4/Q4_0)

median() { sort -n | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}'; }
pllm_stat() {  # pllm_stat <decode|prefill> <prompt> <max-tokens> <format args...>
  local what=$1 prompt=$2 n=$3; shift 3
  local line
  line=$(build/cpu/pllm run --model $MODEL --prompt "$prompt" --max-tokens "$n" --ignore-eos --quiet --threads 6 "$@" 2>&1 >/dev/null | grep -m1 '^\[pllm\] load')
  [[ -n $line ]] || { echo MISSING; return; }
  if [[ $what == decode ]]; then sed -E 's/.*decode ([0-9.]+) tok\/s.*/\1/' <<<"$line"; else sed -E 's/.*\(([0-9.]+) tok\/s\).*/\1/' <<<"$line"; fi
}
llama_stat() {  # llama_stat <gguf> <-p 256 -n 0 | -p 0 -n 128>  -> t/s (one llama-bench run of 1 repetition)
  local m=$1; shift
  "$LB/llama-bench" -m "$m" -t 6 -r 1 -o csv "$@" 2>/dev/null | tail -1 | awk -F, '{gsub(/"/,"",$NF); print $(NF-1)}' | tr -d '"'
}

OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT
for r in $(seq "$ROUNDS"); do
  for i in 0 1 2; do
    # shellcheck disable=SC2206
    args=(${PLLM[$i]})
    echo "d_dec_$i $(pllm_stat decode "$PROMPT" 128 "${args[@]}")" >>"$OUT"
    echo "l_dec_$i $(llama_stat "${GGUF[$i]}" -p 0 -n 128)" >>"$OUT"
    echo "d_pre_$i $(pllm_stat prefill "$LONG" 2 "${args[@]}")" >>"$OUT"
    echo "l_pre_$i $(llama_stat "${GGUF[$i]}" -p 256 -n 0)" >>"$OUT"
  done
  echo "round $r done (load: $(sysctl -n vm.loadavg))" >&2
done
runs() { awk -v k="$1" '$1 == k {printf "%s ", $2}' "$OUT"; }
med() { awk -v k="$1" '$1 == k {print $2}' "$OUT" | median; }

echo "## single-stream decode (128 tokens) and prefill (~256 tokens), tok/s, median of $ROUNDS rounds, 6 threads"
printf '%-11s %12s %12s %7s | %12s %13s %7s\n' format pllm_decode llama_decode ratio pllm_prefill llama_prefill ratio
for i in 0 1 2; do
  dd=$(med d_dec_$i); ld=$(med l_dec_$i); dp=$(med d_pre_$i); lp=$(med l_pre_$i)
  printf '%-11s %12.1f %12.1f %7.2f | %12.1f %13.1f %7.2f\n' "${NAMES[$i]}" "$dd" "$ld" "$(echo "$dd / $ld" | bc -l)" \
    "$dp" "$lp" "$(echo "$dp / $lp" | bc -l)"
  echo "  runs: pllm decode $(runs d_dec_$i)| llama decode $(runs l_dec_$i)| pllm prefill $(runs d_pre_$i)| llama prefill $(runs l_pre_$i)"
done
