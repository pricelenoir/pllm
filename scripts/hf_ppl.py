"""Reference perplexity from Hugging Face, on exactly the windows `pllm ppl` scores.

1. Tokenizes a text file with the HF tokenizer and writes the ids as raw little-endian int32 (FILE.i32), the input
   of `pllm ppl --tokens`. Both sides then score the same tokens, whatever our tokenizer does.
2. Runs HF in fp32 over non-overlapping windows of --ctx tokens, scoring the second half of each window (llama.cpp's
   convention), and prints PPL ± its standard error. pllm's bf16 PPL should match it to ~1e-4 relative: the same
   bf16 weights in fp32 math, only the summation order differs.

Usage:
  .venv/bin/python scripts/hf_ppl.py models/eval/wikitext-2/wikitext-2-raw/wiki.test.raw \
      [--out models/eval/wiki.test.i32] [--ctx 512] [--windows 32] [--model models/Qwen3-0.6B] [--no-eval]

Corpus: WikiText-2 (Merity et al. 2016, https://arxiv.org/abs/1609.07843), raw test split, as packaged by llama.cpp's
scripts/get-wikitext-2.sh: https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
"""
import argparse
import math

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--out", default="models/eval/wiki.test.i32")
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--no-eval", action="store_true", help="only write the token file")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.text, encoding="utf-8") as f:
        ids = tok(f.read(), add_special_tokens=False).input_ids
    np.asarray(ids, dtype="<i4").tofile(a.out)
    print(f"{len(ids)} tokens -> {a.out} ({len(ids) // a.ctx} windows of {a.ctx} available)")
    if a.no_eval:
        return

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    nll = []
    windows = min(a.windows, len(ids) // a.ctx)
    first = a.ctx // 2
    with torch.no_grad():
        for w in range(windows):
            x = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx]).unsqueeze(0)
            logp = torch.log_softmax(model(x).logits[0].double(), dim=-1)  # [ctx, vocab]
            # position j predicts token j+1; score j = first .. ctx-2 (pllm's eval.h does the same)
            for j in range(first, a.ctx - 1):
                nll.append(-float(logp[j, x[0, j + 1]]))
    n = len(nll)
    mean = sum(nll) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in nll) / (n - 1) / n)
    ppl = math.exp(mean)
    print(f"HF fp32: {windows} windows x {a.ctx}, {n} scored positions: PPL {ppl:.4f} ± {ppl * se:.4f}")


if __name__ == "__main__":
    main()
