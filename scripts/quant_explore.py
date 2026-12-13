"""Compare 4-bit weight quantization schemes by KL divergence from the unquantized model.

Fast iteration in PyTorch before committing a format to C++: every Linear weight (and the lm_head, untied from the
embedding so the lookup stays exact) is replaced by its quantize-then-dequantize version ("fake quantization"), and
the model is scored on the same WikiText-2 windows as `pllm ppl` (second half of each 512-token window). This is
weight-only; pllm's CPU path also quantizes activations to int8, which adds ~0.001 of KL: small next to
the differences between int4 schemes, so the ranking carries over. Final numbers come from `pllm ppl`.

Usage: .venv/bin/python scripts/quant_explore.py [--tokens models/eval/wiki.test.i32] [--windows 8] [--schemes a,b]

Schemes ("g" = weights per scale):
  rtn_g64      symmetric, scale = max|w|/7, q in [-7, 7], round to nearest (pllm's first int4)
  rtn16_g64    16 levels: scale = w_absmax_signed / -8, q in [-8, 7] (llama.cpp Q4_0's trick)
  mse_g64      symmetric [-7, 7], scale searched per group to minimize squared error (clips outliers),
               then refit by least squares: s = sum(w q) / sum(q^2)  (cf. llama.cpp make_qx_quants)
  rtn_g32, mse_g32   the same with 32-weight groups (+0.0625 bytes per weight for the extra fp32 scales)
  mse16_g64, mse16_g32  16 levels [-8, 7] (as rtn16) + the clipping search of mse
  asym_g64     min/max with a zero point, 16 levels (llama.cpp Q4_1-like; needs a second number per group)
Sources: llama.cpp ggml-quants.c (quantize_row_q4_0/q4_1, make_qx_quants):
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c
"""
import argparse
import math

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def fake_quant(w, scheme):
    group = 32 if scheme.endswith("g32") else 64
    rows, k = w.shape
    g = w.reshape(rows, k // group, group).double()
    if scheme.startswith("rtn16"):
        idx = g.abs().argmax(-1, keepdim=True)
        s = torch.gather(g, -1, idx) / -8.0  # signed: the largest-magnitude weight maps to exactly -8
        s = torch.where(s == 0, torch.ones_like(s), s)
        q = (g / s).round().clamp(-8, 7)
        return (q * s).reshape(rows, k).to(w.dtype)
    if scheme.startswith("asym"):
        lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
        s = ((hi - lo) / 15).clamp_min(1e-12)
        q = ((g - lo) / s).round().clamp(0, 15)
        return (q * s + lo).reshape(rows, k).to(w.dtype)
    if scheme.startswith("mse16"):  # 16 levels [-8, 7] + clipping search: candidate s = a * (signed absmax) / -8
        idx = g.abs().argmax(-1, keepdim=True)
        m = torch.gather(g, -1, idx)
        m = torch.where(m == 0, torch.full_like(m, 1e-12), m)
        best_err = torch.full_like(m, float("inf"))
        best = torch.zeros_like(g)
        for a in np.arange(0.50, 1.0001, 0.025):
            s = m * a / -8
            q = (g / s).round().clamp(-8, 7)
            deq = q * s
            err = ((g - deq) ** 2).sum(-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best = torch.where(better, deq, best)
        return best.reshape(rows, k).to(w.dtype)
    mx = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    if scheme.startswith("rtn"):
        s = mx / 7
        return ((g / s).round().clamp(-7, 7) * s).reshape(rows, k).to(w.dtype)
    # mse: try clipping factors, refit the scale by least squares, keep the best per group
    best_err = torch.full_like(mx, float("inf"))
    best = torch.zeros_like(g)
    for a in np.arange(0.50, 1.0001, 0.025):
        s = mx * a / 7
        q = (g / s).round().clamp(-7, 7)
        s2 = ((g * q).sum(-1, keepdim=True) / (q * q).sum(-1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12)
        q = (g / s2).round().clamp(-7, 7)
        deq = q * s2
        err = ((g - deq) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, deq, best)
    return best.reshape(rows, k).to(w.dtype)


def logprobs(model, ids, ctx, windows):
    out = []
    with torch.no_grad():
        for w in range(windows):
            x = torch.tensor(ids[w * ctx:(w + 1) * ctx]).unsqueeze(0)
            out.append(torch.log_softmax(model(x).logits[0, ctx // 2:ctx - 1].double(), -1))  # scored positions
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--tokens", default="models/eval/wiki.test.i32")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--schemes", default="rtn_g64,rtn16_g64,mse_g64,rtn_g32,mse_g32,asym_g64")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ids = np.fromfile(a.tokens, dtype="<i4").tolist()
    targets = [torch.tensor(ids[w * a.ctx + a.ctx // 2 + 1:(w + 1) * a.ctx]) for w in range(a.windows)]

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())  # untie: lookup stays exact
    original = {n: m.weight.detach().clone() for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    ref = logprobs(model, ids, a.ctx, a.windows)
    ref_nll = -sum(float(r.gather(1, t[:, None]).sum()) for r, t in zip(ref, targets)) / sum(len(t) for t in targets)
    print(f"bf16 reference: PPL {math.exp(ref_nll):.4f} on {a.windows} windows")

    for scheme in a.schemes.split(","):
        with torch.no_grad():
            for n, m in model.named_modules():
                if isinstance(m, torch.nn.Linear):
                    m.weight.copy_(fake_quant(original[n], scheme))
        test = logprobs(model, ids, a.ctx, a.windows)
        kl = [float((r.exp() * (r - q)).sum(-1).mean()) for r, q in zip(ref, test)]
        nll = -sum(float(q.gather(1, t[:, None]).sum()) for q, t in zip(test, targets)) / sum(len(t) for t in targets)
        top = sum(int((r.argmax(-1) == q.argmax(-1)).sum()) for r, q in zip(ref, test)) / sum(len(t) for t in targets)
        print(f"{scheme:10s} KL {np.mean(kl):.4f}  PPL {math.exp(nll):.4f} ({100 * (math.exp(nll - ref_nll) - 1):+.1f}%)"
              f"  same top {100 * top:.1f}%", flush=True)


if __name__ == "__main__":
    main()
