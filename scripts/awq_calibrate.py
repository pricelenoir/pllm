"""AWQ: activation-aware weight scaling for int4. Writes the per-channel scales pllm applies at load.

The idea (Lin et al. 2023, https://arxiv.org/abs/2306.00978): a few input channels of each matrix carry large
activations, so rounding errors in their weights matter most. Scaling input channel j of W by s_j > 1 and the
activation x_j by 1/s_j leaves y = W x unchanged in exact arithmetic, but gives channel j finer quantization steps
relative to its weights (its group's scale is shared with smaller weights). With s_j = mean|x_j|^alpha, alpha in
[0, 1] trades protecting salient channels against coarsening the rest. alpha is chosen per matrix by a grid search
minimizing || X W^T - (X / s) Q(W s)^T ||^2 on calibration activations (alpha = 0 means no scaling, so AWQ never does
worse than plain quantization on the calibration sample).

The 1/s on the activations is folded into whatever produces them, so it costs nothing at run time:
  q/k/v_proj  input = input_layernorm(x)            -> divide input_layernorm.weight by s
  gate/up     input = post_attention_layernorm(x)   -> divide post_attention_layernorm.weight by s
  down_proj   input = silu(gate) * up               -> divide up_proj's output rows by s
  lm_head     input = model.norm(x)                 -> divide model.norm.weight by s (pllm's lm_head is an untied copy)
  o_proj is skipped: its input comes from v_proj through attention, and with GQA one v head feeds two query heads,
  so a per-channel scale can't be folded exactly (llm-awq skips it for the same reason when shapes differ:
  https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py).

Calibration text: WikiText-2 train (evaluation uses the test split, so nothing leaks). Grid search uses plain
16-level rounding (fast); pllm's final quantization adds the clipping search on top.

Usage:
  .venv/bin/python scripts/awq_calibrate.py [--group 32] [--out models/awq/qwen3-0.6b-int4-g32.safetensors]
      [--model models/Qwen3-8B --device cuda --dtype bfloat16]   # 8B on a 24 GB GPU
      [--eval]   # also score fake-quantized models on 8 test windows (KL vs bf16), with and without AWQ
"""
import argparse
import importlib.util
import math
import os

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("quant_explore", os.path.join(HERE, "quant_explore.py"))
qe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qe)

ALPHAS = np.arange(0.0, 1.0001, 0.05)


def rtn16(w, group):  # 16-level round-to-nearest, the grid search's fast stand-in for pllm's quantizer
    rows, k = w.shape
    g = w.reshape(rows, k // group, group)
    m = torch.gather(g, -1, g.abs().argmax(-1, keepdim=True))
    s = torch.where(m == 0, torch.ones_like(m), m / -8.0)
    return ((g / s).round().clamp(-8, 7) * s).reshape(rows, k)


def best_scale(weights, x, group):
    """weights: [out, in] matrices that read the same input, x: [tokens, in] calibration activations.
    Returns (s [in], alpha, loss ratio vs alpha=0)."""
    device = weights[0].device
    x = x.to(device, torch.float32)
    slices = [c for w in weights for c in w.split(8192)]  # in fp32 a slice at a time: an 8B model's lm_head is 2.5 GB
    mean_abs = x.abs().mean(0).clamp_min(1e-8)
    best, losses = None, []
    for a in ALPHAS:
        s = mean_abs.pow(float(a))
        s = s / (s.max() * s.min()).sqrt()  # center the scales around 1 (llm-awq does the same)
        loss = 0.0  # summed over the outputs: the mean's order is the same
        for c in slices:
            w = c.float()
            loss += float(((x / s) @ rtn16(w * s, group).T - x @ w.T).pow(2).sum())
        losses.append(loss)
        if best is None or loss < best[1]:
            best = (s, loss, float(a))
    return best[0], best[2], best[1] / losses[0]


def apply_scales(model, scales):
    """Folds the scales into the HF model exactly as pllm does at load (for --eval)."""
    with torch.no_grad():
        for l, layer in enumerate(model.model.layers):
            s = scales[f"model.layers.{l}.attn.awq_scale"]
            for p in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                p.weight.mul_(s)
            layer.input_layernorm.weight.div_(s)
            s = scales[f"model.layers.{l}.mlp.awq_scale"]
            layer.mlp.gate_proj.weight.mul_(s)
            layer.mlp.up_proj.weight.mul_(s)
            layer.post_attention_layernorm.weight.div_(s)
            s = scales[f"model.layers.{l}.down.awq_scale"]
            layer.mlp.down_proj.weight.mul_(s)
            layer.mlp.up_proj.weight.div_(s[:, None])
        s = scales["lm_head.awq_scale"]
        model.lm_head.weight.mul_(s)
        model.model.norm.weight.div_(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--calib", default="models/eval/wikitext-2/wikitext-2-raw/wiki.train.raw")
    ap.add_argument("--calib-tokens", type=int, default=16384)
    ap.add_argument("--sample", type=int, default=512, help="calibration tokens kept per matrix for the grid search")
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    out = a.out or f"models/awq/{os.path.basename(a.model).lower()}-int4-g{a.group}.safetensors"

    tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.calib, encoding="utf-8") as f:
        ids = tok(f.read(1 << 22), add_special_tokens=False).input_ids[: a.calib_tokens]  # first ~4 MB is plenty
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).eval().to(a.device)
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())  # untie (pllm: separate copy)

    # Record each matrix group's input: running mean|x| over all tokens, plus a random sample of rows for the search.
    sites = {}
    keep = torch.randperm(len(ids))[: a.sample]
    def hook(name):
        def f(_m, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).detach()
            sites.setdefault(name, []).append(x[sel].cpu())  # only this window's sampled rows, to bound the memory
        return f
    hooks = []
    for l, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(hook(f"model.layers.{l}.attn")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(hook(f"model.layers.{l}.mlp")))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(hook(f"model.layers.{l}.down")))
    hooks.append(model.lm_head.register_forward_pre_hook(hook("lm_head")))
    with torch.no_grad():
        for w in range(len(ids) // 512):
            sel = (keep[(keep >= w * 512) & (keep < (w + 1) * 512)] - w * 512).to(a.device)
            model(torch.tensor(ids[w * 512:(w + 1) * 512], device=a.device).unsqueeze(0))
    for h in hooks:
        h.remove()

    scales, report = {}, []
    with torch.no_grad():
        for l, layer in enumerate(model.model.layers):
            groups = {
                f"model.layers.{l}.attn": [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight,
                                           layer.self_attn.v_proj.weight],
                f"model.layers.{l}.mlp": [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight],
                f"model.layers.{l}.down": [layer.mlp.down_proj.weight],
            }
            for name, w in groups.items():
                s, alpha, ratio = best_scale(w, torch.cat(sites[name]), a.group)
                scales[f"{name}.awq_scale"] = s.float().cpu().contiguous()
                report.append((name, alpha, ratio))
        s, alpha, ratio = best_scale([model.lm_head.weight], torch.cat(sites["lm_head"])[:256], a.group)
        scales["lm_head.awq_scale"] = s.float().cpu().contiguous()
        report.append(("lm_head", alpha, ratio))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_file(scales, out, metadata={"group": str(a.group), "alphas": "0:1:0.05", "calib_tokens": str(len(ids))})
    alphas = [r[1] for r in report]
    print(f"wrote {out}: {len(scales)} scale vectors; alpha mean {np.mean(alphas):.2f} (min {min(alphas):.2f}, "
          f"max {max(alphas):.2f}); calibration loss vs no scaling: mean {np.mean([r[2] for r in report]):.3f}x")

    del model, sites  # free ~2.5 GB before the evaluation loads its own copies
    if a.eval:  # fake-quantized KL on the test split, as quant_explore.py measures it
        test_ids = np.fromfile("models/eval/wiki.test.i32", dtype="<i4").tolist()
        ctx, windows = 512, 8
        base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
        base.lm_head.weight = torch.nn.Parameter(base.lm_head.weight.detach().clone())
        ref = qe.logprobs(base, test_ids, ctx, windows)
        scheme = "mse16_g32" if a.group == 32 else "mse16_g64"
        for use_awq in (False, True):
            m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
            m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())
            if use_awq:
                apply_scales(m, scales)
            with torch.no_grad():
                for _, mod in m.named_modules():
                    if isinstance(mod, torch.nn.Linear):
                        mod.weight.copy_(qe.fake_quant(mod.weight.detach().clone(), scheme))
            test = qe.logprobs(m, test_ids, ctx, windows)
            del m
            kl = np.mean([float((r.exp() * (r - q)).sum(-1).mean()) for r, q in zip(ref, test)])
            print(f"  {scheme}{' + AWQ' if use_awq else '      '}: KL {kl:.4f} (8 test windows)", flush=True)


if __name__ == "__main__":
    main()
