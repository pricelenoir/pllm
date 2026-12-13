#!/usr/bin/env python3
"""Dump Hugging Face reference activations for pllm's golden tests.

Runs Qwen3 with the eager attention implementation (the most literal PyTorch code path) and saves,
per test case, a safetensors file in tests/golden/data/ (all tensors stored as f32/i32 regardless of --dtype):

  --dtype fp32 (default) -> <case>.safetensors       the reference for pllm's CPU and CUDA paths (both
                                                      compute in fp32 with bf16 weights)
  --dtype bf16           -> <case>_bf16.safetensors  HF computing in bf16, for comparison.
                                                      Prints how far bf16 drifts from the fp32 golden.
  --device cuda          run HF on a GPU (bf16 results differ between CPU and GPU kernels; generate the bf16
                         golden on the same kind of device you will compare against)


  tokens             int32 [T]           prompt token ids
  hidden             f32   [L+1, T, H]   hidden[0] = embeddings, hidden[i] = output of decoder layer i-1
                                         (captured with forward hooks, i.e. BEFORE the final norm)
  final_norm         f32   [T, H]        output of model.norm
  logits_last        f32   [V]           logits of the last prompt position
  greedy             int32 [N]           greedy continuation (HF generate, do_sample=False)
  l0.*               f32                 layer-0 intermediates (see LAYER0_KEYS below), only for the
                                         "basic" case, so per-op bugs are easy to localize

Usage:  .venv/bin/python scripts/dump_golden.py [--model models/Qwen3-0.6B] [--n 32] [--dtype fp32|bf16] [--device cpu|cuda] [--only sys_a,sys_b]
"""
import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Test cases: (name, text, dump layer-0 intermediates?)
CASES = [
    ("basic", "The capital of France is Paris. The capital of Japan is", True),
    # Chat-formatted prompt: exercises special tokens in the tokenizer and a longer greedy run.
    ("chat",
     "<|im_start|>user\nWrite a haiku about memory bandwidth.<|im_end|>\n"
     "<|im_start|>assistant\n<think>\n\n</think>\n\n", False),
    # Prefix cache: two chats sharing a long system prompt, so the second can reuse the first's pages.
    ("sys_a", None, False),
    ("sys_b", None, False),
]
SYSTEM = ("You are pllm, a concise assistant running on a small inference engine. Answer in at most two "
          "sentences. Prefer concrete numbers over adjectives, say when you are unsure, and never invent citations. "
          "If the question is about computers, explain it the way a senior engineer would explain it to a new "
          "teammate.")


def chat(user):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


TEXTS = {"sys_a": chat("What is a KV cache?"), "sys_b": chat("Why is decoding memory-bound?")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "Qwen3-0.6B"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "golden", "data"))
    ap.add_argument("--n", type=int, default=32, help="greedy tokens to generate")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", default="", help="comma-separated case names (default: all); merges into meta")
    args = ap.parse_args()
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    suffix = "" if args.dtype == "fp32" else "_bf16"
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="eager").to(args.device)
    model.eval()
    cfg = model.config
    n_heads, n_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

    meta_path = os.path.join(args.out, f"meta{suffix}.json")
    only = [c for c in args.only.split(",") if c]
    meta = json.load(open(meta_path))["cases"] if only and os.path.exists(meta_path) else {}
    for name, text, dump_l0 in CASES:
        if only and name not in only:
            continue
        text = text or TEXTS[name]
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
        T = ids.shape[1]
        out = {"tokens": ids[0].cpu().to(torch.int32)}

        # ---- hooks: per-layer outputs + layer-0 intermediates ----
        cap = {}
        hooks = []

        def save(key, reshape=None):
            def fn(_m, inp, outp):
                t = outp[0] if isinstance(outp, tuple) else outp
                cap[key] = t.detach()[0].reshape(T, -1).float().cpu().clone()
            return fn

        def save_input(key):
            def fn(_m, inp, _outp):
                cap[key] = inp[0].detach()[0].reshape(T, -1).float().cpu().clone()
            return fn

        m = model.model
        hooks.append(m.embed_tokens.register_forward_hook(save("hidden.0")))
        for i, layer in enumerate(m.layers):
            hooks.append(layer.register_forward_hook(save(f"hidden.{i + 1}")))
        hooks.append(m.norm.register_forward_hook(save("final_norm")))
        if dump_l0:
            l0 = m.layers[0]
            a = l0.self_attn
            hooks += [
                l0.input_layernorm.register_forward_hook(save("l0.attn_norm")),
                a.q_proj.register_forward_hook(save("l0.q")),
                a.k_proj.register_forward_hook(save("l0.k")),
                a.v_proj.register_forward_hook(save("l0.v")),
                a.q_norm.register_forward_hook(save("l0.q_normed")),
                a.k_norm.register_forward_hook(save("l0.k_normed")),
                a.o_proj.register_forward_hook(save_input("l0.attn_context")),  # pre-o_proj
                a.o_proj.register_forward_hook(save("l0.attn_out")),
                l0.post_attention_layernorm.register_forward_hook(save("l0.ffn_norm")),
                l0.mlp.register_forward_hook(save("l0.mlp_out")),
            ]
            hooks.append(m.rotary_emb.register_forward_hook(
                lambda _m, _i, o: cap.__setitem__("rope", (o[0].detach().float().cpu(), o[1].detach().float().cpu()))))

        with torch.no_grad():
            res = model(ids, use_cache=False)
        for h in hooks:
            h.remove()

        L = cfg.num_hidden_layers
        out["hidden"] = torch.stack([cap[f"hidden.{i}"] for i in range(L + 1)])
        out["final_norm"] = cap["final_norm"]
        out["logits_last"] = res.logits[0, -1].detach().float().cpu().clone()

        if dump_l0:
            for k in list(cap):
                if k.startswith("l0."):
                    out[k] = cap[k]
            # Post-RoPE q/k: recompute with HF's own apply_rotary_pos_emb from the captured
            # q_norm/k_norm outputs and the captured (cos, sin), so we test exactly HF's math.
            cos, sin = cap["rope"]
            q = cap["l0.q_normed"].view(1, T, n_heads, hd).transpose(1, 2)
            k = cap["l0.k_normed"].view(1, T, n_kv, hd).transpose(1, 2)
            qr, kr = modeling_qwen3.apply_rotary_pos_emb(q, k, cos, sin)
            out["l0.q_rope"] = qr.transpose(1, 2)[0].reshape(T, -1).clone()
            out["l0.k_rope"] = kr.transpose(1, 2)[0].reshape(T, -1).clone()

        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=args.n, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        out["greedy"] = gen[0, T:].cpu().to(torch.int32).clone()

        out = {k: v.contiguous() for k, v in out.items()}
        path = os.path.join(args.out, f"{name}{suffix}.safetensors")
        save_file(out, path)
        meta[name] = {"text": text, "T": T, "greedy_text": tok.decode(out["greedy"])}
        print(f"[{name}] T={T} -> {path}")
        print(f"  greedy: {meta[name]['greedy_text']!r}")
        print(f"  max|hidden| per layer: "
              f"{[round(float(x), 1) for x in out['hidden'].abs().amax(dim=(1, 2))]}")
        ref_path = os.path.join(args.out, f"{name}.safetensors")
        if args.dtype == "bf16" and os.path.exists(ref_path):
            # How far does HF-in-bf16 drift from HF-in-fp32? (Same normalized metric as the C++ tests.)
            ref = load_file(ref_path)
            h, rh = out["hidden"], ref["hidden"]
            norm = [float((h[i] - rh[i]).abs().max() / max(1.0, float(rh[i].abs().max()))) for i in range(h.shape[0])]
            g, rg = out["greedy"].tolist(), ref["greedy"].tolist()
            agree = next((i for i, (a, b) in enumerate(zip(g, rg)) if a != b), min(len(g), len(rg)))
            drift = {"worst_hidden_normalized": max(norm), "last_hidden_normalized": norm[-1],
                     "logits_max_abs": float((out["logits_last"] - ref["logits_last"]).abs().max()),
                     "greedy_tokens_before_divergence": agree, "greedy_len": len(rg)}
            meta[name]["bf16_vs_fp32"] = drift
            print(f"  bf16 vs fp32: {drift}")

    with open(meta_path, "w") as f:
        json.dump({"torch": torch.__version__, "dtype": args.dtype, "device": args.device, "cases": meta},
                  f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
