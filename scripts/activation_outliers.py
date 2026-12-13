"""How many 64-element activation groups hold an outlier, at the input of every Linear in Qwen3.

The CPU int8 path quantizes activations per group of 64 and gives any group with max|x| > cpu::kOutlier a second pass
over the rounding residual. Its speed depends on how often that happens with real activations, which random test inputs
never show. This script runs the HF model (fp32) on a prompt plus greedy generation, hooks every nn.Linear's input, and
prints the fraction of groups over several absolute thresholds, plus max|x|.

Usage:  .venv/bin/python scripts/activation_outliers.py [--model models/Qwen3-0.6B] [--tokens 32] [--prompt TEXT]

Background:
- LLM.int8() outlier features: Dettmers et al. 2022, https://arxiv.org/abs/2208.07339
- Massive activations: Sun et al. 2024, https://arxiv.org/abs/2402.17762
- nn.Module.register_forward_pre_hook: https://pytorch.org/docs/stable/generated/torch.nn.Module.html
"""
import argparse
import collections

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GROUP = 64                      # = kQuantGroup in src/core/weights.h
THRESHOLDS = [6, 20, 50, 100]   # 6 = LLM.int8()'s threshold; 20 = pllm's kOutlier
ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--prompt", default="The history of computing began with mechanical calculators and slowly evolved into")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()

    # stats[kind] = {"groups": total groups seen, t: groups over threshold t, "max": max|x|}
    stats = collections.defaultdict(lambda: collections.Counter())

    def hook(kind):
        def f(_module, inputs):
            x = inputs[0]  # [batch, tokens, k]
            group_max = x.reshape(-1, x.shape[-1] // GROUP, GROUP).abs().amax(-1)
            s = stats[kind]
            s["groups"] += group_max.numel()
            for t in THRESHOLDS:
                s[t] += int((group_max > t).sum())
            s["max"] = max(s["max"], float(group_max.max()))
        return f

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name.split(".")[-1]))  # all 28 layers' q_proj -> "q_proj", ...

    ids = tok(a.prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        model.generate(ids, max_new_tokens=a.tokens, do_sample=False)

    print(f"{'input of':10s} {'max|x|':>8s}" + "".join(f"{'> ' + str(t):>9s}" for t in THRESHOLDS))
    for kind in ORDER:
        s = stats[kind]
        if s["groups"]:
            print(f"{kind:10s} {s['max']:8.1f}" + "".join(f"{100 * s[t] / s['groups']:8.2f}%" for t in THRESHOLDS))


if __name__ == "__main__":
    main()
