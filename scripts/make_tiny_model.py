#!/usr/bin/env python3
"""Build a tiny random Qwen3 with an untied lm_head, saved as several safetensors shards.

Qwen3-8B is untied and sharded but needs 16.4 GB of RAM. This model has the same layout in a few MB, so the loader
paths it needs can be golden-tested on a laptop:

    .venv/bin/python scripts/make_tiny_model.py
    .venv/bin/python scripts/dump_golden.py --model models/tiny-untied --out tests/golden/data/tiny --n 16

The real tokenizer and vocabulary (from models/Qwen3-0.6B) are kept, so dump_golden.py's prompts work unchanged.
Weights are random (seed 0) with a large init std, so logits spread out and greedy decoding has few near-ties.
"""
import argparse
import os
import shutil

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "models", "Qwen3-0.6B"), help="tokenizer source")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "tiny-untied"))
    args = ap.parse_args()

    src_cfg = Qwen3Config.from_pretrained(args.src)
    # Dimensions are small but keep pllm's constraints: k % 64 == 0 (int8 groups), rows % 4 == 0 (CPU blocks).
    cfg = Qwen3Config(
        vocab_size=src_cfg.vocab_size, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, rope_parameters=dict(src_cfg.rope_parameters),
        rms_norm_eps=src_cfg.rms_norm_eps, max_position_embeddings=4096, tie_word_embeddings=False,
        bos_token_id=src_cfg.bos_token_id, eos_token_id=src_cfg.eos_token_id, initializer_range=0.2)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)  # pllm loads bf16 checkpoints only
    # Random norm weights instead of all-ones, so a missed or misplaced norm weight shows up in the golden diff.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.3 * torch.randn_like(p))
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr(), "lm_head must be untied"

    # 20 MB shards: the two 39 MB vocab matrices land in their own files, so there are at least 3 shards.
    model.save_pretrained(args.out, max_shard_size="20MB", safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(os.path.join(args.src, f), args.out)
    shards = sorted(f for f in os.listdir(args.out) if f.endswith(".safetensors"))
    print(f"{args.out}: {len(shards)} shards {shards}")
    assert len(shards) > 1 and os.path.exists(os.path.join(args.out, "model.safetensors.index.json"))


if __name__ == "__main__":
    main()
