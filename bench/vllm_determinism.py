#!/usr/bin/env python3
"""vLLM's side of the determinism check. UNTESTED: needs an NVIDIA GPU and vLLM.

Same workload and output format as bench/determinism_check.sh: N requests (prompt i % lines, greedy, exactly
--max-tokens each), run together, then each alone, compared with bench/compare_tokens.py.

    python bench/vllm_determinism.py --model Qwen/Qwen3-8B --prompts prompts.txt --requests 64 --max-tokens 256
    python bench/vllm_determinism.py ... --batch-invariant     # VLLM_BATCH_INVARIANT=1

--batch-invariant sets VLLM_BATCH_INVARIANT=1 before vLLM is imported. Per the docs it needs compute capability 8.0+
in recent releases (9.0+ in older ones): https://docs.vllm.ai/en/stable/features/batch_invariance/
Prefix caching stays at vLLM's default, as pllm's does: the solo runs then reuse the batch's cached prompt pages,
which is part of what the check covers.
"""
import argparse
import json
import os
import subprocess
import sys


def write(path, requests, outputs):
    with open(path, "w") as f:
        for i, o in zip(requests, outputs):
            f.write(json.dumps({"request": i, "prompt_tokens": len(o.prompt_token_ids),
                                "tokens": list(o.outputs[0].token_ids)}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batch-invariant", action="store_true")
    ap.add_argument("--out", default="vllm_determinism", help="directory for batch.jsonl and solo.jsonl")
    a = ap.parse_args()
    if a.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"  # must be set before vLLM reads its environment
    from vllm import LLM, SamplingParams

    lines = [l.rstrip("\n") for l in open(a.prompts) if l.strip()]
    texts = [lines[i % len(lines)] for i in range(a.requests)]
    llm = LLM(model=a.model, dtype="bfloat16", max_num_seqs=a.requests, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, ignore_eos=True)

    os.makedirs(a.out, exist_ok=True)
    batch, solo = os.path.join(a.out, "batch.jsonl"), os.path.join(a.out, "solo.jsonl")
    write(batch, range(a.requests), llm.generate(texts, sp))  # outputs come back in prompt order
    write(solo, range(a.requests), [llm.generate([t], sp)[0] for t in texts])
    mode = "VLLM_BATCH_INVARIANT=1" if a.batch_invariant else "default"
    print(f"vLLM ({mode}), {a.requests} requests x {a.max_tokens} tokens:")
    sys.exit(subprocess.call([sys.executable, os.path.join(os.path.dirname(__file__), "compare_tokens.py"), batch, solo]))


if __name__ == "__main__":
    main()
