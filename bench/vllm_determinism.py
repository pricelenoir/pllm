#!/usr/bin/env python3
"""vLLM's side of the determinism check. Needs an NVIDIA GPU and vLLM (0.35.0 works).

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
import time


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
    ap.add_argument("--max-model-len", type=int, default=4096)  # the model's 40,960 won't fit a 24 GB card with 8B
    ap.add_argument("--batch-invariant", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")  # batch-invariant mode with AWQ weights needs float16 (vLLM 0.35.0)
    ap.add_argument("--out", default="vllm_determinism", help="directory for batch.jsonl and solo.jsonl")
    a = ap.parse_args()
    if a.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"  # must be set before vLLM reads its environment
    from vllm import LLM, SamplingParams

    lines = [l.rstrip("\n") for l in open(a.prompts) if l.strip()]
    texts = [lines[i % len(lines)] for i in range(a.requests)]
    llm = LLM(model=a.model, dtype=a.dtype, max_num_seqs=a.requests, max_model_len=a.max_model_len, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, ignore_eos=True)

    os.makedirs(a.out, exist_ok=True)
    batch, solo = os.path.join(a.out, "batch.jsonl"), os.path.join(a.out, "solo.jsonl")
    llm.generate(["Warm up."], sp)  # so the timing below doesn't include first-call setup
    t0 = time.perf_counter()
    together = llm.generate(texts, sp)  # outputs come back in prompt order
    batch_s = time.perf_counter() - t0
    write(batch, range(a.requests), together)
    t0 = time.perf_counter()
    write(solo, range(a.requests), [llm.generate([t], sp)[0] for t in texts])
    solo_s = time.perf_counter() - t0
    mode = "VLLM_BATCH_INVARIANT=1" if a.batch_invariant else "default"
    print(f"vLLM ({mode}), {a.requests} requests x {a.max_tokens} tokens: "
          f"together {a.requests * a.max_tokens / batch_s:.0f} tok/s, one at a time {a.requests * a.max_tokens / solo_s:.0f} tok/s")
    sys.exit(subprocess.call([sys.executable, os.path.join(os.path.dirname(__file__), "compare_tokens.py"), batch, solo]))


if __name__ == "__main__":
    main()
