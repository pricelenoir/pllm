#!/usr/bin/env python3
"""Compare two runs' generated tokens, request by request. Works for pllm and vLLM output alike.

    python3 bench/compare_tokens.py BATCH.jsonl SOLO.jsonl

Each file has one JSON object per line: {"request": i, "prompt_tokens": n, "tokens": [...]}. Prints how many requests
differ and where each first diverges (after one token changes, the rest of the sequence usually does too). Exits 1 if
any request differs or there is nothing to compare.
"""
import json
import sys


def load(path):
    with open(path) as f:
        return {r["request"]: r["tokens"] for r in map(json.loads, filter(str.strip, f))}


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    common = sorted(a.keys() & b.keys())
    if not common or a.keys() != b.keys():
        sys.exit(f"request sets differ: {len(a)} vs {len(b)} requests, {len(common)} in common")
    differ = []
    for i in common:
        x, y = a[i], b[i]
        first = next((p for p, (u, v) in enumerate(zip(x, y)) if u != v), None)
        if first is None and len(x) != len(y):
            first = min(len(x), len(y))
        if first is not None:
            differ.append((i, first, len(x)))
    tokens = sum(len(a[i]) for i in common)
    if not tokens:
        sys.exit("no tokens to compare: every request came back empty")
    print(f"{len(differ)}/{len(common)} requests differ ({tokens} tokens compared)")
    for i, first, n in differ:
        print(f"  request {i}: first difference at generated token {first} of {n}")
    sys.exit(1 if differ else 0)


if __name__ == "__main__":
    main()
