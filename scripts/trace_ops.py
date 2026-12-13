"""Per-op time in a pllm trace (traced build: `pllm run ... --trace FILE.json`): where a run's time goes.

  python3 scripts/trace_ops.py traces/run.json [--steps prefill|decode|all]

Sums the "ops (cpu)" thread's op events by op name (all layers together) and compares them with the engine steps
they ran in. The difference ("outside ops") is everything between ops: sampling, scheduling, fork/join gaps.
Step kinds come from the step events' args; --steps filters to the steps of one kind.
"""
import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--steps", default="all", choices=["all", "prefill", "decode", "mixed"])
    a = ap.parse_args()
    d = json.load(open(a.trace))
    ev = d["traceEvents"] if isinstance(d, dict) else d
    names = {e["tid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    tid = {v: k for k, v in names.items()}
    # Steps are begin/end pairs named by kind (prefill | decode | mixed) on the "engine steps" thread.
    spans, begin = [], {}
    for e in ev:
        if e.get("tid") != tid["engine steps"] or e.get("ph") not in ("B", "E"):
            continue
        if a.steps != "all" and e["name"] != a.steps:
            continue
        if e["ph"] == "B":
            begin[e["args"]["step"]] = e["ts"]
        else:
            spans.append((begin.pop(e["args"]["step"]), e["ts"]))
    steps = spans

    def in_steps(e):
        return any(b <= e["ts"] < end for b, end in spans)

    ops = [e for e in ev if e.get("ph") == "X" and e["tid"] == tid["ops (cpu)"] and in_steps(e)]
    total = defaultdict(float)
    count = defaultdict(int)
    for e in ops:
        total[e["name"]] += e["dur"]
        count[e["name"]] += 1
    step_ms = sum(end - b for b, end in spans) / 1e3
    op_ms = sum(total.values()) / 1e3
    print(f"{len(steps)} steps ({a.steps}): {step_ms:.2f} ms; ops {op_ms:.2f} ms; outside ops {step_ms - op_ms:.2f} ms")
    for name, us in sorted(total.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<13} {us / 1e3:8.2f} ms  {100 * us / 1e3 / step_ms:5.1f}%  ({count[name]} calls)")


if __name__ == "__main__":
    main()
