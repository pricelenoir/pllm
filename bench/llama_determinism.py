"""llama.cpp on the same workload as `pllm run`: speed, and do a request's tokens depend on the load?

Starts llama-server with one slot per request, sends all prompts at once, then one at a time, and compares the greedy tokens
(compare_tokens.py; exit code 1 when some differ, which is a result and not a failure).

  python bench/llama_determinism.py --server llama-server --model Qwen3-8B-Q8_0.gguf --prompts bench/prompts.txt --requests 64

Prompts go to /completion as they are, without a chat template, as `pllm run --prompts` does. The solo runs may reuse a slot's
cached prompt (cache_prompt is llama-server's default), as pllm's and vLLM's do with their prefix caches.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = 8089


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def wait_until_ready(server):
    for _ in range(600):
        if server.poll() is not None:
            sys.exit(f"llama-server exited with code {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1):
                return
        except OSError:  # not listening yet, or 503 while the model loads
            time.sleep(0.5)
    sys.exit("llama-server was not ready after 5 minutes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="llama-server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=512, help="context per request")
    ap.add_argument("--out", default="llama_determinism", help="directory for batch.jsonl, solo.jsonl and the server's log")
    a = ap.parse_args()
    lines = [l.rstrip("\n") for l in open(a.prompts) if l.strip()]
    bodies = [{"prompt": lines[i % len(lines)], "n_predict": a.max_tokens, "temperature": 0.0, "ignore_eos": True,
               "return_tokens": True} for i in range(a.requests)]
    os.makedirs(a.out, exist_ok=True)
    batch, solo = os.path.join(a.out, "batch.jsonl"), os.path.join(a.out, "solo.jsonl")
    with open(os.path.join(a.out, "server.log"), "w") as log:
        server = subprocess.Popen([a.server, "-m", a.model, "-ngl", "99", "-fa", "on", "-np", str(a.requests), "-c",
                                   str(a.ctx * a.requests), "--port", str(PORT)], stdout=log, stderr=log)
    try:
        wait_until_ready(server)
        post(bodies[0])  # warm up, so the timing below doesn't include first-call setup

        def timed(path, workers):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                outs = list(pool.map(post, bodies))
            seconds = time.perf_counter() - t0
            with open(path, "w") as f:
                for i, o in enumerate(outs):
                    if len(o["tokens"]) != a.max_tokens:
                        sys.exit(f"request {i}: {len(o['tokens'])} tokens instead of {a.max_tokens}")
                    f.write(json.dumps({"request": i, "prompt_tokens": o["tokens_evaluated"], "tokens": o["tokens"]}) + "\n")
            return a.requests * a.max_tokens / seconds

        together, alone = timed(batch, a.requests), timed(solo, 1)
    finally:
        server.terminate()
        server.wait()
    print(f"llama.cpp, {os.path.basename(a.model)}, {a.requests} requests x {a.max_tokens} tokens: together {together:.0f} tok/s, "
          f"one at a time {alone:.0f} tok/s")
    sys.exit(subprocess.call([sys.executable, os.path.join(os.path.dirname(__file__), "compare_tokens.py"), batch, solo]))


if __name__ == "__main__":
    main()
