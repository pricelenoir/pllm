"""pllm's Metal backend against llama.cpp's, tok/s: a 512-token prompt, and 128 tokens for one request. A minute or two.

"prompt" is measured warm on both sides: llama-bench does a run before it starts its clock, and pllm reads the prompt 9 times without its
prefix cache, of which the first doesn't count. "first prompt" is that first one, cold, against the same warm llama.cpp.

    python3 bench/metal_compare.py [ROUNDS=3] [OTHER_PLLM]
    RUN="nice -n 5" python3 bench/metal_compare.py      # puts a command in front of every single run

Needs llama-bench (brew install llama.cpp) and the GGUF files of bench/llama_compare.sh. Every matrix is in one format in both engines.
OTHER_PLLM: a second pllm binary, e.g. from before a change. The engines take turns, so that heat and other programs hit all alike."""
import json, os, re, shlex, statistics, subprocess, sys

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
binaries = {"pllm": "build/cpu/pllm"} | ({"other": sys.argv[2]} if len(sys.argv) > 2 else {})
text = " ".join(["The quick brown fox jumps over the lazy dog."] * 51)  # 510 tokens
gguf = {"bf16": "f16", "int8": "q8_0-pure", "int4": "q4_0-pure"}
results = {}
prefix = shlex.split(os.environ.get("RUN", ""))


def note(*key, value):
    results.setdefault(key, []).append(value)


for _ in range(rounds):
    for weights, file in gguf.items():
        for name, binary in binaries.items():
            command = [*prefix, binary, "run", "--backend", "metal", "--kv", "bf16", "--weights", weights, "--prompt", text, "--ignore-eos", "--quiet"]
            err = subprocess.run([*command, "--max-tokens", "128"], capture_output=True, text=True, check=True).stderr
            tokens, first = (float(v) for v in re.search(r"prompt (\d+) tok, prefill ([\d.]+) s", err).groups())
            many = subprocess.run([*command, "--max-tokens", "1", "--requests", "9", "--max-running", "1", "--no-prefix-cache"],
                                  capture_output=True, text=True, check=True).stderr
            note(weights, "prompt", name, value=8 * tokens / (float(re.search(r"tok in ([\d.]+) s", many)[1]) - first))
            note(weights, "first prompt", name, value=tokens / first)
            note(weights, "generate", name, value=float(re.search(r"decode ([\d.]+) tok/s", err)[1]))
        # -pg 512,128 would mix the two; generation after the same prompt is -d 512 -n 128
        for args, what in ((["-p", "512", "-n", "0"], "prompt"), (["-p", "0", "-n", "128", "-d", "512"], "generate")):
            out = subprocess.run([*prefix, "llama-bench", "-m", f"models/gguf/qwen3-0.6b-{file}.gguf", "-ngl", "99", "-fa", "1", "-r", "2", "-o", "json", *args],
                                 capture_output=True, text=True, check=True).stdout
            note(weights, what, "llama.cpp", value=json.loads(out)[0]["avg_ts"])
            if what == "prompt": note(weights, "first prompt", "llama.cpp", value=json.loads(out)[0]["avg_ts"])
print(subprocess.run(["llama-bench", "--version"], capture_output=True, text=True).stderr.strip().splitlines()[0])
names = [*binaries, "llama.cpp"]
print(f"{'median of ' + str(rounds):18}" + "".join(f"{n:>22}" for n in names) + f"{'pllm / llama.cpp':>18}")
for (weights, what) in dict.fromkeys((k[0], k[1]) for k in results):
    row = {n: results[weights, what, n] for n in names}
    cells = "".join(f"{statistics.median(v):>9.0f} ({min(v):.0f}-{max(v):.0f})".rjust(22) for v in row.values())
    print(f"{weights + ' ' + what:18}{cells}{statistics.median(row['pllm']) / statistics.median(row['llama.cpp']):>18.2f}")
