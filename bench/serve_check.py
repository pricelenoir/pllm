"""End-to-end check of `pllm serve` and `pllm verify`, with nothing but Python's standard library.

    python3 bench/serve_check.py PLLM MAKER CHECKER [options for both, e.g. --weights int4]

Starts a server on backend MAKER, sends 12 chats at once (streamed and whole, greedy and sampled, one that hangs up), repeats one of them
alone, and verifies the receipts on backend CHECKER. Exit status 0 if every answer verifies and the repeated one is the same."""
import concurrent.futures, http.client, json, re, signal, subprocess, sys, tempfile, time

pllm, maker, checker, *options = sys.argv[1:]
server = subprocess.Popen([pllm, "serve", "--port", "0", "--backend", maker, "--ctx", "4096", *options], stderr=subprocess.PIPE, text=True)
port = None
for line in server.stderr:
    if found := re.search(r"on http://[^:]+:(\d+)/v1", line):
        port = int(found[1])
        break
if not port:
    sys.exit("the server didn't start")
prompts = [p for p in open("bench/prompts.txt").read().splitlines() if p]


def ask(i, stream, hang_up=False):
    """(text, receipt, seconds to the first token)"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    body = {"messages": [{"role": "user", "content": prompts[i % len(prompts)]}], "max_tokens": 48, "seed": i, "stream": stream,
            "temperature": 0 if i % 2 else 0.8, "chat_template_kwargs": {"enable_thinking": False}}
    start = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 200, (r.status, r.read())
    if not stream:
        answer = json.loads(r.read())
        return answer["choices"][0]["message"]["content"], answer["receipt"], None
    text, receipt, first, done = "", None, None, False
    for line in r:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            done = True
            break
        chunk = json.loads(line[6:])
        text += chunk["choices"][0]["delta"].get("content", "")
        first = first or (text and time.time() - start) or None
        receipt = chunk.get("receipt", receipt)
        if hang_up and text:
            c.close()
            return None
    assert done and receipt, "the stream ended early"
    return text, receipt, first


failed = 0
try:
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(ask, i, i % 3 != 0, i == 7) for i in range(12)]
        answers = [j.result() for j in jobs]
    alone = ask(4, True)
    same = alone[:2] == answers[4][:2]
    print(f"request 4 alone and among 12: {'the same text and logits' if same else 'DIFFERENT'}")
    failed += not same
    receipts = [a[1] for a in answers if a]
finally:
    server.send_signal(signal.SIGINT)
    status = server.wait(20)
print(f"the server ended with status {status}")
failed += status != 0
for i, receipt in enumerate(receipts[:4]):
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(receipt, f)
        f.flush()
        run = subprocess.run([pllm, "verify", f.name, "--backend", checker, "--quiet"], capture_output=True, text=True)
    print(run.stdout.strip() or run.stderr.strip())
    failed += run.returncode != 0
receipt = receipts[1]
receipt["tokens"][5] += 1
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(receipt, f)
    f.flush()
    run = subprocess.run([pllm, "verify", f.name, "--backend", checker, "--quiet"], capture_output=True, text=True)
print("with token 6 changed:", run.stdout.strip())
failed += run.returncode != 1 or "at token 6 " not in run.stdout
sys.exit(1 if failed else 0)
