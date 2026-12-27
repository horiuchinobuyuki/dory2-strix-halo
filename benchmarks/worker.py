"""Standalone, restartable HTTP evaluation client. Run from a private benchmark directory."""

import concurrent.futures as futures
import contextlib
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request

port = 38472
base = "http://127.0.0.1:" + str(port)
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(path, body=None, timeout=7200):
    req = urllib.request.Request(
        base + path,
        None if body is None else json.dumps(body, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with http.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(str(e) + e.read(300).decode(errors="replace"))


@contextlib.contextmanager
def server(cmd, log):
    with socket.socket() as sock:
        if not sock.connect_ex(("127.0.0.1", port)):
            raise RuntimeError("port occupied")
    with open("logs/" + log + ".log", "a") as file:
        print(time.ctime(), cmd, file=file, flush=True)
        p = subprocess.Popen(cmd, stdout=file, stderr=subprocess.STDOUT)
        try:
            for i in range(1200):
                if p.poll() is not None:
                    raise RuntimeError(f"failed startup {log}")
                try:
                    if request("/v1/models", timeout=2)["data"]:
                        break
                except Exception:
                    time.sleep(1)
            else:
                raise TimeoutError(log)
            yield
        finally:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def d2s(w, mode, ctx, jobs, kv="bf16"):
    return [
        "src/build/d2s-server",
        "serve",
        "model",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-seqs",
        str(jobs),
        "--ctx",
        str(ctx),
        "--weight-quant",
        w,
        "--kv-quant",
        kv,
        "--kv-mode",
        mode,
        "--no-prefix-cache",
        "--no-loop-draft",
        "--w4a4-prefill",
        "off",
    ]


def generate(job):
    name, case, i, k, pf, engine = job
    seed = (
        int(hashlib.sha256((case["id"] + "/" + str(i)).encode()).hexdigest()[:8], 16)
        % 2147483647
    )
    thinking = case["thinking"]
    body = dict(
        messages=[dict(role="user", content=case["prompt"])],
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        seed=seed,
        max_tokens=case["max_tokens"],
        stream=False,
    )
    if i == -1:
        body.update(temperature=0.0, top_p=1.0)
    if engine == "d2s":
        body.update(
            num_loops=k,
            prefill_loops=pf,
            prefill_tail_tokens=256,
            enable_thinking=thinking,
            repetition_penalty=1.0,
        )
    else:
        body.update(
            model="dory", chat_template_kwargs={"enable_thinking": thinking}, min_p=0.0
        )
    if engine == "llama":
        body.update(cache_prompt=False, repeat_penalty=1.0)
    if engine == "vllm":
        body.update(repetition_penalty=1.0)
    t = time.monotonic()
    r = request("/v1/chat/completions", body)
    elapsed = time.monotonic() - t
    usage = r["usage"]
    msg = r["choices"][0]["message"]
    text = msg.get("content") or ""
    closed = "</think>" in text
    reasoning = bool(msg.get("reasoning") or msg.get("reasoning_content"))
    if engine == "d2s":
        assert (
            r["d2s_meta"]["num_loops"] == k
            and not r["d2s_meta"]["cached_prefix_tokens"]
        )
    if thinking and not closed and not reasoning:
        text = ""
    elif closed:
        text = text.rsplit("</think>", 1)[-1]
    body.pop("messages")
    return dict(
        id=case["id"],
        prompt_sha256=case["prompt_sha256"],
        engine=engine,
        host=socket.gethostname(),
        k=k,
        pf=pf,
        rep=i,
        params=body,
        thinking=thinking,
        think_closed=closed,
        reasoning_field=reasoning,
        usage=usage,
        finish=r["choices"][0]["finish_reason"],
        answer=text.strip(),
        seconds=elapsed,
    )


def batch(jobs, parallel):
    def run(job):
        f = job[0]
        if f.is_file():
            return
        row = generate(job)
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(row, ensure_ascii=False))
        tmp.replace(f)

    with futures.ThreadPoolExecutor(parallel) as pool:
        for i, _ in enumerate(pool.map(run, jobs)):
            if i % 50 == 0:
                print(time.ctime(), jobs[i][0], i + 1, len(jobs), flush=True)
