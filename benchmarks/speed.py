"""Fixed-length /v1/completions timings. Treat prompt and generated token counts as invariants."""

import concurrent.futures as futures
import json
import random
import sys
import threading
import time
import urllib.request
from pathlib import Path

from worker import base, d2s, http, port, request, server


def command(engine, w, kv, mode, ctx, b, k):
    if engine == "d2s":
        return d2s(w, mode, ctx, b, kv) + ["--loops", str(k)]
    if engine == "llama":
        return [
            "llama/build/bin/llama-server",
            "-m",
            {"bf16": "dory.gguf", "q8": "dory-q8.gguf", "q5": "dory-q5.gguf"}[w],
            "--alias",
            "dory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "999",
            "--ctx-size",
            str(ctx * b),
            "--parallel",
            str(b),
            "--batch-size",
            "2048",
            "--ubatch-size",
            "512",
            "--cache-type-k",
            kv,
            "--cache-type-v",
            kv,
            "--flash-attn",
            "on",
            "--no-context-shift",
            "--jinja",
            "--cache-ram",
            "0",
            "--override-kv",
            f"dory2.num_loops=int:{k},dory2.recurrent_kv_cache_mode=str:{mode}",
        ]
    if engine == "vllm":
        return [
            "venv314/bin/vllm",
            "serve",
            str(Path("model").resolve()),
            "--served-model-name",
            "dory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(ctx),
            "--max-num-seqs",
            str(b),
            "--no-enable-prefix-caching",
            "--hf-overrides",
            json.dumps(dict(n_recurrent_loops=k, recurrent_kv_cache_mode=mode)),
        ]
    raise ValueError(engine)


def raw(i, n):
    rng = random.Random(77777 + i)
    return "".join(
        " "
        + rng.choice(
            "red green blue orange black brown yellow white gray silver".split()
        )
        for _ in range(n)
    )


def one(i, n, out, engine, k, stream=True):
    body = dict(
        prompt=raw(i, n),
        temperature=0.0,
        top_p=1.0,
        seed=42,
        max_tokens=out,
        model="dory",
        ignore_eos=True,
        stream=stream,
    )
    if engine == "d2s":
        body.update(num_loops=k, enable_thinking=False)
    if engine == "llama":
        body.update(cache_prompt=False, repeat_penalty=1.0)
    if engine == "vllm":
        body.update(add_special_tokens=False)
    if not stream:
        r = request("/v1/completions", body)
        u = r["usage"]
        if u["prompt_tokens"] != n or u["completion_tokens"] != out:
            raise ValueError((n, out, u))
        return u
    if engine != "d2s":
        body.update(stream_options={"include_usage": True})
    req = urllib.request.Request(
        base + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    first = last = usage = reason = None
    start = time.monotonic()
    with http.open(req, timeout=3600) as res:
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj["choices"]:
                if choice.get("text"):
                    last = time.monotonic()
                    if first is None:
                        first = last
                reason = choice.get("finish_reason") or reason
    end = time.monotonic()
    if usage and (usage["prompt_tokens"] != n or usage["completion_tokens"] != out):
        raise ValueError(usage)
    if not first or not last or first == last or reason != "length":
        raise ValueError((first, last, reason))
    return dict(
        index=i,
        ttft=first - start,
        seconds=end - start,
        decode_window=last - first,
        finish=reason,
        usage=usage,
    )


def counters():
    r = http.open(base + "/metrics").read().decode()
    return {
        l.split()[0]: int(l.split()[1])
        for l in r.splitlines()
        if l.startswith(("d2s_generated_tokens_total ", "d2s_prompt_tokens_total "))
    }


def run(engine, w, kv, mode, n, out, b, k, rounds=3, count=1, prefix=0, folder="speed"):
    name = f"{engine}-{w}-{kv}-{mode}-{n}-{out}-{b}-{k}"
    if prefix:
        name += f"-prefix{prefix}"
    root = Path(folder) / name
    root.mkdir(exist_ok=True, parents=True)
    if all((root / f"{r}.json").exists() for r in range(rounds)):
        return
    cmd = command(engine, w, kv, mode, min(262144, n + out + 128), b, k)
    if prefix:
        cmd += ["--prefill-loops", str(prefix), "--prefill-tail-tokens", "256"]
    with server(cmd, "speed-" + name):
        print(time.ctime(), name, one(9999, n, 16, engine, k, False), flush=True)
        for r in range(rounds):
            path = root / f"{r}.json"
            if path.exists():
                continue
            before = counters() if engine == "d2s" else {}
            peak = [0]
            stop = threading.Event()

            def measure():
                while not stop.wait(0.2):
                    peak[0] = max(
                        peak[0],
                        int(
                            Path(
                                "/sys/class/drm/card0/device/mem_info_vram_used"
                            ).read_text()
                        ),
                    )

            threading.Thread(target=measure, daemon=True).start()
            start = time.monotonic()
            with futures.ThreadPoolExecutor(b) as pool:
                rows = list(
                    pool.map(
                        lambda i: one(i, n, out, engine, k),
                        range(count * r, count * (r + 1)),
                    )
                )
            elapsed = time.monotonic() - start
            stop.set()
            if engine == "d2s":
                after = counters()
                assert (
                    after["d2s_generated_tokens_total"]
                    - before["d2s_generated_tokens_total"]
                    == count * out
                ), (before, after)
                assert (
                    after["d2s_prompt_tokens_total"] - before["d2s_prompt_tokens_total"]
                    == count * n
                )
            elif not all(x["usage"] for x in rows):
                raise ValueError("missing usage")
            result = dict(
                cmd=cmd,
                prefix=prefix or k,
                engine=engine,
                w=w,
                kv=kv,
                mode=mode,
                n=n,
                out=out,
                b=b,
                k=k,
                round=r,
                rows=rows,
                peak=peak[0],
                wall=elapsed,
                aggregate=count * out / elapsed,
            )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
            print(time.ctime(), name, r, result["aggregate"], flush=True)


if __name__ == "__main__":
    engine, w, kv, mode, *params = sys.argv[1:]
    run(engine, w, kv, mode, *map(int, params))
