"""d2s HTTP serving benchmarks. Use an idle GPU."""

import concurrent.futures as futures
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path

from speed import raw
from worker import base, d2s, http, server


def metrics():
    txt = http.open(base + "/metrics", timeout=10).read().decode()
    return {
        k: int(v)
        for k, v in (
            line.split()
            for line in txt.splitlines()
            if line.startswith("d2s_") and "_total " in line
        )
    }


def stream(item):
    label, prompt, k, pf, out = item
    body = dict(
        model="dory",
        prompt=prompt,
        num_loops=k,
        prefill_loops=pf,
        prefill_tail_tokens=256,
        temperature=0,
        top_p=1,
        seed=42,
        max_tokens=out,
        stream=True,
        ignore_eos=True,
        enable_thinking=False,
    )
    req = urllib.request.Request(
        base + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = last = finish = None
    digest = hashlib.sha256()
    with http.open(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            for c in json.loads(payload)["choices"]:
                if c.get("text"):
                    last = time.monotonic()
                    first = first or last
                    digest.update(c["text"].encode())
                finish = c.get("finish_reason") or finish
    elapsed = time.monotonic() - start
    if finish != "length" or not first or last <= first:
        raise ValueError((label, finish, first, last))
    return dict(
        id=label,
        k=k,
        prefix=pf,
        output=out,
        sha256=digest.hexdigest(),
        ttft_ms=1000 * (first - start),
        tpot_ms=1000 * (last - first) / (out - 1),
        seconds=elapsed,
    )


def measure(name, items, c, refs, save=False):
    before = metrics()
    start = time.monotonic()
    with futures.ThreadPoolExecutor(c) as pool:
        rows = list(pool.map(stream, items))
    wall = time.monotonic() - start
    after = metrics()

    def delta(key):
        key = "d2s_" + key + "_total"
        return after[key] - before[key]

    for row in rows:
        key = (row["id"], row["k"], row["prefix"], row["output"])
        if save:
            refs.setdefault(key, row["sha256"])
        row["match"] = row["sha256"] == refs[key]
    out = delta("generated_tokens")
    assert out == sum(r["output"] for r in rows)

    def stats(key):
        v = sorted(r[key] for r in rows)
        return [statistics.median(v), v[math.ceil(0.95 * len(v)) - 1]]

    result = dict(
        name=name,
        concurrency=c,
        prompt_tokens=delta("prompt_tokens"),
        generated=out,
        wall_s=wall,
        throughput=out / wall,
        ttft_ms=stats("ttft_ms"),
        tpot_ms=stats("tpot_ms"),
        cached=delta("prefix_cache_saved_tokens"),
        accepted=delta("speculative_accepted"),
        drafted=delta("speculative_drafted"),
        nan_guard=delta("nan_guard_events"),
        matched=sum(r["match"] for r in rows),
        rows=rows,
    )
    (Path("report") / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(
        time.ctime(),
        name,
        round(out / wall, 2),
        result["matched"],
        len(rows),
        "nan_guard",
        result["nan_guard"],
        flush=True,
    )
    return result


def cmd(ctx, b):
    return d2s("q5h", "last_loop", ctx, b, "q8")


def concurrency():
    refs = {}

    def item(i, k=2):
        return ("colors-" + str(i % 4), raw(i % 4, 4096), k, k, 256)

    with server(cmd(4480, 32), "concurrency"):
        stream(item(9999))
        for c in [1, 2, 4, 8, 16, 32]:
            jobs = [item(i) for i in range(max(4, c * 2))]
            result = measure(f"c{c}", jobs, c, refs, c == 1)
            assert result["prompt_tokens"] == 4096 * len(jobs)
        mixed = [item(i, i % 4 + 1) for i in range(16)]
        measure("mixed-reference", mixed[:4], 1, refs, True)
        measure("mixed", mixed, 8, refs)


def prefix():
    refs = {}
    for pf in [1, 2]:
        args = cmd(17408, 1)
        args.remove("--no-prefix-cache")
        args += ["--prefix-cache-mb", "2048"]
        with server(args, f"prefix{pf}"):
            stream(("warmup", raw(777, 512), 4, pf, 16))
            for trial in range(3):
                job = (f"prefix{pf}-{trial}", raw(120 + trial, 16384), 4, pf, 128)
                for state in ["cold", "warm"]:
                    result = measure(
                        f"prefix{pf}-{trial}-{state}", [job], 1, refs, state == "cold"
                    )
                    assert result["prompt_tokens"] == 16384
                    if state == "cold":
                        assert result["cached"] == 0


tasks = {
    "code": "Write a Python function that implements merge sort. Include tests.\nPython:\n",
    "json": "Copy the following JSON array exactly, without any extra text.\n"
    + json.dumps([dict(id=i, name="task" + str(i), done=False) for i in range(20)])
    + "\nCopy:\n[",
    "math": "Show the first 30 square numbers, with one multiplication per line.\n1 * 1 = 1\n",
    "qa": "List the planets of the Solar System in order. Explain one feature of each planet.\nAnswer: ",
}


def speculative():
    refs = {}
    for mode, flags in [
        ("plain", []),
        ("draft", ["--loop-draft"]),
        ("lookup", ["--prompt-lookup"]),
    ]:
        with server(cmd(4096, 1) + flags, "spec-" + mode):
            for k in [2, 4]:
                stream(("warmup", raw(98, 256), k, k, 32))
                for label, prompt in tasks.items():
                    measure(
                        f"{mode}-{k}-{label}",
                        [(label, prompt, k, k, 128)],
                        1,
                        refs,
                        mode == "plain",
                    )


if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)
    Path("report").mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["prefix", "speculative", "concurrency"]:
        {"prefix": prefix, "speculative": speculative, "concurrency": concurrency}[
            name
        ]()
