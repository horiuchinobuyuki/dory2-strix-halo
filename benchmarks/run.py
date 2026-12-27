"""Run one or more phases from a private working directory. Python 3.10+."""

import hashlib
import json
import sys
import time
from pathlib import Path

from speed import command, run
from worker import batch, d2s, server

configs = ["11", "22", "33", "44", "14", "24"]
pins = json.loads(Path(__file__).with_name("samples.json").read_text())


def data(task):
    rows = []
    for r in map(json.loads, open(f"data/{task}.jsonl")):
        if r["id"] in pins:
            assert (
                hashlib.sha256(r["prompt"].encode()).hexdigest()
                == pins[r["id"]]
                == r["prompt_sha256"]
            )
            rows.append(r)
    assert (
        len(rows)
        == len({r["id"] for r in rows})
        == sum(k.startswith(task + "/") for k in pins)
    )
    return rows


def quality(phase):
    long = phase == "long"
    w = "bf16" if phase.endswith("bf16") else "q5h"
    mode, kv = ("per_loop", "bf16") if w == "bf16" else ("last_loop", "q8")
    tasks = ["hotpotqa", "qasper"] if long else ["aime25", "aime26"]
    ctx, b = (49152, 8) if long else (34816, 10)
    cmd = d2s(w, mode, ctx, b, kv) + ["--loops", "4" if long else "2"]
    rows = [r for t in tasks for r in data(t)]
    with server(cmd, phase):
        for cfg in configs if long else ["22"]:
            pf, k = map(int, cfg)
            dest = Path("answers") / phase / cfg
            dest.mkdir(parents=True, exist_ok=True)
            jobs = []
            for r in rows:
                assert r["thinking"] == (not long)
                r["max_tokens"] = 4096 if long else 32768
                path = dest / (r["id"].replace("/", "_") + ".json")
                if not path.exists():
                    jobs.append((path, r, -1 if long else 0, k, pf, "d2s"))
            print(time.ctime(), phase, cfg, len(jobs), flush=True)
            if jobs:
                batch(jobs, b)


def compare(phase, only=None):
    for engine, w, kv, mode in [
        ("d2s", "bf16", "bf16", "per_loop"),
        ("llama", "bf16", "bf16", "per_loop"),
        ("vllm", "bf16", "bf16", "per_loop"),
        ("d2s", "q5h", "q8", "last_loop"),
        ("llama", "q5", "q8_0", "last_loop"),
    ]:
        if only and only != engine + "-" + w:
            continue
        if w == "q5" and not Path("dory-q5.gguf").is_file():
            if only:
                raise FileNotFoundError("dory-q5.gguf")
            print("Skipping llama-q5 until dory-q5.gguf is available", flush=True)
            continue
        if phase == "engines":
            run(engine, w, kv, mode, 4096, 256, 1, 2, folder="engines")
            continue
        name = engine + "-" + w
        dest = Path("answers") / phase / name
        dest.mkdir(parents=True, exist_ok=True)
        jobs = []
        for task in ["jcqa", "gsm8k"]:
            for r in data(task):
                path = dest / (r["id"].replace("/", "_") + ".json")
                if not path.exists():
                    jobs.append((path, r, -1 if phase == "greedy" else 0, 2, 2, engine))
        if jobs:
            with server(command(engine, w, kv, mode, 8192, 8, 2), phase + "-" + name):
                for i in range(0, len(jobs), 8):
                    batch(jobs[i : i + 8], 8)


if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)
    for phase in sys.argv[1:]:
        if phase == "speed":
            for n in [4096, 16384]:
                for cfg in configs:
                    pf, k = map(int, cfg)
                    run(
                        "d2s",
                        "q5h",
                        "q8",
                        "last_loop",
                        n,
                        256,
                        1,
                        k,
                        3,
                        1,
                        pf if pf != k else 0,
                    )
        elif phase in ["long", "aime-bf16", "aime-q5h"]:
            quality(phase)
        elif phase in ["greedy", "sampling", "engines"]:
            compare(phase)
        elif phase == "llama-q5":
            for test in ["engines", "greedy", "sampling"]:
                compare(test, only=phase)
        elif phase == "verify":
            for task in [
                "jnli",
                "jcqa",
                "gsm8k",
                "aime25",
                "aime26",
                "hotpotqa",
                "qasper",
            ]:
                print(task, len(data(task)))
        else:
            raise ValueError(phase)
        print(time.ctime(), phase, "complete", flush=True)
