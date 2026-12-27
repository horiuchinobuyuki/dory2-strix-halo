"""Optional time-bounded depth study. Run in a fresh directory on an idle machine."""

import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

from run import pins
from worker import batch, d2s, server

schedules = ["11", "22", "33", "44"]
catalog = json.loads(Path(__file__).with_name("night-samples.json").read_text())


def rows(task):
    cases = {}
    for row in map(json.loads, open("data/" + task + ".jsonl")):
        key = row["id"]
        if key not in catalog:
            continue
        assert (
            row["prompt_sha256"]
            == hashlib.sha256(row["prompt"].encode()).hexdigest()
            == catalog[key]
        )
        assert row["thinking"] == (task in ["jnli", "aime25", "aime26"])
        cases[key] = row
    assert len(cases) == sum(k.startswith(task + "/") for k in catalog)
    return list(cases.values())


def suite(label, items, ks, limit, b, rep, ctx):
    for cfg in ks:
        pf, k = map(int, cfg)
        dest = Path("night") / label / cfg
        dest.mkdir(parents=True, exist_ok=True)
        jobs = []
        for row in items:
            f = dest / (row["id"].replace("/", "_") + ".json")
            if not f.exists():
                jobs.append((f, dict(row, max_tokens=limit), rep, k, pf, "d2s"))
        if not jobs:
            continue
        print(time.ctime(), label, cfg, len(jobs), flush=True)
        with server(
            d2s("q5h", "last_loop", ctx, b, "q8") + ["--loops", str(k)], label + cfg
        ):
            for i in range(0, len(jobs), b * 4):
                if Path("STOP_NIGHT").exists():
                    raise SystemExit(0)
                batch(jobs[i : i + 4 * b], b)
        print(time.ctime(), label, cfg, "done", flush=True)


def main(role):
    Path("logs").mkdir(exist_ok=True)
    lock = open(".night.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if role == "short":
        nli = rows("jnli")
        short = rows("jcqa") + rows("gsm8k")
        base = [x for x in nli if x["id"] in pins]
        extra = [x for x in nli if x["id"] not in pins]
        assert len(base) == 32 and len(extra) == 128
        suite("short-greedy", short, schedules, 4096, 16, -1, 8192)
        suite("jnli-0", base, ["11", "33", "44"], 8192, 16, 0, 9216)
        suite("short-0", short, schedules, 4096, 16, 0, 8192)
        for rep in range(10):
            questions = nli if rep else extra
            for i in range(0, len(questions), 32):
                suite(
                    f"jnli-{rep}", questions[i : i + 32], schedules, 8192, 16, rep, 9216
                )
    elif role == "long":
        remainder = [
            r
            for task in ["hotpotqa", "qasper"]
            for r in rows(task)
            if r["id"] not in pins
        ]
        assert len(remainder) == 100
        suite("long-greedy", remainder, schedules + ["14", "24"], 4096, 8, -1, 49152)
        math = rows("aime25") + rows("aime26")
        suite("aime-0", math, ["11", "33", "44"], 32768, 10, 0, 34816)
        suite("aime64-0", math, ["22"], 65536, 5, 0, 67584)
        long = rows("hotpotqa") + rows("qasper")
        for rep in range(10):
            suite(f"long-{rep}", long, schedules + ["14", "24"], 4096, 8, rep, 49152)
    else:
        raise ValueError(role)


if __name__ == "__main__":
    main(sys.argv[1])
