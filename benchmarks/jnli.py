"""JNLI is always sampled with Thinking enabled. Report label collapse explicitly."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from run import data
from speed import command
from worker import batch, server

configs = [
    ("d2s", "bf16", "bf16", "per_loop"),
    ("llama", "bf16", "bf16", "per_loop"),
    ("vllm", "bf16", "bf16", "per_loop"),
    ("d2s", "q5h", "q8", "last_loop"),
    ("llama", "q5", "q8_0", "last_loop"),
]


def evaluate(e, w, kv, mode):
    name = e + "-" + w
    jobs = []
    dest = Path("answers") / "jnli" / name
    dest.mkdir(parents=True, exist_ok=True)
    for r in data("jnli"):
        assert r["thinking"] and r["max_tokens"] == 8192
        f = dest / (r["id"].replace("/", "_") + ".json")
        if not f.exists():
            jobs.append((f, r, 0, 2, 2, e))
    if not jobs:
        return
    with server(command(e, w, kv, mode, 9216, 8, 2), "jnli-" + name):
        for i in range(0, len(jobs), 8):
            batch(jobs[i : i + 8], 8)
            print(name, i + 8, flush=True)


def export():
    gold = json.load(open("gold.json"))
    rows = []
    for e, w, kv, mode in configs:
        name = e + "-" + w
        dest = Path("answers") / "jnli" / name
        for r in data("jnli"):
            uid = r["id"]
            x = json.loads((dest / (uid.replace("/", "_") + ".json")).read_text())
            p = x["params"]
            assert (
                x["id"] == uid
                and x["engine"] == e
                and x["prompt_sha256"] == r["prompt_sha256"]
            )
            assert (
                p.get(
                    "enable_thinking",
                    p.get("chat_template_kwargs", {}).get("enable_thinking"),
                )
                is True
            )
            assert x["thinking"] and (
                p["temperature"],
                p["top_p"],
                p["top_k"],
                p["max_tokens"],
            ) == (1, 0.95, 0, 8192)
            assert x["rep"] == 0 and x["k"] == x["pf"] == 2
            assert (
                p["seed"]
                == int(hashlib.sha256((uid + "/0").encode()).hexdigest()[:8], 16)
                % 2147483647
            )
            closed = x["think_closed"] or x["reasoning_field"]
            if not closed and x["finish"] != "length":
                raise ValueError((name, uid, "missing reasoning"))
            pred = x["answer"].strip().upper() if closed else ""
            rows.append(
                dict(
                    config=name,
                    id=uid,
                    sha256=r["prompt_sha256"],
                    seed=p["seed"],
                    input=x["usage"]["prompt_tokens"],
                    output=x["usage"]["completion_tokens"],
                    finish=x["finish"],
                    reasoning=int(closed),
                    label=gold[uid],
                    prediction=pred if pred in ("A", "B", "C") else "-",
                    correct=int(gold[uid] == pred),
                )
            )
    Path("report").mkdir(exist_ok=True)
    with open("report/jnli.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    Path("logs").mkdir(exist_ok=True)
    if "score" in sys.argv[1:]:
        export()
    else:
        for cfg in configs:
            if len(sys.argv) > 1 and "-".join(cfg[:2]) not in sys.argv[1:]:
                continue
            evaluate(*cfg)
