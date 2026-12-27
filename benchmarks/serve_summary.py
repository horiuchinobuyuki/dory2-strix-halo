"""Check and summarize the raw results saved by serving.py."""

import json
import sys
from pathlib import Path
from statistics import median

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("serving")


def read(key):
    r = json.loads((folder / (key + ".json")).read_text())
    assert r["name"] == key
    assert r["generated"] == sum(x["output"] for x in r["rows"])
    assert abs(r["generated"] / r["wall_s"] - r["throughput"]) < 1e-6
    assert r["matched"] == sum(x["match"] for x in r["rows"])
    assert r["accepted"] <= r["drafted"]
    return r


def check(r, reference):
    known = {(v["id"], v["k"]): v["sha256"] for v in reference["rows"]}
    for a in r["rows"]:
        assert a["match"] == (known[a["id"], a["k"]] == a["sha256"])


for key in ["c1", "c2", "c4", "c8", "c16", "c32", "mixed"]:
    x = read(key)
    check(x, read("mixed-reference" if key == "mixed" else "c1"))
    print(
        key,
        round(x["throughput"], 2),
        [round(v, 1) for v in x["ttft_ms"] + x["tpot_ms"]],
        x["matched"],
        len(x["rows"]),
        x["nan_guard"],
    )
for pf in [1, 2]:
    cold = [read(f"prefix{pf}-{i}-cold") for i in range(3)]
    warm = [read(f"prefix{pf}-{i}-warm") for i in range(3)]
    for a, b in zip(cold, warm):
        check(b, a)
    print(
        "prefix",
        pf,
        *[round(median(x["ttft_ms"][0] for x in group), 1) for group in [cold, warm]],
        [r["cached"] for r in warm],
    )
for k in [2, 4]:
    for label in ["code", "json", "math", "qa"]:
        ref = read(f"plain-{k}-{label}")
        print(k, label, ref["prompt_tokens"], end=" ")
        for mode in ["draft", "lookup"]:
            r = read(f"{mode}-{k}-{label}")
            check(r, ref)
            print(
                mode,
                round(r["throughput"] / ref["throughput"], 2),
                r["accepted"],
                r["drafted"],
                r["matched"],
                end=" ",
            )
        print()
