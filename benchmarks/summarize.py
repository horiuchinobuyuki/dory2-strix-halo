"""Print the numbers used in BENCHMARKS.md, reading only the published CSV files."""

import csv
import sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, median


def read(name):
    with (Path(__file__).parent / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows, config):
    return [x for x in rows if x["config"] == config]


def bootstrap(a, b):
    """Paired resampling of question IDs, in percentage points."""
    assert a.keys() == b.keys()
    values = [(a[k] - b[k]) * 100 for k in sorted(a)]
    rng = Random(20261227)
    samples = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(10000)
    )
    return mean(values), samples[249], samples[9749]


def tables(name):
    rows = read(name)
    print(name)
    for key in dict.fromkeys(r["config"] for r in rows):
        a = select(rows, key)
        if name in ("engines", "speed"):
            for n in sorted({int(r["input"]) for r in a}):
                vals = [r for r in a if int(r["input"]) == n]
                assert len(vals) == 3
                print(
                    key,
                    n,
                    *[
                        round(median(float(x[f]) for x in vals), 2)
                        for f in ("ttft_ms", "tokens_per_second", "seconds")
                    ],
                    round(max(int(x["device_peak_bytes"]) for x in vals) / 2**30, 2),
                )
            continue
        assert len({x["id"] for x in a}) == len(a)
        if name == "long":
            curr = {r["id"]: float(r["f1"]) for r in a}
            ref = {r["id"]: float(r["f1"]) for r in select(rows, "44")}
            diff = bootstrap(curr, ref) if key != "44" else [0, 0, 0]
            print(
                key,
                sum(int(x["exact"]) for x in a),
                round(mean(curr.values()) * 100, 2),
                [round(x, 2) for x in diff],
                Counter(x["finish"] for x in a),
            )
        elif name == "jnli":
            labels = Counter(x["label"] for x in a)
            hits = Counter(x["label"] for x in a if x["correct"] == "1")
            print(
                key,
                sum(hits.values()),
                [f"{hits[k]}/{labels[k]}" for k in "ABC"],
                round(mean(hits[k] / labels[k] for k in "ABC") * 100, 2),
                Counter(x["prediction"] for x in a),
                Counter(x["finish"] for x in a),
            )
        else:
            for task in sorted({x["id"].split("/")[0] for x in a}):
                sub = [x for x in a if x["id"].startswith(task + "/")]
                print(
                    key,
                    task,
                    sum(int(x["exact"]) for x in sub),
                    len(sub),
                    Counter(x["finish"] for x in sub),
                    sum(int(x["empty"]) for x in sub),
                )


if __name__ == "__main__":
    for arg in sys.argv[1:] or [
        "engines",
        "sampling",
        "greedy",
        "speed",
        "long",
        "aime-bf16",
        "aime-q5h",
        "jnli",
    ]:
        tables(arg)
