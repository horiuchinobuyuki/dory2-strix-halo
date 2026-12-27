"""Validate published tables without datasets, a GPU, or optional dependencies."""

import hashlib
import math
from collections import Counter

from run import configs, pins
from score import engines
from summarize import read


def check_samples(phase, keys, tasks, count):
    rows = read(phase)
    expected = {uid for uid in pins if uid.split("/")[0] in tasks}
    assert len(expected) == count
    assert set(r["config"] for r in rows) == set(keys)
    for k in keys:
        group = [r for r in rows if r["config"] == k]
        assert len(group) == count and {r["id"] for r in group} == expected
        for r in group:
            assert pins[r["id"]] == r["sha256"] and int(r["input"]) > 0
            rep = -1 if phase in ("greedy", "long") else 0
            seed = (
                int(hashlib.sha256(f"{r['id']}/{rep}".encode()).hexdigest()[:8], 16)
                % 2147483647
            )
            assert int(r["seed"]) == seed
            limit = (
                8192 if phase == "jnli" else 32768 if phase.startswith("aime") else 4096
            )
            assert 0 < int(r["output"]) <= limit and r["finish"] in ("stop", "length")
            if phase == "jnli":
                assert r["label"] in ("A", "B", "C") and r["prediction"] in (
                    "A",
                    "B",
                    "C",
                    "-",
                )
                assert int(r["correct"]) == int(r["label"] == r["prediction"])
                assert r["reasoning"] == "1" or (
                    r["finish"] == "length" and r["prediction"] == "-"
                )
            else:
                assert r["exact"] in ("0", "1")
                if phase == "long":
                    assert int(r["exact"]) <= float(r["f1"]) <= 1
        if phase == "jnli":
            assert Counter(x["label"] for x in group) == {"A": 7, "B": 7, "C": 18}
    print(phase, len(rows), "verified")


if __name__ == "__main__":
    for phase in ["sampling", "greedy"]:
        check_samples(phase, engines, ["jcqa", "gsm8k"], 60)
    for phase in ["aime-bf16", "aime-q5h"]:
        check_samples(phase, ["22"], ["aime25", "aime26"], 10)
    check_samples("long", configs, ["hotpotqa", "qasper"], 100)
    check_samples("jnli", engines, ["jnli"], 32)
    for name, labels, lengths in [
        ("speed", configs, [4096, 16384]),
        ("engines", engines, [4096]),
    ]:
        rows = read(name)
        expected = {(k, n, i) for k in labels for n in lengths for i in range(3)}
        assert (
            len(rows) == len(expected)
            and {(r["config"], int(r["input"]), int(r["trial"])) for r in rows}
            == expected
        )
        for r in rows:
            assert int(r["output"]) == 256
            assert all(
                math.isfinite(float(r[key])) and float(r[key]) > 0
                for key in [
                    "ttft_ms",
                    "tokens_per_second",
                    "seconds",
                    "device_peak_bytes",
                ]
            )
            assert (
                float(r["seconds"])
                >= float(r["ttft_ms"]) / 1000
                + 255 / float(r["tokens_per_second"])
                - 1e-6
            )
        print(name, len(rows), "verified")
