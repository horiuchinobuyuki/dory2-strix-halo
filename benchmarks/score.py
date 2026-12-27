"""Export anonymized measurements. Run in the private directory after generation."""

import csv
import hashlib
import json
import re
import string
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

from run import configs, pins


def tokens(s):
    return re.sub(
        r"\b(a|an|the)\b",
        " ",
        s.lower().translate(str.maketrans("", "", string.punctuation)),
    ).split()


def grade(task, a, gold):
    a = a.strip()
    if not a:
        return 0, 0
    if task in ("hotpotqa", "qasper"):
        pred = tokens(a)
        if not pred:
            return 0, 0
        refs = [tokens(x) for x in gold]

        def f1(ref):
            overlap = sum((Counter(pred) & Counter(ref)).values())
            return 2 * overlap / (len(pred) + len(ref))

        return int(pred in refs), max(map(f1, refs))
    if task == "jcqa":
        hit = a.upper() == gold
    elif task == "gsm8k":
        m = re.findall(r"-?\d+(?:\.\d+)?", a.split("####")[-1].replace(",", ""))
        hit = bool(m) and Decimal(m[-1]) == Decimal(gold.replace(",", ""))
    elif task.startswith("aime"):
        m = re.findall(r"\\boxed\{\s*([0-9]{1,3})\s*\}", a) or re.findall(
            r"^\s*([0-9]{1,3})\s*$", a
        )
        hit = bool(m) and int(m[-1]) == gold
    else:
        raise ValueError(task)
    return int(hit), ""


def export(name, rows):
    assert rows
    with (Path("report") / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))


engines = ["d2s-bf16", "llama-bf16", "vllm-bf16", "d2s-q5h", "llama-q5"]


def quality(phase):
    gold = json.load(open("gold.json"))
    long = phase == "long"
    aime = phase.startswith("aime")
    tasks = (
        ("hotpotqa", "qasper")
        if long
        else (("aime25", "aime26") if aime else ("jcqa", "gsm8k"))
    )
    expected = {x for x in pins if x.split("/")[0] in tasks}
    rows = []
    for cfg in configs if long else (["22"] if aime else engines):
        seen = set()
        for path in sorted((Path("answers") / phase / cfg).glob("*.json")):
            r = json.loads(path.read_text())
            uid = r["id"]
            assert (
                uid in expected and uid not in seen and pins[uid] == r["prompt_sha256"]
            )
            seen.add(uid)
            p = r["params"]
            u = r["usage"]
            greedy = phase in ("long", "greedy")
            rep = -1 if greedy else 0
            seed = (
                int(hashlib.sha256(f"{uid}/{rep}".encode()).hexdigest()[:8], 16)
                % 2147483647
            )
            assert r["rep"] == rep and p["seed"] == seed and p["top_k"] == 0
            assert (p["temperature"], p["top_p"]) == ((0, 1) if greedy else (1, 0.95))
            assert p["max_tokens"] == (32768 if aime else 4096)
            assert (
                r["thinking"] == aime
                and p.get(
                    "enable_thinking",
                    p.get("chat_template_kwargs", {}).get("enable_thinking"),
                )
                == aime
            )
            assert r["engine"] == ("d2s" if long or aime else cfg.split("-")[0])
            assert (r["pf"], r["k"]) == (tuple(map(int, cfg)) if long else (2, 2))
            if r["engine"] == "d2s":
                assert (
                    p["prefill_loops"],
                    p["num_loops"],
                    p["prefill_tail_tokens"],
                ) == (r["pf"], r["k"], 256)
            hit, f1 = grade(uid.split("/")[0], r["answer"], gold[uid])
            rows.append(
                dict(
                    config=cfg,
                    id=uid,
                    sha256=pins[uid],
                    seed=seed,
                    input=u["prompt_tokens"],
                    output=u["completion_tokens"],
                    finish=r["finish"],
                    empty=int(not r["answer"]),
                    exact=hit,
                    f1=f1,
                )
            )
        if seen != expected:
            raise ValueError(f"{phase}/{cfg}: {len(seen)} of {len(expected)}")
    export(phase + ".csv", rows)


def timing(phase):
    rows = []
    for cfg in configs if phase == "speed" else engines:
        for n in [4096, 16384] if phase == "speed" else [4096]:
            if phase == "speed":
                pf, k = map(int, cfg)
                engine, w = "d2s", "q5h"
            else:
                engine, w = cfg.split("-")
                pf = k = 2
            kv, mode = ("q8", "last_loop") if w == "q5h" else ("bf16", "per_loop")
            if w == "q5":
                kv, mode = "q8_0", "last_loop"
            d = Path(phase) / (
                f"{engine}-{w}-{kv}-{mode}-{n}-256-1-{k}"
                + (f"-prefix{pf}" if pf != k else "")
            )
            for i in range(3):
                x = json.loads((d / f"{i}.json").read_text())
                assert [
                    x[j]
                    for j in [
                        "engine",
                        "w",
                        "kv",
                        "mode",
                        "n",
                        "out",
                        "b",
                        "k",
                        "round",
                    ]
                ] == [engine, w, kv, mode, n, 256, 1, k, i]
                assert x.get("prefix", k) == pf and len(x["rows"]) == 1
                a = x["rows"][0]
                assert (
                    a["finish"] == "length"
                    and a["index"] == i
                    and a["decode_window"] > 0
                )
                rows.append(
                    dict(
                        config=cfg,
                        input=n,
                        output=256,
                        trial=i,
                        ttft_ms=1000 * a["ttft"],
                        tokens_per_second=255 / a["decode_window"],
                        seconds=a["seconds"],
                        device_peak_bytes=x["peak"],
                    )
                )
    export(phase + ".csv", rows)


if __name__ == "__main__":
    Path("report").mkdir(exist_ok=True)
    for phase in sys.argv[1:] or [
        "engines",
        "sampling",
        "greedy",
        "speed",
        "long",
        "aime-bf16",
        "aime-q5h",
    ]:
        (timing if phase in ("speed", "engines") else quality)(phase)
