"""Validate the depth study. Keep partial rows but compare only matching questions."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from night import catalog, schedules
from score import grade


def evaluate(label, cfg, p, gold):
    r = json.loads(p.read_text())
    uid = r["id"]
    task = uid.split("/")[0]
    pf, k = map(int, cfg)
    params = r["params"]
    think = task in ("jnli", "aime25", "aime26")
    rep = -1 if label.endswith("greedy") else int(label.split("-")[-1])
    limit = (
        8192
        if task == "jnli"
        else 65536
        if label.startswith("aime64")
        else 32768
        if think
        else 4096
    )
    assert catalog[uid] == r["prompt_sha256"]
    assert (r["pf"], r["k"], r["rep"], r["engine"]) == (pf, k, rep, "d2s")
    assert (
        params["prefill_loops"],
        params["num_loops"],
        params["prefill_tail_tokens"],
    ) == (pf, k, 256)
    assert r["thinking"] == params["enable_thinking"] == think
    assert params["max_tokens"] == limit and params["top_k"] == 0
    assert (params["temperature"], params["top_p"]) == (
        (0, 1) if rep == -1 else (1, 0.95)
    )
    assert (
        params["seed"]
        == int(hashlib.sha256(f"{uid}/{rep}".encode()).hexdigest()[:8], 16) % 2147483647
    )
    assert (
        r["usage"]["prompt_tokens"] > 0 and 0 < r["usage"]["completion_tokens"] <= limit
    )
    assert r["finish"] in ("length", "stop")
    a = r["answer"].strip()
    if think and not r["think_closed"] and not r["reasoning_field"]:
        assert not a and r["finish"] == "length"
    if task == "jnli":
        guess = a.upper() if a.upper() in ("A", "B", "C") else "-"
        exact, f1 = int(guess == gold[uid]), ""
    else:
        exact, f1 = grade(task, a, gold[uid])
        guess = ""
    return dict(
        study=label,
        config=cfg,
        id=uid,
        sha256=catalog[uid],
        seed=params["seed"],
        input=r["usage"]["prompt_tokens"],
        output=r["usage"]["completion_tokens"],
        finish=r["finish"],
        empty=int(not a),
        exact=exact,
        f1=f1,
        label=gold[uid] if task == "jnli" else "",
        prediction=guess,
    )


def generate():
    gold = json.load(open("gold.json"))
    rows = []
    for p in sorted(Path("night").glob("*/*/*.json")):
        rows.append(evaluate(p.parent.parent.name, p.parent.name, p, gold))
    # Reuse the original Q5H responses, without evaluating them twice.
    for phase, label, cfg in [
        ("jnli", "jnli-0", "d2s-q5h"),
        ("aime-q5h", "aime-0", "22"),
    ]:
        for p in sorted(Path("answers", phase, cfg).glob("*.json")):
            rows.append(evaluate(label, "22", p, gold))
    for p in sorted(Path("answers/long").glob("*/*.json")):
        rows.append(evaluate("long-greedy", p.parent.name, p, gold))
    unique = {(x["study"], x["config"], x["id"]) for x in rows}
    assert len(unique) == len(rows)
    Path("report").mkdir(exist_ok=True)
    with open("report/depth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "verified rows")


def summarize(path):
    groups = {}
    for r in csv.DictReader(open(path)):
        label = r["study"]
        task = r["id"].split("/")[0]
        groups.setdefault((label, task), {}).setdefault(r["config"], {})[r["id"]] = r
    summaries = []
    for (label, task), by in sorted(groups.items()):
        cfgs = (
            ["22"]
            if label.startswith("aime64")
            else schedules + (["14", "24"] if label.startswith("long") else [])
        )
        matched = set.intersection(*(set(by.get(cfg, {})) for cfg in cfgs))
        print(
            label,
            task,
            "available",
            [len(by.get(cfg, {})) for cfg in cfgs],
            "paired",
            len(matched),
        )
        if not matched:
            continue
        for cfg in cfgs:
            data = [by[cfg][uid] for uid in sorted(matched)]
            exact = sum(int(x["exact"]) for x in data)
            rate = 100 * mean(float(x["f1"] or x["exact"]) for x in data)
            recalls = []
            if task == "jnli":
                for cat in "ABC":
                    filtered = [int(x["exact"]) for x in data if x["label"] == cat]
                    if filtered:
                        recalls.append(mean(filtered))
            summaries.append(
                dict(
                    study=label,
                    task=task,
                    config=cfg,
                    n=len(data),
                    exact=exact,
                    score=round(rate, 3),
                    balanced=round(100 * mean(recalls), 3) if len(recalls) == 3 else "",
                    length=sum(x["finish"] == "length" for x in data),
                    empty=sum(int(x["empty"]) for x in data),
                    avg_output=round(mean(int(x["output"]) for x in data), 1),
                )
            )
    if summaries:
        with open(path.with_name("depth-summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(summaries)


if __name__ == "__main__":
    if Path("night").is_dir():
        generate()
        summarize(Path("report/depth.csv"))
    else:
        summarize(Path(__file__).with_name("depth.csv"))
