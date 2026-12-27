"""Report only repetitions covering all question IDs and all K schedules."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from night import catalog, schedules
from summarize import bootstrap


def main():
    data = defaultdict(lambda: defaultdict(dict))
    with Path(__file__).with_name("depth.csv").open() as f:
        for r in csv.DictReader(f):
            task = r["id"].split("/")[0]
            assert catalog[r["id"]] == r["sha256"]
            group = data[task, r["study"]][r["config"]]
            assert r["id"] not in group
            group[r["id"]] = r
    for key in schedules + ["14", "24"]:

        def scores(k):
            return {
                uid: float(row["f1"])
                for t in ("hotpotqa", "qasper")
                for uid, row in data[t, "long-greedy"][k].items()
            }

        current = scores(key)
        assert len(current) == 200
        print(
            "long-greedy",
            key,
            round(mean(current.values()) * 100, 2),
            [round(x, 2) for x in bootstrap(current, scores("44"))],
        )
    for tasks, study, keys in [
        (("jnli",), "jnli", schedules),
        (("hotpotqa", "qasper"), "long", schedules + ["14", "24"]),
    ]:
        valid = []
        for i in range(10):
            label = f"{study}-{i}"
            if all(
                set(data[t, label][k])
                == {uid for uid in catalog if uid.startswith(t + "/")}
                for k in keys
                for t in tasks
            ):
                valid.append(label)
        print(study, valid)
        if not valid:
            continue
        for k in keys:
            sample = [
                r for label in valid for t in tasks for r in data[t, label][k].values()
            ]
            correct = sum(int(r["exact"]) for r in sample)
            recalls = []
            if study == "jnli":
                for cat in "ABC":
                    subset = [r for r in sample if r["label"] == cat]
                    recalls.append(mean(int(r["exact"]) for r in subset))
            print(
                k,
                correct,
                len(sample),
                round(100 * mean(float(r["f1"] or r["exact"]) for r in sample), 2),
                round(100 * mean(recalls), 2) if recalls else "-",
                round(mean(int(r["output"]) for r in sample), 1),
                sum(r["finish"] == "length" for r in sample),
            )


if __name__ == "__main__":
    main()
