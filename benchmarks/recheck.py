"""Fresh servers, natural EOS and non-streaming output. Record only hashes and first differences."""

import concurrent.futures as futures
import hashlib
import json
from pathlib import Path

from serving import cmd, metrics, raw, tasks
from worker import request, server


def ask(job):
    label, text, k = job
    body = dict(
        model="dory",
        prompt=text,
        num_loops=k,
        prefill_loops=k,
        temperature=0,
        top_p=1,
        seed=42,
        max_tokens=256 if label.startswith("colors") else 128,
        stream=False,
        ignore_eos=False,
        enable_thinking=False,
    )
    r = request("/v1/completions", body)
    choice = r["choices"][0]
    return (choice["text"], choice["finish_reason"], r["usage"]["completion_tokens"])


def compare(name, jobs, limit, flags, refs):
    result = []
    with server(cmd(4480 if limit > 1 else 4096, limit) + flags, "natural-" + name):
        start = metrics()
        with futures.ThreadPoolExecutor(limit) as pool:
            for (label, _, k), answer in zip(jobs, pool.map(ask, jobs)):
                text, reason, n = answer
                if name == "plain":
                    refs.setdefault((label, k), answer)
                expected = refs[label, k][0]
                common = next(
                    (i for i, (a, b) in enumerate(zip(text, expected)) if a != b),
                    min(len(text), len(expected)),
                )
                result.append(
                    dict(
                        id=label,
                        k=k,
                        output=n,
                        finish=reason,
                        sha256=hashlib.sha256(text.encode()).hexdigest(),
                        match=text == expected,
                        shared_chars=common,
                    )
                )
        count = (
            metrics()["d2s_nan_guard_events_total"]
            - start["d2s_nan_guard_events_total"]
        )
    print(name, len(result), sum(r["match"] for r in result), count, flush=True)
    return dict(name=name, rows=result, nan_guard=count)


def main():
    Path("logs").mkdir(exist_ok=True)
    Path("report").mkdir(exist_ok=True)
    refs = {}
    spec = [(label, text, k) for k in (2, 4) for label, text in tasks.items()]
    experiments = [compare("plain", spec, 1, [], refs)]
    for name, flags in [("draft", ["--loop-draft"]), ("lookup", ["--prompt-lookup"])]:
        experiments.append(compare(name, spec * 2, 1, flags, refs))
    mixed = [("colors-" + str(i), raw(i, 4096), i + 1) for i in range(4)]
    fixed = [(label, text, 2) for label, text, k in mixed]
    with server(cmd(4480, 8), "natural-solo"):
        for job in fixed + mixed:
            refs[job[0], job[2]] = ask(job)
    experiments.append(
        dict(
            name="solo",
            rows=[
                dict(
                    id=label,
                    k=k,
                    output=n,
                    finish=reason,
                    sha256=hashlib.sha256(t.encode()).hexdigest(),
                )
                for (label, k), (t, reason, n) in refs.items()
                if label.startswith("colors")
            ],
        )
    )
    for name, flags in [
        ("default", []),
        ("aligned", ["--prefill-chunk", "4096", "--idle-prefill-chunk", "4096"]),
    ]:
        for group, jobs in [("fixed", fixed), ("mixed", mixed)]:
            experiments.append(compare(name + "-" + group, jobs * 4, 8, flags, refs))
    Path("report/natural.json").write_text(json.dumps(experiments, indent=2) + "\n")


if __name__ == "__main__":
    main()
