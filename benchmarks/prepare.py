"""Run from runs/dory2. Keep prompts and answer keys outside git."""

import hashlib
import json
import zipfile
from pathlib import Path

import pyarrow.parquet as pq


def lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


out = Path("data")
out.mkdir(exist_ok=True)
manifest = []
answers = {}


def add(name, split, rows, thinking=False):
    pins = json.loads(Path(__file__).with_name("night-samples.json").read_text())

    n = sum(k.startswith(name + "/") for k in pins)
    rows = [r for r in rows if name + "/" + str(r[0]) in pins]
    rep = 1
    rows = sorted(
        rows, key=lambda t: sha("dory2-v1/" + name + "/" + split + "/" + str(t[0]))
    )[:n]
    assert len(rows) == n
    with (out / (name + ".jsonl")).open("w") as f:
        for uid, prompt, gold in rows:
            key = f"{name}/{uid}"
            assert key not in answers
            answers[key] = gold
            item = dict(
                id=key,
                prompt_sha256=sha(prompt),
                thinking=thinking,
                repeats=rep,
                max_tokens=8192 if name == "jnli" else 32768 if thinking else 4096,
            )
            assert pins[key] == item["prompt_sha256"]
            print(json.dumps(dict(**item, prompt=prompt), ensure_ascii=False), file=f)
    print(name, n, "questions", n * rep, "generations")


add(
    "jcqa",
    "valid",
    [
        (
            x["q_id"],
            x["question"]
            + "\n"
            + "\n".join("ABCDE"[i] + ". " + x["choice" + str(i)] for i in range(5))
            + "\n正解の選択肢を英大文字1文字（A〜E）のみで答えてください。",
            "ABCDE"[int(x["label"])],
        )
        for x in lines("JGLUE/datasets/jcommonsenseqa-v1.3/valid-v1.3.json")
    ],
)
add(
    "gsm8k",
    "main/test",
    [
        (
            i,
            x["question"] + "\nShow your work and write the final number after ####.",
            x["answer"].split("####")[-1].strip(),
        )
        for i, x in enumerate(pq.read_table("test-00000-of-00001.parquet").to_pylist())
    ],
)
for name, file in [("aime25", "test.jsonl"), ("aime26", "aime2026.jsonl")]:
    add(
        name,
        "test",
        [
            (
                x["id"],
                x["problem"]
                + r" Please reason step by step, and put your final answer in \boxed{}.",
                int(x["answer"]),
            )
            for x in lines(file)
        ],
        True,
    )
z = zipfile.ZipFile("data.zip")
templates = json.load(open("LongBench/LongBench/config/dataset2prompt.json"))
for name in ["hotpotqa", "qasper"]:
    rows = [json.loads(l) for l in z.read("data/" + name + ".jsonl").splitlines()]
    add(
        name,
        "test",
        [(x["_id"], templates[name].format(**x), x["answers"]) for x in rows],
    )
j = Path("JGLUE/datasets")
add(
    "jnli",
    "valid",
    [
        (
            x["sentence_pair_id"],
            f"前提：{x['sentence1']}\n仮説：{x['sentence2']}\n前提と仮説の関係を選んでください。\nA. 含意\nB. 矛盾\nC. 中立\n正解の選択肢を英大文字1文字（A〜C）のみで答えてください。",
            {"entailment": "A", "contradiction": "B", "neutral": "C"}[x["label"]],
        )
        for x in lines(j / "jnli-v1.3/valid-v1.3.json")
    ],
    True,
)
json.dump(answers, open("gold.json", "w"), ensure_ascii=False)
