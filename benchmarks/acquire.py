"""Fetch pinned evaluation sources into an empty private working directory."""

import json
import subprocess
from pathlib import Path

pins = json.loads(Path(__file__).with_name("versions.json").read_text())


def download(url, name):
    tmp = Path(name + ".tmp")
    subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(tmp), url], check=True)
    tmp.replace(name)


for repo in ["THUDM/LongBench", "yahoojapan/JGLUE"]:
    name = repo.split("/")[1]
    if not Path(name).exists():
        subprocess.run(["git", "init", name], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                name,
                "fetch",
                "--depth=1",
                "https://github.com/" + repo + ".git",
                pins[name],
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", name, "checkout", "--detach", "FETCH_HEAD"], check=True
        )
    assert (
        subprocess.check_output(
            ["git", "-C", name, "rev-parse", "HEAD"], text=True
        ).strip()
        == pins[name]
    )
for p in "openai/gsm8k:main/test-00000-of-00001.parquet math-ai/aime25:test.jsonl math-ai/aime26:aime2026.jsonl THUDM/LongBench:data.zip".split():
    dataset, f = p.split(":")
    rev = pins[dataset.replace("/", "--")]
    download(
        f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/{f}", Path(f).name
    )
