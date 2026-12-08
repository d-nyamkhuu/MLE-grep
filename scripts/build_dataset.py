#!/usr/bin/env python3
"""Optional: build the MLE-grep dataset from GitHub.

The published dataset is nyamkhuu/MLE-grep (scripts/download.py fetches it); run this to rebuild it or to build
one over your own repositories (configs/data/repos.yaml).

    OPENAI_BASE_URL=... OPENAI_API_KEY=... python scripts/build_dataset.py [--repos owner/name ...]

Needs an authenticated `gh` CLI and the bare clones from clone_repos.py. Stages, each resumable:

    fetch       merged PRs and linked issues per repo (data/raw/)
    build       ground-truth spans from the diffs, cleaned queries, audit (data/processed/dataset.jsonl)
    validate    every span resolves in the bare clones (data/repos/)
    paraphrase  6 query styles per task with an LLM (the reported dataset used gpt-6-luna)
    export-hf   train / validation / test Parquet splits; test = test_repos in the config (data/hf_export/)

The splits are then copied to data/dataset/, where scripts/download.py puts the published ones.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
from mle_grep_data.cli import main


def run() -> int:
    repo_args = sys.argv[1:]
    if {"-h", "--help"} & set(repo_args):
        print(__doc__)
        return 0
    os.chdir(ROOT)
    for stage in (["fetch", *repo_args], ["build", *repo_args], ["validate"], ["paraphrase"], ["export-hf"]):
        print(f"== {stage[0]}", flush=True)
        if code := main(stage):
            return code
    out = ROOT / "data/dataset"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        shutil.copyfile(ROOT / f"data/hf_export/data/{split}-00000-of-00001.parquet", out / f"{split}.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(run())
