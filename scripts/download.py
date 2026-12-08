#!/usr/bin/env python3
"""Download the dataset and the frozen pipeline outputs from the Hugging Face Hub.

build_dataset.py, rollouts.py, denoise.py and the unanswerable-task generators call LLMs, so rerunning them gives different files. The files the reported run used are published, so
any step can start from them. Each group lands where the scripts expect it (see README, "Data layout"):

    dataset   data/dataset/{train,validation,test}.parquet             the MLE-grep dataset (build_dataset.py)
    pipeline  data/rollouts, data/denoised, data/tiers.jsonl,          inputs and outputs of rollouts.py to build_rl_dataset.py, val and test
              data/unanswerable, data/eval, data/rl                    sets
    results   results/k2_base, results/k2_step90                       the reported evaluate.py outputs

    python scripts/download.py                      # dataset + pipeline
    python scripts/download.py --groups results     # to rerun report.py on the reported evals
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

GROUPS = {
    "pipeline": [
        "data/rollouts/*", "data/denoised/*", "data/tiers.jsonl", "data/unanswerable/*", "data/rl/*",
        "data/eval/val_100.parquet", "data/eval/unans_64.jsonl", "data/eval/partial_18.jsonl",
    ],
    "results": ["results/*"],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--groups", nargs="+", choices=["dataset", *GROUPS], default=["dataset", "pipeline"])
    p.add_argument("--dataset-repo", default="nyamkhuu/MLE-grep")
    p.add_argument("--artifacts-repo", default="nyamkhuu/MLE-grep-pipeline")
    p.add_argument("--revision", default=None, help="Pin a revision of the artifacts repo")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]

    if "dataset" in args.groups:
        out = root / "data" / "dataset"
        out.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            src = hf_hub_download(args.dataset_repo, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
            shutil.copyfile(src, out / f"{split}.parquet")
            print(f"data/dataset/{split}.parquet")

    patterns = [pat for g in args.groups if g in GROUPS for pat in GROUPS[g]]
    if patterns:
        snapshot_download(
            args.artifacts_repo, repo_type="dataset", revision=args.revision, allow_patterns=patterns, local_dir=root
        )
        print(f"{', '.join(g for g in args.groups if g in GROUPS)} -> {root}")


if __name__ == "__main__":
    main()
