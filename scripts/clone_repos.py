#!/usr/bin/env python3
"""Bare-clone the repositories listed in configs/data/repos.yaml into data/repos/.

The environment checks tasks out from these clones; build_dataset.py reads them too.

    python scripts/clone_repos.py [--repos owner/name ...] [--protocol ssh] [--workers 6]

All 42 repositories (36 train, 6 held-out test) take about 12 GB. Rerunning fetches new commits.
To add your own repository, append it to `repos:` in configs/data/repos.yaml.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # run without installing
from mle_grep_data.cli import main

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main(["clone", "--workers", "6", *sys.argv[1:]]))
