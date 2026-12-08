#!/usr/bin/env python3
"""Run the multi-turn search evaluation on dataset tasks against an OpenAI-compatible model.

    OPENAI_BASE_URL=... OPENAI_API_KEY=... python scripts/eval/agent_eval.py --data data/dataset/test.parquet \
        --model <name> --profiles pi --max-turns 15 --output results/<tag>/run.json

scripts/evaluate.py runs it once per suite; see --help for every option.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.cli import main

if __name__ == "__main__":
    sys.exit(main(["eval", *sys.argv[1:]]))
