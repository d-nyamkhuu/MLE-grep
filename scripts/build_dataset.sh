#!/usr/bin/env bash
# Optional: build the MLE-grep dataset from GitHub. The published dataset is
# nyamkhuu/MLE-grep (scripts/download.py fetches it); run this to rebuild it or to build one over
# your own repositories (configs/data/repos.yaml).
#
#   OPENAI_BASE_URL=... OPENAI_API_KEY=... scripts/build_dataset.sh [--repos owner/name ...]
#
# Needs an authenticated `gh` CLI. Stages, each resumable:
#   fetch       merged PRs and linked issues per repo (data/raw/)
#   build       ground-truth spans from the diffs, cleaned queries, audit (data/processed/dataset.jsonl)
#   validate    every span resolves in the bare clones (data/repos/, clone_repos.sh)
#   paraphrase  6 query styles per task with an LLM (the reported dataset used gpt-6-luna)
#   export-hf   train / validation / test Parquet splits; test = test_repos in the config (data/hf_export/)
# The splits it writes are the files scripts/download.py puts in data/dataset/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"  # src/ is not installed
python -m mle_grep_data.cli fetch "$@"
python -m mle_grep_data.cli build "$@"
python -m mle_grep_data.cli validate
python -m mle_grep_data.cli paraphrase
python -m mle_grep_data.cli export-hf
mkdir -p data/dataset
for split in train validation test; do
  cp "data/hf_export/data/${split}-00000-of-00001.parquet" "data/dataset/${split}.parquet"
done
