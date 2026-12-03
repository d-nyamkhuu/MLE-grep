#!/usr/bin/env bash
# Step 1: bare-clone the repositories listed in configs/data/repos.yaml into data/repos/.
# The environment checks tasks out from these clones; dataset building (step 2) reads them too.
#
#   scripts/01_clone_repos.sh [--repos owner/name ...] [--protocol ssh]
#
# All 42 repositories (36 train, 6 held-out test) take about 12 GB. Rerunning fetches new commits.
# To add your own repository, append it to `repos:` in configs/data/repos.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m gh_grep_data.cli clone --workers 6 "$@"
