#!/usr/bin/env bash
# Evaluate one model on the held-out test suites, served locally with SGLang.
#
#   scripts/evaluate.sh <model> <tag> [effort]
#
#   <model>   HF model id or local directory, e.g. IFM/K2-Horizon-3.7B or models/step90 (merge_lora.py)
#   <tag>     results go to results/<tag>/
#   effort    K2-Horizon reasoning effort: low | medium (default) | high
#
# Suites (set SUITES to run a subset, e.g. SUITES="unans_64 partial_18"):
#   pi_full_test_t15  all 2,530 test tasks (6 repos unseen in training), pi harness, 15 turns
#   pi_test500_t5     500 of them (stratified by repository) with a 5-turn budget
#   paired_24x7       24 tasks x all 7 harnesses, 15 turns
#   unans_64          64 unanswerable tasks (the model should abstain)
#   partial_18        18 compound tasks where one of two asked-for features exists
#   capability        general capability retention: GSM8K, MMLU, HumanEval, IFEval (1,164 prompts, T=0)
#
# Reruns skip finished suites and resume unfinished ones (agentic suites resume per episode). Needs the GPU environment
# (scripts/setup_gpu_env.sh), data/dataset/test.parquet,
# data/eval/{unans_64,partial_18}.jsonl and the bare clones in data/repos. Summarize with scripts/report.py.
set -euo pipefail

MODEL="${1:?usage: scripts/evaluate.sh <model> <tag> [effort]}"
TAG="${2:?usage: scripts/evaluate.sh <model> <tag> [effort]}"
EFFORT="${3:-medium}"
SUITES="${SUITES:-pi_full_test_t15 pi_test500_t5 paired_24x7 unans_64 partial_18 capability}"
PORT="${PORT:-30000}"

cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"  # src/ is not installed
OUT="results/${TAG}"
POOL=/dev/shm/mle_grep_pool
mkdir -p "${OUT}" "${POOL}"
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1" OPENAI_API_KEY=EMPTY

# Sampling used for every reported agentic eval.
KW="{\"reasoning_effort\":\"${EFFORT}\",\"tool_call_format\":\"xml\"}"
AGENT=(--model "${TAG}" --temperature 0.6 --top-p 0.95 --max-tokens 3072 --chat-template-kwargs "${KW}"
       --repos-dir data/repos --pool-dir "${POOL}")

# The same SGLang parsers parse tool calls and reasoning in training (configs/train/*.yaml, mle_grep section).
# Server settings for one 96 GB GPU (RTX PRO 6000 Blackwell): with BF16 KV cache, flashinfer + page size 16 and
# at most ~36 concurrent 15-turn episodes keep the prefix cache hit rate high and avoid client timeouts.
python -m sglang.launch_server --model-path "${MODEL}" --served-model-name "${TAG}" --trust-remote-code \
  --tp 1 --dtype bfloat16 --attention-backend flashinfer --page-size 16 --kv-cache-dtype auto \
  --mem-fraction-static 0.90 --context-length 65536 --schedule-policy lpm --enable-mixed-chunk \
  --disable-prefill-cuda-graph --cuda-graph-max-bs-decode 96 \
  --reasoning-parser k2_horizon --tool-call-parser k2_horizon --host 127.0.0.1 --port "${PORT}" \
  > "${OUT}/sglang.log" 2>&1 &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null || true' EXIT
for _ in $(seq 1 600); do
  curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null && break
  kill -0 "${SERVER}" 2>/dev/null || { tail -n 40 "${OUT}/sglang.log" >&2; exit 1; }
  sleep 1
done

finished() {  # the suite's report exists and recorded no failed episodes
  [[ -f "${OUT}/$1.json" ]] && python -c 'import json, sys; d = json.load(open(sys.argv[1]))
sys.exit(int(bool(d.get("errors_count") or d.get("summary", {}).get("errors"))))' "${OUT}/$1.json"
}

agent_suite() {  # <suite> <mle_grep_env.cli eval args...>
  local suite="$1"; shift
  finished "${suite}" && { echo "skip ${suite} (done)"; return; }
  echo "== ${suite}"
  python -m mle_grep_env.cli eval --data data/dataset/test.parquet --reward-preset stage3_dense --no-hints \
    "${AGENT[@]}" "$@" --checkpoint "${OUT}/${suite}.jsonl" --output "${OUT}/${suite}.json"
}

special_suite() {  # <suite> <concurrency>
  finished "$1" && { echo "skip $1 (done)"; return; }
  echo "== $1"
  python scripts/eval/special_sets.py --data "data/eval/$1.jsonl" --reward-preset stage3_dense --max-turns 15 \
    --concurrency "$2" "${AGENT[@]}" --output "${OUT}/$1.json"
}

for suite in ${SUITES}; do
  case "${suite}" in
    pi_full_test_t15) agent_suite "${suite}" --profiles pi --limit 0 --max-turns 15 --concurrency 36 ;;
    pi_test500_t5) agent_suite "${suite}" --profiles pi --limit 500 --max-turns 5 --concurrency 56 ;;
    paired_24x7) agent_suite "${suite}" --paired --limit 24 --max-turns 15 --concurrency 36 --save-transcripts ;;
    unans_64) special_suite "${suite}" 36 ;;
    partial_18) special_suite "${suite}" 18 ;;
    capability)
      finished capability && { echo "skip capability (done)"; continue; }
      echo "== capability"
      python scripts/eval/capability.py --model "${TAG}" --concurrency 96 --max-tokens 4096 --temperature 0.0 \
        --chat-template-kwargs "{\"reasoning_effort\":\"${EFFORT}\"}" --output "${OUT}/capability.json" ;;
    *) echo "unknown suite ${suite}" >&2; exit 2 ;;
  esac
done
echo "results in ${OUT}/"
