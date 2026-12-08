#!/usr/bin/env python3
"""Evaluate one model on the held-out test suites, served locally with SGLang.

    python scripts/evaluate.py IFM/K2-Horizon-3.7B k2_base
    python scripts/evaluate.py models/step90 k2_step90 --suites unans_64 partial_18

MODEL is a Hugging Face model id or a local directory (for example the output of merge_lora.py). Results go to
results/<TAG>/. Suites:

    pi_full_test_t15  all 2,530 test tasks (6 repos unseen in training), pi harness, 15 turns
    pi_test500_t5     500 of them (stratified by repository) with a 5-turn budget
    paired_24x7       24 tasks x all 7 harnesses, 15 turns
    unans_64          64 unanswerable tasks (the model should abstain)
    partial_18        18 compound tasks where one of two asked-for features exists
    capability        general capability retention: GSM8K, MMLU, HumanEval, IFEval (1,164 prompts, T=0)

Reruns skip finished suites and resume unfinished ones (agentic suites resume per episode). Needs the GPU environment
(scripts/setup_gpu_env.sh), data/dataset/test.parquet, data/eval/{unans_64,partial_18}.jsonl and the bare clones in
data/repos. Summarize with scripts/report.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = ["pi_full_test_t15", "pi_test500_t5", "paired_24x7", "unans_64", "partial_18", "capability"]
# suite -> extra arguments for scripts/eval/agent_eval.py
AGENT_SUITES = {
    "pi_full_test_t15": ["--profiles", "pi", "--limit", "0", "--max-turns", "15", "--concurrency", "36"],
    "pi_test500_t5": ["--profiles", "pi", "--limit", "500", "--max-turns", "5", "--concurrency", "56"],
    "paired_24x7": ["--paired", "--limit", "24", "--max-turns", "15", "--concurrency", "36", "--save-transcripts"],
}
SPECIAL_SUITES = {"unans_64": 36, "partial_18": 18}  # suite -> concurrency
POOL = "/dev/shm/mle_grep_pool"

# Server settings for one 96 GB GPU (RTX PRO 6000 Blackwell): with BF16 KV cache, flashinfer + page size 16 and at
# most ~36 concurrent 15-turn episodes keep the prefix cache hit rate high and avoid client timeouts. The same SGLang
# parsers read tool calls and reasoning in training (configs/train/*.yaml, mle_grep section).
SERVER = ["--trust-remote-code", "--tp", "1", "--dtype", "bfloat16", "--attention-backend", "flashinfer",
          "--page-size", "16", "--kv-cache-dtype", "auto", "--mem-fraction-static", "0.90", "--context-length", "65536",
          "--schedule-policy", "lpm", "--enable-mixed-chunk", "--disable-prefill-cuda-graph",
          "--cuda-graph-max-bs-decode", "96", "--reasoning-parser", "k2_horizon", "--tool-call-parser", "k2_horizon",
          "--host", "127.0.0.1"]


def finished(path: Path) -> bool:
    """The suite's report exists and recorded no failed episodes."""
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    return not (report.get("errors_count") or report.get("summary", {}).get("errors"))


def wait_for_server(server: subprocess.Popen, port: int, log: Path) -> None:
    for _ in range(600):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            pass
        if server.poll() is not None:
            sys.exit("SGLang exited during startup:\n" + "\n".join(log.read_text().splitlines()[-40:]))
        time.sleep(1)
    sys.exit(f"SGLang did not become healthy in 10 minutes; see {log}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="Hugging Face model id or local model directory")
    p.add_argument("tag", help="results go to results/<tag>/")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="medium", help="K2-Horizon reasoning effort")
    p.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    p.add_argument("--port", type=int, default=30000)
    args = p.parse_args()

    os.chdir(ROOT)
    out = ROOT / "results" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    Path(POOL).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OPENAI_BASE_URL": f"http://127.0.0.1:{args.port}/v1", "OPENAI_API_KEY": "EMPTY"}

    # Sampling used for every reported agentic eval.
    kwargs = json.dumps({"reasoning_effort": args.effort, "tool_call_format": "xml"})
    agent = ["--model", args.tag, "--temperature", "0.6", "--top-p", "0.95", "--max-tokens", "3072",
             "--chat-template-kwargs", kwargs, "--repos-dir", "data/repos", "--pool-dir", POOL]

    log = out / "sglang.log"
    with log.open("w") as log_file:
        server = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", "--model-path", args.model,
                                   "--served-model-name", args.tag, *SERVER, "--port", str(args.port)],
                                  stdout=log_file, stderr=subprocess.STDOUT)
    try:
        wait_for_server(server, args.port, log)
        for suite in args.suites:
            report = out / f"{suite}.json"
            if finished(report):
                print(f"skip {suite} (done)")
                continue
            print(f"== {suite}", flush=True)
            if suite in AGENT_SUITES:
                cmd = [sys.executable, "scripts/eval/agent_eval.py", "--data", "data/dataset/test.parquet",
                       "--reward-preset", "stage3_dense", "--no-hints", *agent, *AGENT_SUITES[suite],
                       "--checkpoint", str(out / f"{suite}.jsonl"), "--output", str(report)]
            elif suite in SPECIAL_SUITES:
                cmd = [sys.executable, "scripts/eval/special_sets.py", "--data", f"data/eval/{suite}.jsonl",
                       "--reward-preset", "stage3_dense", "--max-turns", "15",
                       "--concurrency", str(SPECIAL_SUITES[suite]), *agent, "--output", str(report)]
            else:
                cmd = [sys.executable, "scripts/eval/capability.py", "--model", args.tag, "--concurrency", "96",
                       "--max-tokens", "4096", "--temperature", "0.0",
                       "--chat-template-kwargs", json.dumps({"reasoning_effort": args.effort}), "--output", str(report)]
            subprocess.run(cmd, check=True, env=env)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
    print(f"results in {out.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
