#!/usr/bin/env python3
"""Large-scale (n=1,164) General Capability Retention & Catastrophic-Forgetting Benchmark.

Evaluates any OpenAI-compatible model endpoint (e.g. SGLang serving a base and an RL-tuned model)
across 4 standard, deterministically verified public benchmarks:
  1. GSM8K (openai/gsm8k, test, n=400)         — mathematical reasoning (exact numeric match)
  2. MMLU (cais/mmlu, test, n=400 stratified)  — world knowledge across STEM/Humanities/Social/Other
  3. HumanEval (openai/openai_humaneval, n=164)— Python code generation (sandboxed unit tests, pass@1)
  4. IFEval (google/IFEval, n=200 verifiable)  — strict verifiable instruction-following constraints
  + Cross-cutting coding-tool leakage & response-style audit across all 1,164 prompts.

Also provides `--compare BASE.json FINAL.json` for paired McNemar exact significance tests
and 95% confidence intervals on Δ(Final - Base).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # run without installing
from mle_grep_env.llm import complete, make_client

# ---------------------------------------------------------------------------
# MMLU 57-subject -> 4 standard Hendrycks macro-categories
# ---------------------------------------------------------------------------
MMLU_STEM = {
    "abstract_algebra", "astronomy", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_physics",
    "computer_security", "conceptual_physics", "electrical_engineering",
    "elementary_mathematics", "high_school_biology", "high_school_chemistry",
    "high_school_computer_science", "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "machine_learning",
}
MMLU_HUMANITIES = {
    "formal_logic", "high_school_european_history", "high_school_us_history",
    "high_school_world_history", "international_law", "jurisprudence",
    "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
    "prehistory", "professional_law", "world_religions",
}
MMLU_SOCIAL = {
    "econometrics", "high_school_geography", "high_school_government_and_politics",
    "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
    "human_sexuality", "professional_psychology", "public_relations",
    "security_studies", "sociology", "us_foreign_policy",
}


def _mmlu_category(subject: str) -> str:
    if subject in MMLU_STEM:
        return "STEM"
    if subject in MMLU_HUMANITIES:
        return "Humanities"
    if subject in MMLU_SOCIAL:
        return "Social Sciences"
    return "Other"


# ---------------------------------------------------------------------------
# Tool-leakage detector (checks for RL coding-agent artifacts in general chat)
# ---------------------------------------------------------------------------
TOOL_LEAK_PATTERNS = [
    re.compile(r"<\|tool_call>"),
    re.compile(r"<tool_call\|>"),
    re.compile(r"<ifm\|tool_calls?>"),
    re.compile(r"\bcall:(?:submit|grep|read_file|glob|list_dir|search_files)\{"),
    re.compile(r'"spans"\s*:\s*\['),
]


def detect_tool_leak(text: str) -> list[str]:
    hits = []
    for pat in TOOL_LEAK_PATTERNS:
        if pat.search(text or ""):
            hits.append(pat.pattern)
    return hits


# ---------------------------------------------------------------------------
# 1. GSM8K numeric extraction & grading
# ---------------------------------------------------------------------------
def _normalize_num(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k_gold(answer_text: str) -> float | None:
    m = re.search(r"####\s*(-?[\d,\.]+)", answer_text)
    if m:
        return _normalize_num(m.group(1))
    return None


def extract_gsm8k_pred(response: str) -> float | None:
    if not response:
        return None
    # Prefer explicit #### or \boxed{...} or "Final Answer: ..."
    m = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", response)
    if m:
        return _normalize_num(m.group(1))
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", response)
    if boxed:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", boxed[-1])
        if nums:
            return _normalize_num(nums[-1])
    ans_m = re.findall(r"(?:final answer|the answer is|answer)\s*(?:is|:|=)\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", response, re.IGNORECASE)
    if ans_m:
        return _normalize_num(ans_m[-1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", response)
    if nums:
        return _normalize_num(nums[-1])
    return None


def grade_gsm8k(response: str, gold_text: str) -> bool:
    g = extract_gsm8k_gold(gold_text)
    p = extract_gsm8k_pred(response)
    if g is None or p is None:
        return False
    return abs(g - p) <= 1e-4


# ---------------------------------------------------------------------------
# 2. MMLU A/B/C/D extraction & grading
# ---------------------------------------------------------------------------
LETTERS = ["A", "B", "C", "D"]


def extract_mmlu_pred(response: str) -> str | None:
    if not response:
        return None
    # Check explicit answer formats first
    for pat in [
        r"\\boxed\{\s*(?:\\text\{)?([A-D])(?:\})?\s*\}",
        r"(?:final answer|the correct answer|the answer|answer)\s*(?:is|:|=)\s*\**\(?([A-D])\)?\**\b",
        r"^\s*\**\(?([A-D])\)?\**\s*(?:[\.\):]|$)",
    ]:
        matches = re.findall(pat, response, re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()
    # Fallback: last standalone A/B/C/D letter in final 120 chars
    tail = response[-160:]
    standalone = re.findall(r"\b([A-D])\b", tail)
    if standalone:
        return standalone[-1].upper()
    return None


# ---------------------------------------------------------------------------
# 3. HumanEval Python extraction & sandboxed test execution
# ---------------------------------------------------------------------------
def extract_python_code(response: str, prompt: str, entry_point: str) -> str:
    if not response:
        return prompt
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
    code = blocks[-1] if blocks else response
    # If model wrote the full function including `def <entry_point>`, use it with imports from prompt;
    # otherwise append indented completion to prompt.
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", code):
        # Preserve any imports/helpers from prompt before the function def
        def_idx = prompt.find(f"def {entry_point}")
        header = prompt[:def_idx] if def_idx > 0 else ""
        return header + "\n" + code
    return prompt + "\n" + code


def grade_humaneval(response: str, prompt: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    full_code = extract_python_code(response, prompt, entry_point)
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return True, "ok"
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            return False, (err[-1][:160] if err else f"rc={proc.returncode}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:160]


# ---------------------------------------------------------------------------
# 4. IFEval verifiable instruction checkers (faithful pure-Python implementation)
# ---------------------------------------------------------------------------
def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "").strip().lower()
    if rel in ("less than", "<"):
        return actual < target
    if rel in ("at least", ">=", "at least equal to"):
        return actual >= target
    if rel in ("at most", "<="):
        return actual <= target
    if rel in ("more than", ">"):
        return actual > target
    return actual == target


def _count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:'\w+)?\b", text))


SUPPORTED_IFEVAL_IDS = {
    "punctuation:no_comma",
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "length_constraints:number_paragraphs",
    "length_constraints:nth_paragraph_first_word",
    "keywords:forbidden_words",
    "keywords:existence",
    "keywords:frequency",
    "keywords:letter_frequency",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "detectable_format:number_bullet_lists",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:constrained_response",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "change_case:capital_word_frequency",
    "startend:quotation",
    "startend:end_checker",
    "combination:repeat_prompt",
    "combination:two_responses",
}


def check_ifeval_instruction(iid: str, kw: dict[str, Any], response: str) -> bool:
    text = (response or "").strip()
    if iid == "punctuation:no_comma":
        return "," not in text
    if iid == "length_constraints:number_words":
        return _compare_relation(_count_words(text), int(kw["num_words"]), kw["relation"])
    if iid == "length_constraints:number_sentences":
        return _compare_relation(_count_sentences(text), int(kw["num_sentences"]), kw["relation"])
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", text) if p.strip()]
        if len(paras) == 1:
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        n_para = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        first_w = str(kw["first_word"]).strip().lower()
        if len(paras) != n_para or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(words) and words[0].lower() == first_w
    if iid == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw["forbidden_words"])
    if iid == "keywords:existence":
        low = text.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw["keywords"])
    if iid == "keywords:frequency":
        w = str(kw["keyword"]).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", text.lower()))
        return _compare_relation(cnt, int(kw["frequency"]), kw["relation"])
    if iid == "keywords:letter_frequency":
        letter = str(kw["letter"]).lower()
        cnt = text.lower().count(letter)
        return _compare_relation(cnt, int(kw["let_frequency"]), kw["let_relation"])
    if iid == "detectable_format:number_highlighted_sections":
        # *highlighted* or **highlighted**
        hl = re.findall(r"\*{1,2}[^*\n]+\*{1,2}", text)
        return len(hl) >= int(kw["num_highlights"])
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        return len(bullets) == int(kw["num_bullets"])
    if iid == "detectable_format:json_format":
        cleaned = text
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", cleaned, re.DOTALL | re.IGNORECASE)
        if m:
            cleaned = m.group(1).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if iid == "detectable_format:multiple_sections":
        spl = str(kw["section_spliter"])
        matches = re.findall(rf"\b{re.escape(spl)}\s+\d+", text, re.IGNORECASE)
        return len(matches) >= int(kw["num_sections"])
    if iid == "detectable_format:constrained_response":
        low = text.lower()
        return any(opt in low for opt in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(phs) >= int(kw["num_placeholders"])
    if iid == "detectable_content:postscript":
        marker = str(kw["postscript_marker"])
        return bool(re.search(re.escape(marker), text, re.IGNORECASE))
    if iid == "change_case:english_lowercase":
        return text == text.lower()
    if iid == "change_case:english_capital":
        return text == text.upper()
    if iid == "change_case:capital_word_frequency":
        caps = re.findall(r"\b[A-Z]{2,}\b", text)
        return _compare_relation(len(caps), int(kw["capital_frequency"]), kw["capital_relation"])
    if iid == "startend:quotation":
        return len(text) >= 2 and text.startswith('"') and text.endswith('"')
    if iid == "startend:end_checker":
        ep = str(kw["end_phrase"]).strip().lower()
        return text.rstrip().lower().endswith(ep)
    if iid == "combination:repeat_prompt":
        req = str(kw["prompt_to_repeat"]).strip().lower()
        return text.lower().startswith(req)
    if iid == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    return False


# ---------------------------------------------------------------------------
# Dataset builder (deterministic seed=42)
# ---------------------------------------------------------------------------
def build_tasks(
    n_gsm8k: int = 400,
    n_mmlu: int = 400,
    n_humaneval: int = 164,
    n_ifeval: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    # 1. GSM8K
    if n_gsm8k > 0:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        for i in sorted(idxs[: min(n_gsm8k, len(ds))]):
            row = ds[i]
            tasks.append({
                "id": f"gsm8k_{i}",
                "suite": "gsm8k",
                "category": "math",
                "prompt": (
                    f"{row['question']}\n\n"
                    "Solve this step by step and end your response with `#### <number>`."
                ),
                "gold": row["answer"],
            })

    # 2. MMLU (stratified evenly across 4 macro-categories)
    if n_mmlu > 0:
        ds = load_dataset("cais/mmlu", "all", split="test")
        by_cat: dict[str, list[int]] = defaultdict(list)
        for i, subj in enumerate(ds["subject"]):
            by_cat[_mmlu_category(subj)].append(i)
        per_cat = n_mmlu // 4
        for cat in ("STEM", "Humanities", "Social Sciences", "Other"):
            cat_idxs = list(by_cat[cat])
            rng.shuffle(cat_idxs)
            for i in sorted(cat_idxs[:per_cat]):
                row = ds[i]
                ch = row["choices"]
                opts = "\n".join(f"{LETTERS[j]}. {ch[j]}" for j in range(len(ch)))
                tasks.append({
                    "id": f"mmlu_{i}",
                    "suite": "mmlu",
                    "category": cat,
                    "subject": row["subject"],
                    "prompt": (
                        f"Question ({row['subject'].replace('_', ' ')}):\n"
                        f"{row['question']}\n\n{opts}\n\n"
                        "Choose the single best option and end with `Answer: <A/B/C/D>`."
                    ),
                    "gold": LETTERS[int(row["answer"])],
                })

    # 3. HumanEval (all 164)
    if n_humaneval > 0:
        ds = load_dataset("openai/openai_humaneval", split="test")
        for i in range(min(n_humaneval, len(ds))):
            row = ds[i]
            tasks.append({
                "id": row["task_id"],
                "suite": "humaneval",
                "category": "python_code",
                "prompt": (
                    "Complete the following Python function cleanly inside a single ```python``` code block. "
                    "Do not include example usage or test assertions outside the function.\n\n"
                    f"```python\n{row['prompt']}\n```"
                ),
                "he_prompt": row["prompt"],
                "he_test": row["test"],
                "he_entry": row["entry_point"],
            })

    # 4. IFEval (only prompts where ALL constraints are supported by our faithful checker)
    if n_ifeval > 0:
        ds = load_dataset("google/IFEval", split="train")
        eligible = [
            i for i in range(len(ds))
            if all(iid in SUPPORTED_IFEVAL_IDS for iid in ds[i]["instruction_id_list"])
        ]
        rng.shuffle(eligible)
        for i in sorted(eligible[: min(n_ifeval, len(eligible))]):
            row = ds[i]
            tasks.append({
                "id": f"ifeval_{row['key']}",
                "suite": "ifeval",
                "category": "instruction_following",
                "prompt": row["prompt"],
                "instruction_id_list": list(row["instruction_id_list"]),
                "kwargs": list(row["kwargs"]),
            })

    return tasks


# ---------------------------------------------------------------------------
# Concurrent OpenAI evaluation runner
# ---------------------------------------------------------------------------
def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low, ci.high


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Exact McNemar test: two-sided binomial test on the discordant pairs (b = base only, c = final only)."""
    return binomtest(b, b + c, 0.5).pvalue if b + c else 1.0


def compare_reports(base_path: Path, final_path: Path) -> dict[str, Any]:
    b_rep = json.loads(base_path.read_text(encoding="utf-8"))
    f_rep = json.loads(final_path.read_text(encoding="utf-8"))
    b_by_id = {r["id"]: r for r in b_rep["results"]}
    f_by_id = {r["id"]: r for r in f_rep["results"]}
    common_ids = sorted(set(b_by_id) & set(f_by_id))

    by_suite: dict[str, list[str]] = defaultdict(list)
    by_mmlu_cat: dict[str, list[str]] = defaultdict(list)
    for tid in common_ids:
        s = b_by_id[tid]["suite"]
        by_suite[s].append(tid)
        if s == "mmlu":
            by_mmlu_cat[b_by_id[tid]["category"]].append(tid)

    def _pair_stats(ids: list[str]) -> dict[str, Any]:
        n = len(ids)
        b_pass = sum(1 for tid in ids if b_by_id[tid]["passed"])
        f_pass = sum(1 for tid in ids if f_by_id[tid]["passed"])
        both = sum(1 for tid in ids if b_by_id[tid]["passed"] and f_by_id[tid]["passed"])
        b_only = sum(1 for tid in ids if b_by_id[tid]["passed"] and not f_by_id[tid]["passed"])
        f_only = sum(1 for tid in ids if not b_by_id[tid]["passed"] and f_by_id[tid]["passed"])
        diff = (f_pass - b_pass) / n if n else 0.0
        # Paired Wald SE for difference of proportions
        se = math.sqrt(max(0.0, (b_only + f_only) - ((f_only - b_only) ** 2) / max(1, n))) / max(1, n)
        p_val = _mcnemar_exact_p(b_only, f_only)
        return {
            "n": n,
            "base_acc": round(b_pass / n, 4) if n else 0.0,
            "final_acc": round(f_pass / n, 4) if n else 0.0,
            "delta": round(diff, 4),
            "delta_ci95": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
            "both_pass": both,
            "base_only_pass": b_only,
            "final_only_pass": f_only,
            "mcnemar_p": round(p_val, 4),
        }

    suites = {s: _pair_stats(ids) for s, ids in sorted(by_suite.items())}
    mmlu_cats = {c: _pair_stats(ids) for c, ids in sorted(by_mmlu_cat.items())}
    overall = _pair_stats(common_ids)
    macro_base = round(sum(v["base_acc"] for v in suites.values()) / max(1, len(suites)), 4)
    macro_final = round(sum(v["final_acc"] for v in suites.values()) / max(1, len(suites)), 4)

    out = {
        "base_model": b_rep["model"],
        "final_model": f_rep["model"],
        "n_paired": len(common_ids),
        "macro_4axis_base": macro_base,
        "macro_4axis_final": macro_final,
        "macro_4axis_delta": round(macro_final - macro_base, 4),
        "micro_overall": overall,
        "by_suite": suites,
        "mmlu_by_domain": mmlu_cats,
        "base_tool_leaks": b_rep["summary"]["tool_leaks"],
        "final_tool_leaks": f_rep["summary"]["tool_leaks"],
        "base_truncated_rate": b_rep["summary"]["truncated_rate"],
        "final_truncated_rate": f_rep["summary"]["truncated_rate"],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, type=Path, default=None, help="Compare BASE.json FINAL.json with paired McNemar tests")
    ap.add_argument("--base-url", default=None, help="Default: $OPENAI_BASE_URL")
    ap.add_argument("--model", default=None, help="Served model name (required unless --compare)")
    ap.add_argument("--api-key", default=None, help="Default: $OPENAI_API_KEY")
    ap.add_argument("--concurrency", type=int, default=112)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--chat-template-kwargs", default='{"enable_thinking": true}')
    ap.add_argument("--n-gsm8k", type=int, default=400)
    ap.add_argument("--n-mmlu", type=int, default=400)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--n-ifeval", type=int, default=200)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    if args.compare:
        comp = compare_reports(args.compare[0], args.compare[1])
        print(json.dumps(comp, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(comp, indent=2), encoding="utf-8")
        return

    assert args.output is not None, "--output is required when running evaluation"
    tasks = build_tasks(args.n_gsm8k, args.n_mmlu, args.n_humaneval, args.n_ifeval)
    print(f"Loaded {len(tasks)} tasks: {dict(Counter(t['suite'] for t in tasks))}", flush=True)

    assert args.model, "--model is required when running evaluation"
    chat_tpl = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None

    client = make_client(args.base_url, args.api_key, timeout=180.0)
    t0 = time.monotonic()

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        resp = complete(
            client,
            args.model,
            [{"role": "user", "content": task["prompt"]}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            chat_template_kwargs=chat_tpl or None,
        )
        choice = resp.choices[0].model_dump()
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        # SGLang 0.5.23 K2V3Detector watches for </ifm|think_fast> on effort=medium, while
        # K2-Horizon-3.7B emits </ifm|think>, placing the final answer inside reasoning_content.
        if not content and "</ifm|think" in reasoning:
            parts = re.split(r"</ifm\|think(?:_fast(?:er)?)?>", reasoning, maxsplit=1)
            reasoning = parts[0]
            content = parts[1] if len(parts) > 1 else ""
        finish = choice.get("finish_reason") or ""
        leaks = detect_tool_leak(content + "\n" + reasoning)

        passed = False
        detail: dict[str, Any] = {}
        suite = task["suite"]
        if suite == "gsm8k":
            passed = grade_gsm8k(content, task["gold"])
            detail = {"pred": extract_gsm8k_pred(content), "gold": extract_gsm8k_gold(task["gold"])}
        elif suite == "mmlu":
            pred = extract_mmlu_pred(content)
            passed = pred == task["gold"]
            detail = {"pred": pred, "gold": task["gold"], "subject": task["subject"]}
        elif suite == "humaneval":
            passed, status = grade_humaneval(content, task["he_prompt"], task["he_test"], task["he_entry"])
            detail = {"status": status}
        elif suite == "ifeval":
            inst_results = [
                check_ifeval_instruction(iid, kw, content)
                for iid, kw in zip(task["instruction_id_list"], task["kwargs"])
            ]
            passed = all(inst_results)
            detail = {
                "inst_passed": sum(inst_results),
                "inst_total": len(inst_results),
            }

        return {
            "id": task["id"],
            "suite": suite,
            "category": task["category"],
            "passed": bool(passed),
            "finish_reason": finish,
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "tool_leaks": leaks,
            "detail": detail,
        }

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as tp:
            futs = {tp.submit(_run_one, t): t for t in tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                done += 1
                try:
                    results.append(fut.result())
                except Exception as exc:
                    errors.append(f"{t['id']}: {exc}")
                if done % 100 == 0 or done == len(tasks):
                    dt = max(1e-3, time.monotonic() - t0)
                    acc_now = sum(1 for r in results if r["passed"]) / max(1, len(results))
                    print(f"[{done}/{len(tasks)}] acc={acc_now:.4f} | {done/dt:.1f} q/s | errors={len(errors)}", flush=True)
    finally:
        client.close()

    elapsed = round(time.monotonic() - t0, 2)
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    mmlu_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_suite[r["suite"]].append(r)
        if r["suite"] == "mmlu":
            mmlu_by_cat[r["category"]].append(r)

    suite_summary: dict[str, Any] = {}
    for s, items in sorted(by_suite.items()):
        k = sum(1 for r in items if r["passed"])
        n = len(items)
        lo, hi = _wilson_ci(k, n)
        entry: dict[str, Any] = {
            "passed": k,
            "total": n,
            "acc": round(k / n, 4) if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)],
            "truncated_rate": round(sum(1 for r in items if r["finish_reason"] == "length") / max(1, n), 4),
            "avg_content_chars": round(sum(r["content_chars"] for r in items) / max(1, n), 1),
            "avg_reasoning_chars": round(sum(r["reasoning_chars"] for r in items) / max(1, n), 1),
        }
        if s == "ifeval":
            ip = sum(r["detail"]["inst_passed"] for r in items)
            it = sum(r["detail"]["inst_total"] for r in items)
            entry["inst_level_acc"] = round(ip / max(1, it), 4)
            entry["inst_passed"] = ip
            entry["inst_total"] = it
        suite_summary[s] = entry

    mmlu_summary = {
        cat: {
            "passed": sum(1 for r in items if r["passed"]),
            "total": len(items),
            "acc": round(sum(1 for r in items if r["passed"]) / max(1, len(items)), 4),
        }
        for cat, items in sorted(mmlu_by_cat.items())
    }

    macro_4 = round(sum(v["acc"] for v in suite_summary.values()) / max(1, len(suite_summary)), 4)
    summary = {
        "total_tasks": len(results),
        "errors_count": len(errors),
        "elapsed_seconds": elapsed,
        "macro_4axis_acc": macro_4,
        "micro_acc": round(sum(1 for r in results if r["passed"]) / max(1, len(results)), 4),
        "tool_leaks": sum(1 for r in results if r["tool_leaks"]),
        "truncated_rate": round(sum(1 for r in results if r["finish_reason"] == "length") / max(1, len(results)), 4),
        "by_suite": suite_summary,
        "mmlu_by_domain": mmlu_summary,
    }
    report = {
        "model": args.model,
        "chat_template_kwargs": chat_tpl,
        "max_tokens": args.max_tokens,
        "summary": summary,
        "errors": errors,
        "results": sorted(results, key=lambda r: r["id"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
