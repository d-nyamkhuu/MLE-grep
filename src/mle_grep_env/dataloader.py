"""RL DataLoader for MLE-grep with Easy DataLoader Trick, harness randomization, and batch grouping."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq

from mle_grep_env.tool_schemas import NUM_SYSTEM_PROMPT_VARIANTS, PROFILES
from mle_grep_env.utils import PARAPHRASE_STYLE_COLUMNS, load_jsonl

NUM_USER_WRAPPER_VARIANTS = 6


@dataclass
class DataLoaderConfig:
    seed: int = 42
    raw_traceback_ratio: float = 0.12
    dir_hint_ratio: float = 0.10
    neutral_anchor_ratio: float = 0.10
    profiles: tuple[str, ...] = tuple(PROFILES.keys())
    vary_budgets: bool = True
    randomize_prompt_templates: bool = False
    max_turns_choices: tuple[int, ...] = (4, 6, 8, 10, 12, 15)
    max_parallel_calls_choices: tuple[int, ...] = (2, 4, 6, 8, 12)
    max_total_calls_choices: tuple[int | None, ...] = (None, 12, 20, 32, 48)
    min_changed_lines: int | None = None
    max_changed_lines: int | None = None
    exclude_swebench_verified: bool = False
    languages: tuple[str, ...] | None = None
    repos: tuple[str, ...] | None = None


@dataclass
class TrainingSample:
    """Single instantiated RL episode prompt + ground truth + chosen harness profile & budgets."""

    task_id: str
    repo: str
    base_commit: str
    language: str
    query_type: str
    changed_lines: int
    prompt: str
    query_source_col: str
    hint_type: str  # "none" | "dir_hint" | "neutral_anchor"
    harness_profile: str
    gt_files: list[str]
    gt_spans: list[dict[str, Any]]
    neutral_files: list[str]
    max_turns: int | None = None
    max_parallel_calls: int | None = None
    max_total_calls: int | None = None
    system_prompt_variant: int = 0
    user_wrapper_variant: int = 0

    @classmethod
    def from_verl_row(
        cls,
        row: Mapping[str, Any],
        *,
        default_max_turns: int = 15,
        default_max_parallel_calls: int = 8,
        override_max_turns: int | None = None,
        strip_repo_prefix: bool = False,
    ) -> TrainingSample:
        """Build a `TrainingSample` from a veRL Parquet row or AgentLoop kwargs dict."""
        extra = row.get("extra_info") or {}
        reward_model = row.get("reward_model") or {}
        gt_raw = reward_model.get("ground_truth")
        gt = json.loads(gt_raw) if isinstance(gt_raw, str) else dict(gt_raw or {})

        repo = str(extra.get("repo") or gt.get("repo") or "")
        messages = row.get("raw_prompt") if row.get("raw_prompt") is not None else (row.get("prompt") or [])
        user_msg = ""
        for m in list(messages):
            if m.get("role") == "user":
                user_msg = str(m.get("content") or "")
        if strip_repo_prefix:
            user_msg = user_msg.removeprefix(f"Repository: {repo}\n\n")

        max_turns = (
            override_max_turns
            if override_max_turns is not None
            else (extra.get("max_turns") or gt.get("max_turns") or default_max_turns)
        )
        max_par = extra.get("max_parallel_calls") or gt.get("max_parallel_calls") or default_max_parallel_calls
        max_tot = extra.get("max_total_calls")
        if max_tot is None:
            max_tot = gt.get("max_total_calls")
        if max_tot is not None:
            max_tot_int = int(max_tot)
            max_tot = None if max_tot_int <= 0 else max_tot_int

        prompt_var = extra.get("system_prompt_variant")
        if prompt_var is None:
            prompt_var = gt.get("system_prompt_variant", 0)

        return cls(
            task_id=str(extra.get("task_id") or gt.get("task_id") or "unknown"),
            repo=repo,
            base_commit=str(extra.get("base_commit") or gt.get("base_commit") or ""),
            language=str(extra.get("language") or "python"),
            query_type=str(extra.get("query_type") or "real_pr"),
            changed_lines=0,
            prompt=user_msg,
            query_source_col=str(extra.get("query_source_col") or "query"),
            hint_type=str(extra.get("hint_type") or "none"),
            harness_profile=str(extra.get("harness_profile") or gt.get("harness_profile") or "pi"),
            system_prompt_variant=int(prompt_var or 0),
            gt_files=list(gt.get("gt_files") or []),
            gt_spans=list(gt.get("gt_spans") or []),
            neutral_files=list(gt.get("neutral_files") or []),
            max_turns=int(max_turns),
            max_parallel_calls=int(max_par),
            max_total_calls=max_tot,
        )


def _rng_for(seed: int, epoch: int, task_id: str, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{epoch}:{salt}:{task_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _compute_dir_hint(gt_files: Sequence[str], rng: random.Random | None = None) -> str | None:
    dirs: list[str] = []
    seen: set[str] = set()
    for f in gt_files:
        parts = PurePosixPath(f).parts[:-1]
        if not parts:
            continue
        hint_dir = "/".join(parts[: min(len(parts), 3)]) + "/"
        if hint_dir not in seen:
            seen.add(hint_dir)
            dirs.append(hint_dir)
        if len(dirs) >= 2:
            break
    if not dirs:
        return None
    if len(dirs) == 1:
        templates = (
            f"Hint: focus your search under `{dirs[0]}`.",
            f"Likely lives somewhere under `{dirs[0]}`.",
            f"Check under `{dirs[0]}` first.",
            f"Relevant area: `{dirs[0]}`.",
            f"Start looking in `{dirs[0]}`.",
            f"Module scope: `{dirs[0]}`.",
        )
    else:
        templates = (
            f"Hint: focus your search under `{dirs[0]}` and `{dirs[1]}`.",
            f"Likely spans `{dirs[0]}` and `{dirs[1]}`.",
            f"Check under `{dirs[0]}` and `{dirs[1]}` first.",
            f"Relevant areas: `{dirs[0]}`, `{dirs[1]}`.",
            f"Start looking in `{dirs[0]}` and `{dirs[1]}`.",
            f"Module scopes: `{dirs[0]}` / `{dirs[1]}`.",
        )
    return templates[0] if rng is None else rng.choice(templates)


def _compute_neutral_anchor(gt_files: Sequence[str], neutral_files: Sequence[str], rng: random.Random) -> str | None:
    if len(gt_files) < 2 or not neutral_files:
        return None
    anchor = rng.choice(list(neutral_files))
    return rng.choice(
        (
            f"Starting context: this area interacts with `{anchor}`.",
            f"Related file for reference: `{anchor}`.",
            f"I was looking at `{anchor}` when I noticed this.",
            f"Touches code connected to `{anchor}`.",
            f"Neighbor/caller context: `{anchor}`.",
        )
    )


class MLEgrepDataset:
    """Loads MLE-grep Parquet or JSONL splits and instantiates epoch-augmented TrainingSamples."""

    def __init__(self, path: Path, cfg: DataLoaderConfig = DataLoaderConfig()) -> None:
        self.path = Path(path)
        self.cfg = cfg
        self.rows: list[dict[str, Any]] = self._load_and_filter(self.path, cfg)

    @staticmethod
    def _load_and_filter(path: Path, cfg: DataLoaderConfig) -> list[dict[str, Any]]:
        raw_rows = pq.read_table(path).to_pylist() if path.suffix.lower() == ".parquet" else load_jsonl(path)
        lang_set = {lang.lower() for lang in cfg.languages} if cfg.languages else None
        repo_set = {r.lower() for r in cfg.repos} if cfg.repos else None

        filtered: list[dict[str, Any]] = []
        for r in raw_rows:
            if cfg.exclude_swebench_verified and bool(r.get("in_swebench_verified", False)):
                continue
            if (cl := r.get("changed_lines")) is not None:
                if cfg.min_changed_lines is not None and int(cl) < cfg.min_changed_lines:
                    continue
                if cfg.max_changed_lines is not None and int(cl) > cfg.max_changed_lines:
                    continue
            if lang_set and str(r.get("language", "")).lower() not in lang_set:
                continue
            if repo_set and str(r.get("repo", "")).lower() not in repo_set:
                continue
            filtered.append(r)
        return filtered

    def __len__(self) -> int:
        return len(self.rows)

    def get_sample(
        self,
        index: int,
        epoch: int = 0,
        profile_override: str | None = None,
        style_override: str | None = None,
        max_turns_override: int | None = None,
        max_parallel_calls_override: int | None = None,
        max_total_calls_override: int | None = None,
    ) -> TrainingSample:
        """Build a concrete RL episode sample with epoch-rotated style, hints, harness, and budgets."""
        row = self.rows[index]
        tid = row["task_id"]
        rng = _rng_for(self.cfg.seed, epoch, tid, "sample")

        avail_styles = [c for c in PARAPHRASE_STYLE_COLUMNS if isinstance(row.get(c), str) and row[c].strip()]
        use_raw_traceback = (
            style_override is None
            and not bool(row.get("paths_scrubbed", True))
            and rng.random() < self.cfg.raw_traceback_ratio
        )

        if style_override is not None:
            col = style_override
            base_query = str(row.get(col) or row["query"])
        elif use_raw_traceback or not avail_styles:
            col = "query"
            base_query = str(row["query"])
        else:
            start_offset = int.from_bytes(hashlib.sha256(f"{self.cfg.seed}:{tid}".encode()).digest()[:4], "big")
            col = avail_styles[(start_offset + epoch) % len(avail_styles)]
            base_query = str(row[col])

        hint_type = "none"
        prompt = base_query
        if col != "query":
            roll = rng.random()
            hint_text: str | None = None
            if roll < self.cfg.dir_hint_ratio:
                hint_text = _compute_dir_hint(row["gt_files"], rng=rng if self.cfg.randomize_prompt_templates else None)
                if hint_text:
                    hint_type = "dir_hint"
            elif roll < self.cfg.dir_hint_ratio + self.cfg.neutral_anchor_ratio:
                hint_text = _compute_neutral_anchor(row["gt_files"], row.get("neutral_files") or [], rng)
                if hint_text:
                    hint_type = "neutral_anchor"
            if hint_text:
                if self.cfg.randomize_prompt_templates and rng.random() < 0.5:
                    prompt = f"{base_query}\n\n{hint_text}"
                else:
                    prompt = f"{hint_text}\n\n{base_query}"

        profiles = self.cfg.profiles or tuple(PROFILES.keys())
        profile_name = profile_override if profile_override is not None else profiles[rng.randrange(len(profiles))]

        if max_turns_override is not None:
            max_turns: int | None = max_turns_override
        elif self.cfg.vary_budgets and self.cfg.max_turns_choices:
            max_turns = self.cfg.max_turns_choices[rng.randrange(len(self.cfg.max_turns_choices))]
        else:
            max_turns = None

        if max_parallel_calls_override is not None:
            max_parallel: int | None = max_parallel_calls_override
        elif self.cfg.vary_budgets and self.cfg.max_parallel_calls_choices:
            max_parallel = self.cfg.max_parallel_calls_choices[rng.randrange(len(self.cfg.max_parallel_calls_choices))]
        else:
            max_parallel = None

        if max_total_calls_override is not None:
            max_total: int | None = max_total_calls_override
        elif self.cfg.vary_budgets and self.cfg.max_total_calls_choices:
            picked = self.cfg.max_total_calls_choices[rng.randrange(len(self.cfg.max_total_calls_choices))]
            if picked is not None and max_turns is not None:
                picked = max(picked, max_turns + 1)
                if max_parallel is not None and max_turns * max_parallel <= picked:
                    picked = None
                elif max_parallel is not None and max_parallel >= picked:
                    max_parallel = max(2, picked - 1)
            max_total = picked
        else:
            max_total = None

        sys_variant = rng.randrange(NUM_SYSTEM_PROMPT_VARIANTS) if self.cfg.randomize_prompt_templates else 0
        usr_variant = rng.randrange(NUM_USER_WRAPPER_VARIANTS) if self.cfg.randomize_prompt_templates else 0

        return TrainingSample(
            task_id=tid,
            repo=row["repo"],
            base_commit=row["base_commit"],
            language=row["language"],
            query_type=row["query_type"],
            changed_lines=int(row.get("changed_lines") or 0),
            prompt=prompt,
            query_source_col=col,
            hint_type=hint_type,
            harness_profile=profile_name,
            gt_files=list(row["gt_files"]),
            gt_spans=list(row["gt_spans"]),
            neutral_files=list(row.get("neutral_files") or []),
            max_turns=max_turns,
            max_parallel_calls=max_parallel,
            max_total_calls=max_total,
            system_prompt_variant=sys_variant,
            user_wrapper_variant=usr_variant,
        )


class GroupedBatchSampler:
    """Groups batches by `(repo, base_commit)` for maximum `/dev/shm` LRU pool hit rate."""

    def __init__(self, dataset: MLEgrepDataset, batch_size: int = 8, seed: int = 42, drop_last: bool = False) -> None:
        self.dataset = dataset
        self.batch_size = max(1, batch_size)
        self.seed = seed
        self.drop_last = drop_last

    def iter_batches(self, epoch: int = 0) -> Iterator[list[TrainingSample]]:
        rng = random.Random(self.seed + epoch * 9973)

        by_repo: dict[str, list[int]] = {}
        for idx, row in enumerate(self.dataset.rows):
            by_repo.setdefault(row["repo"], []).append(idx)

        repo_names = list(by_repo)
        rng.shuffle(repo_names)

        ordered_indices: list[int] = []
        for repo in repo_names:
            by_commit: dict[str, list[int]] = {}
            for idx in by_repo[repo]:
                by_commit.setdefault(self.dataset.rows[idx]["base_commit"], []).append(idx)
            commits = list(by_commit)
            rng.shuffle(commits)
            for c in commits:
                c_idxs = by_commit[c]
                rng.shuffle(c_idxs)
                ordered_indices.extend(c_idxs)

        batches = [
            chunk
            for i in range(0, len(ordered_indices), self.batch_size)
            if len(chunk := ordered_indices[i : i + self.batch_size]) == self.batch_size or not self.drop_last
        ]
        rng.shuffle(batches)
        for batch_idxs in batches:
            yield [self.dataset.get_sample(idx, epoch=epoch) for idx in batch_idxs]
