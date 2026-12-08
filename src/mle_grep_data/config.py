"""Configuration loading, defaults, and holdout validation."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

from mle_grep_env.utils import repo_slug

logger = logging.getLogger(__name__)
T = TypeVar("T")

DEFAULT_HOLDOUT_REPOS: set[str] = {
    "astropy/astropy",
    "django/django",
    "matplotlib/matplotlib",
    "mwaskom/seaborn",
    "pallets/flask",
    "psf/requests",
    "pydata/xarray",
    "pylint-dev/pylint",
    "pytest-dev/pytest",
    "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx",
    "sympy/sympy",
}


@dataclass(frozen=True)
class RepoConfig:
    name: str
    primary_language: str = "python"
    category: str = "ml"
    extra_extensions: tuple[str, ...] = ()

    @property
    def owner(self) -> str:
        return self.name.split("/", 1)[0]

    @property
    def repo(self) -> str:
        return self.name.split("/", 1)[1]

    @property
    def slug(self) -> str:
        return repo_slug(self.name)


@dataclass
class PathsConfig:
    repos_dir: Path = Path("data/repos")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")


@dataclass
class FetchConfig:
    max_prs_per_repo: int = 500
    page_size: int = 50
    include_unlinked_prs: bool = True
    linked_pr_ratio: float = 0.5
    min_rate_limit_remaining: int = 100


@dataclass
class FilterConfig:
    min_target_files: int = 1
    max_target_files: int = 6
    min_changed_lines: int = 3
    max_changed_lines: int = 250
    max_new_file_line_ratio: float = 0.5
    min_query_chars: int = 60
    max_query_chars: int = 6000
    scrub_path_ratio: float = 0.80
    scrub_seed: int = 42


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    holdout_policy: str = "warn"  # "warn" | "strict"
    eval_holdout_repos: set[str] = field(default_factory=lambda: set(DEFAULT_HOLDOUT_REPOS))
    fetch: FetchConfig = field(default_factory=FetchConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    repos: list[RepoConfig] = field(default_factory=list)
    # Repos whose tasks form the held-out test split; none of their tasks appear in train or validation.
    test_repos: tuple[str, ...] = ()


def _coerce_dataclass(cls: type[T], raw: Mapping[str, Any]) -> T:
    """Instantiate a flat config dataclass using each field's default value type."""
    base = cls()
    updates: dict[str, Any] = {}
    for f in dataclasses.fields(base):  # type: ignore[arg-type]
        if f.name in raw and raw[f.name] is not None:
            default = getattr(base, f.name)
            updates[f.name] = type(default)(raw[f.name])
    return dataclasses.replace(base, **updates)  # type: ignore[arg-type]


def load_config(config_path: Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    # Relative data paths resolve against the repository root (the parent of `configs/`).
    base_dir = next((p.parent for p in config_path.resolve().parents if p.name == "configs"), Path.cwd())

    paths_raw = raw.get("paths") or {}
    paths = PathsConfig(
        repos_dir=base_dir / paths_raw.get("repos_dir", "data/repos"),
        raw_dir=base_dir / paths_raw.get("raw_dir", "data/raw"),
        processed_dir=base_dir / paths_raw.get("processed_dir", "data/processed"),
    )
    fetch = _coerce_dataclass(FetchConfig, raw.get("fetch") or {})
    filters = _coerce_dataclass(FilterConfig, raw.get("filters") or {})

    holdout_raw = raw.get("eval_holdout_repos")
    eval_holdout_repos = {r.lower() for r in (holdout_raw if holdout_raw is not None else DEFAULT_HOLDOUT_REPOS)}
    holdout_policy = str(raw.get("holdout_policy", "warn")).lower()
    if holdout_policy not in {"warn", "strict"}:
        raise ValueError(f"Unsupported holdout_policy: {holdout_policy!r} (expected 'warn' or 'strict')")

    repos = [
        RepoConfig(name=entry)
        if isinstance(entry, str)
        else RepoConfig(
            name=entry["name"],
            primary_language=entry.get("primary_language", "python"),
            category=entry.get("category", "ml"),
            extra_extensions=tuple(
                ext.lower() if ext.startswith(".") else f".{ext.lower()}"
                for ext in (entry.get("extra_extensions") or [])
            ),
        )
        for entry in raw.get("repos", [])
    ]
    return PipelineConfig(
        paths=paths,
        holdout_policy=holdout_policy,
        eval_holdout_repos=eval_holdout_repos,
        fetch=fetch,
        filters=filters,
        repos=repos,
        test_repos=tuple(raw.get("test_repos") or ()),
    )


def select_repos(
    cfg: PipelineConfig,
    requested: Sequence[str] | None = None,
    strict_holdout: bool = False,
) -> list[RepoConfig]:
    """Select repositories by full name or short repo name, applying holdout checks."""
    policy = "strict" if strict_holdout else cfg.holdout_policy
    if not requested:
        return validate_holdouts(list(cfg.repos), cfg.eval_holdout_repos, policy)

    by_full = {r.name.lower(): r for r in cfg.repos}
    by_short = {r.repo.lower(): r for r in cfg.repos}
    selected: list[RepoConfig] = []
    seen: set[str] = set()
    for item in requested:
        key = item.strip().lower()
        if not key:
            continue
        if key in by_full:
            rc = by_full[key]
        elif key in by_short:
            rc = by_short[key]
        elif "/" in item:
            rc = RepoConfig(name=item.strip())
        else:
            raise ValueError(
                f"Unknown repository shorthand {item!r}. Pass 'owner/repo' or a name configured in repos.yaml."
            )
        if rc.name.lower() not in seen:
            seen.add(rc.name.lower())
            selected.append(rc)
    return validate_holdouts(selected, cfg.eval_holdout_repos, policy)


def validate_holdouts(
    repos: Iterable[RepoConfig],
    eval_holdout_repos: set[str],
    policy: str = "warn",
) -> list[RepoConfig]:
    """Check selected repositories against eval holdout list."""
    holdouts_lower = {r.lower() for r in eval_holdout_repos}
    result: list[RepoConfig] = []
    for rc in repos:
        if rc.name.lower() in holdouts_lower:
            if policy == "strict":
                raise ValueError(
                    f"Repository {rc.name!r} is in eval_holdout_repos (SWE-bench Verified / Loc-Bench) "
                    "and cannot be included when holdout_policy='strict'."
                )
            logger.warning(
                "Repository %s is in eval_holdout_repos (SWE-bench Verified / Loc-Bench). "
                "Proceeding because holdout_policy='warn'; rows will be flagged in audit metadata.",
                rc.name,
            )
        result.append(rc)
    return result
