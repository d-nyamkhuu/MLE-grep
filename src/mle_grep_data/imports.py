"""1-hop intra-repo import resolution for `neutral_files`."""

from __future__ import annotations

import ast
import posixpath
import re
import warnings
from collections.abc import Iterable
from pathlib import PurePosixPath

from mle_grep_data.diff_parser import is_non_target_file

CPP_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+crate::([A-Za-z0-9_:]+)", re.MULTILINE)
RUST_MOD_RE = re.compile(r"^\s*(?:pub\s+)?mod\s+([A-Za-z0-9_]+)\s*;", re.MULTILINE)
GO_IMPORT_SINGLE_RE = re.compile(r'^\s*import\s+(?:[A-Za-z0-9_.]+\s+)?"([^"]+)"', re.MULTILINE)
GO_IMPORT_BLOCK_RE = re.compile(r"import\s*\((.*?)\)", re.DOTALL)
GO_IMPORT_STR_RE = re.compile(r'"([^"]+)"')
JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from\s+|export\s+.*?\s+from\s+|require\s*\(\s*)['"]([^'"]+)['"]"""
)

COMMON_SOURCE_PREFIXES = ("", "src/", "python/", "lib/")


def _norm_posix(path: PurePosixPath) -> str:
    """Resolve `.` and `..` clamped at repository root via stdlib `posixpath.normpath`."""
    return posixpath.normpath("/" + str(path)).lstrip("/")


def resolve_neutral_files(
    gt_files: Iterable[str],
    sources_by_file: dict[str, tuple[bytes, str]],
    repo_files: frozenset[str],
    max_neutral_files: int = 20,
) -> list[str]:
    """Resolve 1-hop intra-repo imported files for all `gt_files` at `base_commit`."""
    gt_set = set(gt_files)
    candidates: set[str] = set()
    go_by_dir: dict[str, list[str]] | None = None

    for fpath in gt_set:
        if (entry := sources_by_file.get(fpath)) is None:
            continue
        source_bytes, lang = entry
        if lang == "python":
            candidates.update(_resolve_python_imports(fpath, source_bytes, repo_files))
        elif lang in {"c", "cpp"}:
            candidates.update(_resolve_cpp_includes(fpath, source_bytes, repo_files))
        elif lang == "rust":
            candidates.update(_resolve_rust_imports(fpath, source_bytes, repo_files))
        elif lang == "go":
            if go_by_dir is None:
                go_by_dir = {}
                for rf in repo_files:
                    if rf.endswith(".go") and not is_non_target_file(rf):
                        go_by_dir.setdefault(str(PurePosixPath(rf).parent), []).append(rf)
            candidates.update(_resolve_go_imports(source_bytes, go_by_dir))
        elif lang in {"typescript", "tsx", "javascript"}:
            candidates.update(_resolve_js_imports(fpath, source_bytes, repo_files))

    return sorted(f for f in candidates if f not in gt_set and not is_non_target_file(f))[:max_neutral_files]


def _resolve_python_imports(file_path: str, source_bytes: bytes, repo_files: frozenset[str]) -> set[str]:
    resolved: set[str] = set()
    parent_parts = list(PurePosixPath(file_path).parts[:-1])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source_bytes.decode("utf-8", errors="replace"))
    except SyntaxError:
        return resolved

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _match_python_module(alias.name.split("."), repo_files, resolved)
        elif isinstance(node, ast.ImportFrom):
            mod_parts = node.module.split(".") if node.module else []
            if node.level > 0:
                up = node.level - 1
                if up > len(parent_parts):
                    continue
                base_parts = parent_parts[: len(parent_parts) - up] if up > 0 else list(parent_parts)
                full_parts = base_parts + mod_parts
            elif mod_parts:
                full_parts = mod_parts
            else:
                continue
            _match_python_module(full_parts, repo_files, resolved)
            for alias in node.names:
                if alias.name != "*":
                    _match_python_module(full_parts + [alias.name], repo_files, resolved)
    return resolved


def _match_python_module(parts: list[str], repo_files: frozenset[str], out: set[str]) -> None:
    if not parts:
        return
    rel = "/".join(parts)
    for prefix in COMMON_SOURCE_PREFIXES:
        for cand in (f"{prefix}{rel}.py", f"{prefix}{rel}/__init__.py"):
            if cand in repo_files:
                out.add(cand)
                return


def _resolve_cpp_includes(file_path: str, source_bytes: bytes, repo_files: frozenset[str]) -> set[str]:
    text = source_bytes.decode("utf-8", errors="replace")
    parent_dir = PurePosixPath(file_path).parent
    resolved: set[str] = set()
    for match in CPP_INCLUDE_RE.finditer(text):
        if inc := match.group(1).strip():
            for cand in (_norm_posix(parent_dir / inc), inc, f"include/{inc}", f"csrc/{inc}", f"src/{inc}"):
                if cand in repo_files:
                    resolved.add(cand)
                    break
    return resolved


def _resolve_rust_imports(file_path: str, source_bytes: bytes, repo_files: frozenset[str]) -> set[str]:
    text = source_bytes.decode("utf-8", errors="replace")
    parent_dir = PurePosixPath(file_path).parent
    parts = PurePosixPath(file_path).parts
    crate_root = "/".join(parts[: parts.index("src") + 1]) + "/" if "src" in parts else ""
    resolved: set[str] = set()

    for match in RUST_MOD_RE.finditer(text):
        mod_name = match.group(1)
        for cand in (_norm_posix(parent_dir / f"{mod_name}.rs"), _norm_posix(parent_dir / mod_name / "mod.rs")):
            if cand in repo_files:
                resolved.add(cand)
                break

    for match in RUST_USE_RE.finditer(text):
        segs = match.group(1).split("::")
        for end in range(len(segs), 0, -1):
            sub = "/".join(segs[:end])
            if match_cand := next((c for c in (f"{crate_root}{sub}.rs", f"{crate_root}{sub}/mod.rs") if c in repo_files), None):
                resolved.add(match_cand)
                break
    return resolved


def _resolve_go_imports(source_bytes: bytes, go_by_dir: dict[str, list[str]]) -> set[str]:
    text = source_bytes.decode("utf-8", errors="replace")
    import_paths = {m.group(1) for m in GO_IMPORT_SINGLE_RE.finditer(text)}
    for block in GO_IMPORT_BLOCK_RE.finditer(text):
        import_paths.update(m.group(1) for m in GO_IMPORT_STR_RE.finditer(block.group(1)))

    resolved: set[str] = set()
    for imp in import_paths:
        parts = imp.split("/")
        for i in range(len(parts)):
            if matches := go_by_dir.get("/".join(parts[i:])):
                resolved.update(sorted(matches)[:3])
                break
    return resolved


def _resolve_js_imports(file_path: str, source_bytes: bytes, repo_files: frozenset[str]) -> set[str]:
    text = source_bytes.decode("utf-8", errors="replace")
    parent_dir = PurePosixPath(file_path).parent
    resolved: set[str] = set()
    suffixes = ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.tsx", "/index.js")
    for match in JS_IMPORT_RE.finditer(text):
        spec = match.group(1).strip()
        if spec.startswith("."):
            base = _norm_posix(parent_dir / spec)
            for sfx in suffixes:
                if (cand := f"{base}{sfx}") in repo_files:
                    resolved.add(cand)
                    break
    return resolved
