"""Fast, path-jailed read-only tool executor (grep, glob, list_dir, read_file)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from mle_grep_env.tool_schemas import CanonicalCall
from mle_grep_env.utils import env_int, normalize_rel_path

DOC_EXTENSIONS = frozenset({".md", ".rst", ".txt", ".adoc", ".ipynb"})
LOW_PRIORITY_DIRS = frozenset(
    {
        "test",
        "tests",
        "testing",
        "benchmark",
        "benchmarks",
        "bench",
        "example",
        "examples",
        "doc",
        "docs",
        "script",
        "scripts",
        "notebook",
        "notebooks",
        "ci",
        "third_party",
        "3rdparty",
        "vendor",
        "extern",
    }
)


def _is_low_priority_path(rel_path: str) -> bool:
    """Return True if path looks like a test, benchmark, example, or doc file."""
    clean = normalize_rel_path(rel_path)
    if not clean:
        return False
    parts = clean.split("/")
    if any(seg.lower() in LOW_PRIORITY_DIRS for seg in parts[:-1]):
        return True
    fname = parts[-1].lower()
    if fname.startswith("test_") or "_test." in fname or ".test." in fname or ".spec." in fname:
        return True
    return PurePosixPath(fname).suffix in DOC_EXTENSIONS


def _prioritize_source_lines(lines: list[str], *, is_grep_line: bool, target_is_low_priority: bool) -> list[str]:
    """When output will be truncated, stably rank production source code ahead of tests/benchmarks/docs."""
    if target_is_low_priority:
        return lines
    prod: list[str] = []
    other: list[str] = []
    for ln in lines:
        path_part = ln.split(":", 1)[0] if is_grep_line else ln
        (other if _is_low_priority_path(path_part) else prod).append(ln)
    return prod + other


@lru_cache(maxsize=1)
def _rg_binary() -> str:
    """ripgrep backs the grep and glob tools; there is no pure-Python fallback, so results never depend on it."""
    if found := shutil.which("rg"):
        return found
    raise RuntimeError("ripgrep (`rg`) is required on PATH for the MLE-grep tools; install it, e.g. `apt install ripgrep`.")


@dataclass(frozen=True)
class ReadSpan:
    file: str
    start: int  # 1-indexed inclusive
    end: int  # 1-indexed inclusive


@dataclass
class ToolExecResult:
    output: str
    is_error: bool = False
    read_span: ReadSpan | None = None


class ReadOnlyToolExecutor:
    """Executes canonical read-only code search ops jailed to a checkout directory."""

    def __init__(
        self,
        repo_root: Path,
        max_output_lines: int = 25,
        max_output_chars: int = 1_800,
        max_read_lines: int = 65,
        max_read_chars: int = 2_800,
        max_grep_line_chars: int = 160,
        grep_timeout_s: float = 5.0,
        rg_threads: int | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self._repo_root_str = str(self.repo_root)
        self.max_output_lines = max_output_lines
        self.max_output_chars = max_output_chars
        self.max_read_lines = max_read_lines
        self.max_read_chars = max_read_chars
        self.max_grep_line_chars = max_grep_line_chars
        self.grep_timeout_s = grep_timeout_s
        self.rg_threads = max(1, env_int("MLE_GREP_RG_THREADS", 2) if rg_threads is None else rg_threads)

    def execute(self, call: CanonicalCall) -> ToolExecResult:
        if call.op == "submit":
            return ToolExecResult(output=f"Submitted {len(call.args.get('spans', []))} span(s).")
        handlers = {
            "grep": self._exec_grep,
            "glob": self._exec_glob,
            "list_dir": self._exec_list_dir,
            "read_file": self._exec_read_file,
        }
        handler = handlers.get(call.op)
        return handler(call.args) if handler else ToolExecResult(output=f"Unsupported operation: {call.op}", is_error=True)

    def _resolve_jailed(self, rel_path: str) -> tuple[Path | None, str | None]:
        if "\x00" in (rel_path or ""):
            return None, f"Invalid path (contains null byte): {rel_path!r}"
        cleaned = (rel_path or ".").strip().replace("\\", "/")
        if cleaned.startswith("/"):
            cleaned = cleaned.lstrip("/") or "."
        try:
            candidate = (self.repo_root / cleaned).resolve()
            candidate.relative_to(self.repo_root)
        except (ValueError, OSError):
            return None, f"Path escapes repository root or is invalid: {rel_path!r}"
        return candidate, None

    def _rel_posix(self, path: Path) -> str:
        return os.path.relpath(str(path), self._repo_root_str).replace(os.sep, "/")

    def _truncate(self, lines: list[str], limit_override: int | None = None, extra_hint: str | None = None) -> str:
        cap = min(limit_override, self.max_output_lines) if limit_override else self.max_output_lines
        kept = lines[:cap]
        out = "\n".join(kept)
        truncated_chars = len(out) > self.max_output_chars
        if truncated_chars:
            out = out[: self.max_output_chars]
        if len(lines) > cap or truncated_chars:
            suffix = f" ({extra_hint})" if extra_hint else ""
            out += f"\n... [truncated: showing {len(kept)}/{len(lines)} lines{suffix}]"
        return out

    def _exec_grep(self, args: dict[str, Any]) -> ToolExecResult:
        target, err = self._resolve_jailed(args["path"])
        if err or target is None:
            return ToolExecResult(output=err or "Invalid path", is_error=True)
        if not target.exists():
            return ToolExecResult(output=f"Path not found: {args['path']}", is_error=True)

        params = (
            target,
            args["pattern"],
            args.get("glob"),
            args.get("output_mode", "content"),
            bool(args.get("case_insensitive", False)),
            bool(args.get("literal", False)),
            args.get("head_limit"),
        )
        return self._grep_with_rg(_rg_binary(), *params)

    def _grep_with_rg(
        self,
        rg_bin: str,
        target: Path,
        pattern: str,
        glob_filter: str | None,
        output_mode: str,
        case_insensitive: bool,
        literal: bool,
        head_limit: int | None,
    ) -> ToolExecResult:
        cmd = [rg_bin, "--no-heading", "--color=never", "--max-filesize", "2M", "-j", str(self.rg_threads)]
        if output_mode == "files_with_matches":
            cmd.append("--files-with-matches")
        elif output_mode == "count":
            cmd.append("--count")
        else:
            cmd.extend(["--line-number", "--with-filename"])
            if target.is_dir():
                cmd.extend(["-m", "5"])

        if case_insensitive:
            cmd.append("-i")
        if literal:
            cmd.append("--fixed-strings")
        if glob_filter:
            cmd.extend(["--glob", glob_filter])
        elif target == self.repo_root:
            cmd.extend(["--glob", "!*.md", "--glob", "!*.rst", "--glob", "!*.txt", "--glob", "!*.ipynb"])

        if target == self.repo_root:
            cmd.extend(["-e", pattern])
            target_is_low_priority = False
        else:
            rel_target = self._rel_posix(target)
            cmd.extend(["-e", pattern, rel_target])
            target_is_low_priority = _is_low_priority_path(rel_target)

        try:
            proc = subprocess.run(
                cmd,
                cwd=self._repo_root_str,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.grep_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return ToolExecResult(output="grep timed out; narrow your pattern or path.", is_error=True)

        if proc.returncode == 1:
            return ToolExecResult(output="No matches found.")
        if proc.returncode != 0:
            stderr_msg = proc.stderr.strip()
            if "No files were searched" in stderr_msg:
                return ToolExecResult(output="No matches found.")
            return ToolExecResult(output=f"grep error: {stderr_msg}", is_error=True)

        lines = [ln.removeprefix("./") for ln in proc.stdout.splitlines() if ln]
        if not lines:
            return ToolExecResult(output="No matches found.")

        is_grep_line = output_mode != "files_with_matches"
        if is_grep_line and self.max_grep_line_chars > 0:
            lim = self.max_grep_line_chars
            lines = [ln if len(ln) <= lim else (ln[:lim] + "...") for ln in lines]

        lines = _prioritize_source_lines(lines, is_grep_line=is_grep_line, target_is_low_priority=target_is_low_priority)
        cap = min(head_limit, self.max_output_lines) if head_limit else self.max_output_lines
        extra_hint: str | None = None
        if len(lines) > cap:
            if is_grep_line:
                unique_files = len({ln.split(":", 1)[0] for ln in lines})
                extra_hint = f"across {unique_files} files — narrow pattern, path, or glob"
            else:
                extra_hint = "narrow pattern, path, or glob"
        return ToolExecResult(output=self._truncate(lines, limit_override=head_limit, extra_hint=extra_hint))

    def _exec_glob(self, args: dict[str, Any]) -> ToolExecResult:
        base, err = self._resolve_jailed(args["path"])
        if err or base is None:
            return ToolExecResult(output=err or "Invalid path", is_error=True)
        if not base.exists() or not base.is_dir():
            return ToolExecResult(output=f"Directory not found: {args['path']}", is_error=True)

        pat = args["pattern"]
        include_hidden = normalize_rel_path(args["path"]).startswith(".") or pat.startswith(".")
        limit = args.get("limit")
        cmd = [_rg_binary(), "--files", "--color=never", "-j", str(self.rg_threads), "--glob", pat]
        if include_hidden:
            cmd.append("--hidden")
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(base),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.grep_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return ToolExecResult(output="glob timed out; narrow your pattern or path.", is_error=True)
        if proc.returncode not in (0, 1):
            return ToolExecResult(output=f"Invalid glob pattern: {proc.stderr.strip()[:200]}", is_error=True)
        matches: list[str] = []
        rel_base = "" if base == self.repo_root else self._rel_posix(base)
        for raw_ln in proc.stdout.splitlines():
            if ln := raw_ln.removeprefix("./"):
                matches.append(f"{rel_base}/{ln}" if rel_base else ln)
        matches.sort()

        if not matches:
            return ToolExecResult(output=f"No files matched pattern: {pat}")

        cap = min(limit, self.max_output_lines) if limit else self.max_output_lines
        if len(matches) > cap:
            target_is_low_priority = base != self.repo_root and _is_low_priority_path(self._rel_posix(base))
            matches = _prioritize_source_lines(matches, is_grep_line=False, target_is_low_priority=target_is_low_priority)
        return ToolExecResult(output=self._truncate(matches, limit_override=limit))

    def _exec_list_dir(self, args: dict[str, Any]) -> ToolExecResult:
        base, err = self._resolve_jailed(args["path"])
        if err or base is None:
            return ToolExecResult(output=err or "Invalid path", is_error=True)
        if not base.exists() or not base.is_dir():
            return ToolExecResult(output=f"Directory not found: {args['path']}", is_error=True)

        max_depth = int(args.get("max_depth", 1))
        include_hidden = normalize_rel_path(args["path"]).startswith(".")
        entries: list[str] = []

        def _walk(cur: Path, depth: int) -> None:
            try:
                children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name))
            except OSError:
                return
            for child in children:
                if not include_hidden and child.name.startswith("."):
                    continue
                rel = self._rel_posix(child)
                if child.is_dir():
                    entries.append(f"{rel}/")
                    if depth < max_depth and len(entries) <= self.max_output_lines + 10:
                        _walk(child, depth + 1)
                else:
                    entries.append(rel)
                if len(entries) > self.max_output_lines + 10:
                    return

        _walk(base, 1)
        if not entries:
            return ToolExecResult(output="(empty directory)")
        return ToolExecResult(output=self._truncate(entries, limit_override=args.get("limit")))

    def _exec_read_file(self, args: dict[str, Any]) -> ToolExecResult:
        fpath, err = self._resolve_jailed(args["path"])
        if err or fpath is None:
            return ToolExecResult(output=err or "Invalid path", is_error=True)
        if not fpath.exists() or not fpath.is_file():
            return ToolExecResult(output=f"File not found: {args['path']}", is_error=True)

        try:
            raw = fpath.read_bytes()
        except OSError as exc:
            return ToolExecResult(output=f"Cannot read {args['path']}: {exc}", is_error=True)

        if b"\x00" in raw[:4096]:
            return ToolExecResult(output=f"Binary file cannot be read as text: {args['path']}", is_error=True)

        all_lines = raw.decode("utf-8", errors="replace").splitlines()
        total = len(all_lines)
        rel = self._rel_posix(fpath)
        if total == 0:
            return ToolExecResult(output=f"{rel} (empty file)")

        start = max(1, min(int(args["start_line"]), total))
        limit = max(1, min(int(args["limit"]), self.max_read_lines))
        requested_end = min(total, start + limit - 1)

        body_lines: list[str] = []
        actual_end = start
        char_budget = max(512, self.max_read_chars - 160)
        used_chars = 0
        char_truncated = False

        for idx in range(start, requested_end + 1):
            line_str = f"{idx:5d} | {all_lines[idx - 1]}"
            if body_lines and used_chars + len(line_str) + 1 > char_budget:
                char_truncated = True
                break
            body_lines.append(line_str)
            actual_end = idx
            used_chars += len(line_str) + 1

        out = "\n".join([f"{rel} (lines {start}-{actual_end} of {total}):", *body_lines])
        if char_truncated and actual_end < total:
            out += f"\n... [truncated at line {actual_end} of {total}; pass offset={actual_end + 1} to continue]"
        return ToolExecResult(output=out, read_span=ReadSpan(file=rel, start=start, end=actual_end))
