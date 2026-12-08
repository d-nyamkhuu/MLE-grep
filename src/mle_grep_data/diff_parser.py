"""Unified diff parsing and ground-truth target file filtering."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from mle_grep_data.config import FilterConfig

DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

SOURCE_EXTENSIONS = frozenset(
    {
        ".py", ".pyi", ".pyx", ".pxd", ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx",
        ".cu", ".cuh", ".go", ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".java", ".kt", ".scala", ".yaml", ".yml",
    }
)

NON_TARGET_FILENAMES = frozenset(
    {
        ".pre-commit-config.yaml", ".pre-commit-config.yml", ".readthedocs.yaml", ".readthedocs.yml",
        "pnpm-lock.yaml", "codecov.yml", ".codecov.yml", "mkdocs.yml", "dependabot.yml",
        "dependabot.yaml", "action.yml", "action.yaml",
    }
)

NON_TARGET_DIR_SEGMENTS = frozenset(
    {
        "test", "tests", "__tests__", "testing", "spec", "specs",
        "benchmark", "benchmarks", "bench", "example", "examples",
        "doc", "docs", "documentation", "scripts", ".github", ".circleci",
        ".buildkite", "build_tools", "ci", "migrations", "snapshots",
        "__snapshots__", "fixtures", "testdata", "third_party", "vendor",
    }
)

TEST_FILENAME_RE = re.compile(r"^(test_.+|.+_test|.+_tests|.+_spec|.+_bench|conftest|setup)\.[a-zA-Z0-9]+$")


@dataclass
class FileDiff:
    old_path: str
    new_path: str
    status: str = "M"  # "A", "M", "D", "R"
    is_binary: bool = False
    added_lines: int = 0
    deleted_lines: int = 0
    base_hunks: list[tuple[int, int]] = field(default_factory=list)

    @property
    def changed_lines(self) -> int:
        return self.added_lines + self.deleted_lines

    @property
    def effective_path(self) -> str:
        """Path as it exists at base_commit (or new_path for added files)."""
        return self.new_path if self.status == "A" else self.old_path


@dataclass
class FilteredPatch:
    target_files: list[FileDiff]
    total_target_changed_lines: int


def is_non_target_file(path: str, extra_extensions: tuple[str, ...] = ()) -> bool:
    """Return True if path is a test, doc, config, lockfile, or non-source asset."""
    p = PurePosixPath(path)
    allowed = SOURCE_EXTENSIONS if not extra_extensions else (SOURCE_EXTENSIONS | set(extra_extensions))
    if p.suffix.lower() not in allowed:
        return True
    if any(seg in NON_TARGET_DIR_SEGMENTS or seg.startswith(".") for seg in (part.lower() for part in p.parts[:-1])):
        return True
    fname = p.name.lower()
    return fname in NON_TARGET_FILENAMES or bool(TEST_FILENAME_RE.match(fname)) or ".test." in fname or ".spec." in fname


def _unquote_git_path(raw: str) -> str:
    if raw.startswith('"') and raw.endswith('"'):
        decoded, _ = codecs.escape_decode(raw[1:-1].encode("utf-8"))
        return decoded.decode("utf-8", errors="replace")
    return raw


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse `git diff -U0 -M` output into structured per-file diffs."""
    files: list[FileDiff] = []
    current: FileDiff | None = None

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            if m := DIFF_HEADER_RE.match(line):
                current = FileDiff(old_path=_unquote_git_path(m.group(1)), new_path=_unquote_git_path(m.group(2)))
                files.append(current)
            else:
                current = None
            continue
        if current is None:
            continue

        if line.startswith("new file mode "):
            current.status = "A"
        elif line.startswith("deleted file mode "):
            current.status = "D"
        elif line.startswith("rename from "):
            current.status = "R"
            current.old_path = _unquote_git_path(line.removeprefix("rename from "))
        elif line.startswith("rename to "):
            current.status = "R"
            current.new_path = _unquote_git_path(line.removeprefix("rename to "))
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            current.is_binary = True
        elif line.startswith("@@ ") and (hm := HUNK_HEADER_RE.match(line)):
            old_start = int(hm.group(1))
            old_count = int(hm.group(2)) if hm.group(2) is not None else 1
            new_count = int(hm.group(4)) if hm.group(4) is not None else 1
            current.deleted_lines += old_count
            current.added_lines += new_count
            if current.status != "A":
                anchor = max(1, old_start)
                current.base_hunks.append((anchor, anchor + 1) if old_count == 0 else (anchor, anchor + old_count - 1))

    return files


def filter_patch(
    file_diffs: list[FileDiff],
    filters: FilterConfig,
    extra_extensions: tuple[str, ...] = (),
) -> tuple[FilteredPatch | None, str | None]:
    """Strip non-target files, reject pure-new-file PRs, and apply scope filters."""
    target_all = [
        fd
        for fd in file_diffs
        if not fd.is_binary and fd.changed_lines > 0 and not is_non_target_file(fd.effective_path, extra_extensions=extra_extensions)
    ]
    if not target_all:
        return None, "no_target_source_files"

    existing_targets = [fd for fd in target_all if fd.status != "A" and fd.base_hunks]
    if not existing_targets:
        return None, "pure_new_files"

    total_lines = sum(fd.changed_lines for fd in target_all)
    new_lines = sum(fd.changed_lines for fd in target_all if fd.status == "A")
    if total_lines > 0 and (new_lines / total_lines) > filters.max_new_file_line_ratio:
        return None, "mostly_new_files"
    if len(existing_targets) < filters.min_target_files:
        return None, "too_few_files"
    if len(existing_targets) > filters.max_target_files:
        return None, "too_many_files"

    existing_lines = sum(fd.changed_lines for fd in existing_targets)
    if existing_lines < filters.min_changed_lines:
        return None, "too_few_lines"
    if existing_lines > filters.max_changed_lines:
        return None, "too_many_lines"

    return FilteredPatch(target_files=existing_targets, total_target_changed_lines=existing_lines), None
