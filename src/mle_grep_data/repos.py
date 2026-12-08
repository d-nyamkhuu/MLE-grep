"""Bare git repository management and read-only git queries."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections import OrderedDict
from pathlib import Path

from mle_grep_env.utils import repo_slug

logger = logging.getLogger(__name__)


class GitError(RuntimeError):
    """Raised when a git command fails unexpectedly."""


class BareRepoManager:
    """Manages bare git clones and provides read-only git lookups without checkouts."""

    def __init__(self, repos_dir: Path, tree_cache_size: int = 64) -> None:
        self.repos_dir = repos_dir
        self._tree_cache_size = max(1, tree_cache_size)
        self._tree_cache: OrderedDict[tuple[str, str], frozenset[str]] = OrderedDict()

    def bare_path(self, repo_name: str) -> Path:
        return self.repos_dir / f"{repo_slug(repo_name)}.git"

    def _is_valid_bare_repo(self, path: Path) -> bool:
        return path.exists() and self._run_git(["rev-parse", "--verify", "HEAD"], cwd=path, check=False).returncode == 0

    def ensure_cloned(
        self,
        repo_name: str,
        protocol: str = "https",
        update: bool = True,
        depth: int | None = None,
    ) -> Path:
        """Clone repo atomically as a bare repository if missing, or fetch updates if present."""
        self.repos_dir.mkdir(parents=True, exist_ok=True)
        target = self.bare_path(repo_name)
        tmp_target = self.repos_dir / f"{repo_slug(repo_name)}.git.tmp"
        url = f"git@github.com:{repo_name}.git" if protocol == "ssh" else f"https://github.com/{repo_name}.git"

        if target.exists():
            if self._is_valid_bare_repo(target):
                if update:
                    logger.info("Updating bare repo %s at %s", repo_name, target)
                    self._run_git(["fetch", "--prune", "origin", "+refs/heads/*:refs/heads/*"], cwd=target, check=True)
                else:
                    logger.info("Using existing bare repo %s at %s", repo_name, target)
                return target
            logger.warning("Detected incomplete/corrupt bare repo at %s; removing and re-cloning.", target)
            shutil.rmtree(target, ignore_errors=True)

        shutil.rmtree(tmp_target, ignore_errors=True)
        cmd = ["clone", "--bare"]
        if depth is not None and depth > 0:
            cmd.extend(["--depth", str(depth)])
        cmd.extend([url, str(tmp_target)])
        logger.info("Cloning bare repo %s -> %s", url, target)
        try:
            self._run_git(cmd, cwd=self.repos_dir, check=True)
            if not self._is_valid_bare_repo(tmp_target):
                raise GitError(f"Cloned bare repo at {tmp_target} failed HEAD verification")
            tmp_target.replace(target)
        except Exception:
            shutil.rmtree(tmp_target, ignore_errors=True)
            raise
        return target

    def commit_exists(self, repo_name: str, oid: str) -> bool:
        if not oid:
            return False
        return self._run_git(["cat-file", "-e", f"{oid}^{{commit}}"], cwd=self.bare_path(repo_name), check=False).returncode == 0

    def get_commit_parents(self, repo_name: str, oid: str) -> list[str]:
        proc = self._run_git(["rev-list", "--parents", "-n", "1", oid], cwd=self.bare_path(repo_name), check=True)
        parts = proc.stdout.decode("utf-8", errors="replace").strip().split()
        return parts[1:] if len(parts) > 1 else []

    def get_diff_name_only(self, repo_name: str, base_commit: str, target_commit: str) -> list[str]:
        proc = self._run_git(["diff", "--name-only", base_commit, target_commit], cwd=self.bare_path(repo_name), check=True)
        return [line for line in proc.stdout.decode("utf-8", errors="replace").splitlines() if line]

    def resolve_base_commit(
        self,
        repo_name: str,
        merge_oid: str | None,
        commits_count: int = 1,
        expected_changed_files: int | None = None,
    ) -> str | None:
        """Determine the exact pre-PR base commit in the local bare repo."""
        if not merge_oid or not self.commit_exists(repo_name, merge_oid):
            return None
        parents = self.get_commit_parents(repo_name, merge_oid)
        if not parents:
            return None
        first_parent = parents[0]
        if len(parents) >= 2:
            return first_parent

        if 1 < commits_count <= 25 and expected_changed_files:
            if len(self.get_diff_name_only(repo_name, first_parent, merge_oid)) < expected_changed_files:
                proc = self._run_git(["rev-parse", "--verify", f"{merge_oid}~{commits_count}"], cwd=self.bare_path(repo_name), check=False)
                if proc.returncode == 0:
                    candidate_oid = proc.stdout.decode("utf-8").strip()
                    if len(self.get_diff_name_only(repo_name, candidate_oid, merge_oid)) == expected_changed_files:
                        return candidate_oid
        return first_parent

    def get_diff(self, repo_name: str, base_commit: str, target_commit: str) -> str:
        proc = self._run_git(
            ["diff", "-U0", "-M", "--no-ext-diff", "--no-color", base_commit, target_commit],
            cwd=self.bare_path(repo_name),
            check=True,
        )
        return proc.stdout.decode("utf-8", errors="replace")

    def read_file_at_commit(self, repo_name: str, commit: str, file_path: str) -> bytes | None:
        proc = self._run_git(["show", f"{commit}:{file_path}"], cwd=self.bare_path(repo_name), check=False)
        return proc.stdout if proc.returncode == 0 else None

    def list_files_at_commit(self, repo_name: str, commit: str) -> frozenset[str]:
        key = (repo_name, commit)
        if key in self._tree_cache:
            self._tree_cache.move_to_end(key)
            return self._tree_cache[key]
        proc = self._run_git(["ls-tree", "-r", "--name-only", commit], cwd=self.bare_path(repo_name), check=True)
        files = frozenset(line for line in proc.stdout.decode("utf-8", errors="replace").splitlines() if line)
        self._tree_cache[key] = files
        while len(self._tree_cache) > self._tree_cache_size:
            self._tree_cache.popitem(last=False)
        return files

    @staticmethod
    def _run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[bytes]:
        proc = subprocess.run(
            ["git", "-c", "core.quotepath=false", *args],
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        if check and proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git {' '.join(args)} failed (exit {proc.returncode}): {stderr}")
        return proc
