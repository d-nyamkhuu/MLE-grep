"""Thread-safe `/dev/shm` LRU checkout pool backed by local bare git clones.

Extracts pure source trees via `git archive` (zero `.git` history so agents cannot
cheat by reading git logs) while stripping binary assets and oversized files.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from mle_grep_env.utils import repo_slug

logger = logging.getLogger(__name__)

SKIP_EXTENSIONS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff", ".svg", ".pdf",
        ".whl", ".so", ".dylib", ".dll", ".a", ".o", ".pyc", ".pyo",
        ".pt", ".pth", ".bin", ".safetensors", ".onnx", ".gguf",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
        ".mp4", ".mov", ".wav", ".mp3", ".woff", ".woff2", ".ttf", ".eot",
    }
)


@dataclass
class _PoolEntry:
    path: Path
    refcount: int = 0


class CheckoutLease:
    """Context manager holding a pinned reference to a checked-out repo snapshot."""

    def __init__(self, pool: CheckoutPool, key: tuple[str, str], path: Path) -> None:
        self._pool = pool
        self._key = key
        self.path = path
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._pool._release(self._key)

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class CheckoutPool:
    """LRU pool of stripped checkouts in `/dev/shm` with detached incremental slot recycling."""

    def __init__(
        self,
        repos_dir: Path,
        mount_dir: Path | None = None,
        max_entries: int = 32,
        max_file_bytes: int = 2 * 1024 * 1024,
        max_concurrent_extracts: int | None = None,
    ) -> None:
        self.repos_dir = Path(repos_dir)
        if mount_dir is not None:
            self.mount_dir = Path(mount_dir)
        elif Path("/dev/shm").is_dir():
            self.mount_dir = Path("/dev/shm/mle_grep_pool")
        else:
            self.mount_dir = Path("/tmp/mle_grep_pool")

        self.mount_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max(1, max_entries)
        self.max_file_bytes = max_file_bytes
        self._tar_bin = shutil.which("tar") or "tar"  # required; there is no pure-Python extraction fallback
        self._tar_exclude_args = [arg for ext in sorted(SKIP_EXTENSIONS) for arg in ("--exclude", f"*{ext}")]
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], _PoolEntry] = OrderedDict()
        self._inflight_locks: dict[tuple[str, str], threading.Lock] = {}
        conc = max_concurrent_extracts or max(2, min(8, (os.cpu_count() or 4) // 2))
        self._extract_sem = threading.Semaphore(conc)
        self._slot_counter = 0
        self.hits = 0
        self.misses = 0
        self.incremental_switches = 0

    def bare_repo_path(self, repo: str) -> Path:
        return self.repos_dir / f"{repo_slug(repo)}.git"

    def acquire(self, repo: str, commit: str) -> CheckoutLease:
        """Acquire a pinned checkout path for `(repo, commit)` (hit, incremental recycle, or cold extract)."""
        key = (repo, commit)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.path.exists():
                entry.refcount += 1
                self._entries.move_to_end(key)
                self.hits += 1
                return CheckoutLease(self, key, entry.path)
            key_lock = self._inflight_locks.setdefault(key, threading.Lock())

        with key_lock:
            recycle_old_commit: str | None = None
            recycle_path: Path | None = None
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None and entry.path.exists():
                    entry.refcount += 1
                    self._entries.move_to_end(key)
                    self.hits += 1
                    return CheckoutLease(self, key, entry.path)

                for old_key, ent in list(self._entries.items()):
                    if old_key[0] == repo and ent.refcount == 0 and ent.path.exists():
                        self._entries.pop(old_key)
                        recycle_old_commit, recycle_path = old_key[1], ent.path
                        break

            used_incremental = False
            if recycle_path is not None and recycle_old_commit is not None:
                with self._extract_sem:
                    used_incremental = self._switch_slot_incremental(repo, recycle_old_commit, commit, recycle_path)
                if used_incremental:
                    dest = recycle_path
                else:
                    shutil.rmtree(recycle_path, ignore_errors=True)
                    with self._extract_sem:
                        dest = self._extract_commit(repo, commit)
            else:
                with self._extract_sem:
                    dest = self._extract_commit(repo, commit)

            with self._lock:
                self.misses += 1
                if used_incremental:
                    self.incremental_switches += 1
                self._entries[key] = _PoolEntry(path=dest, refcount=1)
                self._entries.move_to_end(key)
                evicted = self._pop_evictions_unlocked()
            for old_path in evicted:
                shutil.rmtree(old_path, ignore_errors=True)
            return CheckoutLease(self, key, dest)

    def _release(self, key: tuple[str, str]) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.refcount > 0:
                entry.refcount -= 1
            evicted = self._pop_evictions_unlocked()
        for old_path in evicted:
            shutil.rmtree(old_path, ignore_errors=True)

    def _pop_evictions_unlocked(self) -> list[Path]:
        evicted_paths: list[Path] = []
        while len(self._entries) > self.max_entries:
            evict_key = next((k for k, ent in self._entries.items() if ent.refcount == 0), None)
            if evict_key is None:
                break
            evicted_paths.append(self._entries.pop(evict_key).path)
        return evicted_paths

    def _switch_slot_incremental(self, repo: str, old_commit: str, new_commit: str, slot_dir: Path) -> bool:
        """Update an existing detached slot in-place from `old_commit` -> `new_commit` without `.git`."""
        bare = self.bare_repo_path(repo)
        if not bare.exists():
            return False
        if old_commit == new_commit:
            return True

        diff_proc = subprocess.run(
            ["git", f"--git-dir={bare}", "diff-tree", "-r", "--no-renames", "-z", old_commit, new_commit],
            stdin=subprocess.DEVNULL,
            capture_output=True,
        )
        if diff_proc.returncode != 0:
            return False

        tokens = diff_proc.stdout.split(b"\x00")
        to_write: list[tuple[str, str, str]] = []
        to_del: list[str] = []
        for i in range(0, len(tokens) - 1, 2):
            meta = tokens[i].decode("utf-8", errors="replace")
            rel_path = tokens[i + 1].decode("utf-8", errors="replace")
            if not meta.startswith(":") or not rel_path:
                continue
            parts = meta.split()
            if len(parts) < 5:
                continue
            new_mode, new_sha, status = parts[1], parts[3], parts[4]
            rel_p = Path(rel_path)
            if rel_p.is_absolute() or ".." in rel_p.parts:
                continue
            if status == "D" or new_mode == "160000" or rel_p.suffix.lower() in SKIP_EXTENSIONS:
                to_del.append(rel_path)
            else:
                to_write.append((rel_path, new_mode, new_sha))

        if len(to_write) + len(to_del) > 2500:
            return False

        try:
            for rel_path in to_del:
                fp = slot_dir / rel_path
                if fp.is_symlink() or fp.is_file():
                    fp.unlink(missing_ok=True)
                elif fp.is_dir():
                    shutil.rmtree(fp, ignore_errors=True)

            if to_write:
                req = "".join(f"{sha}\n" for _, _, sha in to_write).encode("ascii")
                cat_proc = subprocess.run(
                    ["git", f"--git-dir={bare}", "cat-file", "--batch"],
                    input=req,
                    capture_output=True,
                )
                if cat_proc.returncode != 0:
                    return False
                buf = cat_proc.stdout
                pos = 0
                for rel_path, new_mode, _ in to_write:
                    nl = buf.index(b"\n", pos)
                    hdr = buf[pos:nl].decode("utf-8", errors="replace").split()
                    if len(hdr) < 3 or hdr[1] == "missing":
                        pos = nl + 1
                        continue
                    size = int(hdr[2])
                    data = buf[nl + 1 : nl + 1 + size]
                    pos = nl + 1 + size + 1

                    out_fp = slot_dir / rel_path
                    if self.max_file_bytes > 0 and size > self.max_file_bytes:
                        if out_fp.is_symlink() or out_fp.is_file():
                            out_fp.unlink(missing_ok=True)
                        continue
                    parent = out_fp.parent
                    if parent.is_file() or parent.is_symlink():
                        parent.unlink(missing_ok=True)
                    parent.mkdir(parents=True, exist_ok=True)
                    if out_fp.is_dir() and not out_fp.is_symlink():
                        shutil.rmtree(out_fp, ignore_errors=True)
                    elif out_fp.is_symlink():
                        out_fp.unlink(missing_ok=True)
                    if new_mode == "120000":
                        target_str = data.decode("utf-8", errors="replace")
                        if not target_str.startswith("/") and ".." not in Path(target_str).parts:
                            os.symlink(target_str, out_fp)
                    else:
                        out_fp.write_bytes(data)
            return True
        except Exception:
            return False

    def _extract_commit(self, repo: str, commit: str) -> Path:
        bare = self.bare_repo_path(repo)
        if not bare.exists():
            raise FileNotFoundError(f"Bare repository not found for {repo}: {bare}")

        slug = repo_slug(repo)
        with self._lock:
            self._slot_counter += 1
            slot_id = self._slot_counter
        target = self.mount_dir / f"{slug}__p{os.getpid()}_s{slot_id}_{commit[:10]}"
        tmp_dir = self.mount_dir / f".tmp_{slug}__p{os.getpid()}_{commit[:12]}_{threading.get_ident()}"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._extract_streaming_tar(bare, repo, commit, tmp_dir)
            shutil.rmtree(target, ignore_errors=True)
            tmp_dir.replace(target)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return target

    def _extract_streaming_tar(self, bare: Path, repo: str, commit: str, tmp_dir: Path) -> None:
        p_git = subprocess.Popen(
            ["git", f"--git-dir={bare}", "archive", "--format=tar", commit],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )
        p_tar = subprocess.Popen(
            [
                self._tar_bin, "-xf", "-", "-C", str(tmp_dir),
                "--no-same-owner", "--no-same-permissions", *self._tar_exclude_args,
            ],
            stdin=p_git.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert p_git.stdout is not None
        p_git.stdout.close()
        _, tar_err = p_tar.communicate()
        git_err = p_git.stderr.read() if p_git.stderr is not None else b""
        if p_git.wait() != 0:
            raise RuntimeError(f"git archive failed for {repo}@{commit}: {git_err.decode('utf-8', errors='replace').strip()}")
        if p_tar.returncode != 0:
            raise RuntimeError(f"tar extract failed for {repo}@{commit}: {tar_err.decode('utf-8', errors='replace').strip()}")

        if self.max_file_bytes > 0:
            stack = [str(tmp_dir)]
            limit = self.max_file_bytes
            while stack:
                cur = stack.pop()
                try:
                    with os.scandir(cur) as it:
                        for entry in it:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    stack.append(entry.path)
                                elif entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_size > limit:
                                    os.unlink(entry.path)
                            except OSError:
                                continue
                except OSError:
                    continue

    def clear(self) -> None:
        """Remove all unpinned cached checkouts from the pool."""
        with self._lock:
            to_remove = [k for k, ent in self._entries.items() if ent.refcount == 0]
            paths = [self._entries.pop(k).path for k in to_remove]
        for p in paths:
            shutil.rmtree(p, ignore_errors=True)
