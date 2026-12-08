#!/usr/bin/env python3
"""Background Hugging Face Hub checkpoint sync & restore utility for veRL on preemptible machines.

Watches `checkpoints_dir/latest_checkpointed_iteration.txt` and asynchronously uploads each
newly completed `global_step_<N>/` folder into an alternating pair of **private** HF Hub
model repos (`<repo-id>-a` <-> `<repo-id>-b`), then deletes the previous repo immediately
after upload succeeds.

Why alternating repos instead of overwriting + `super_squash_history` in one repo?
Hugging Face does not immediately reclaim squashed LFS/Xet blobs from `used_storage`
until delayed background GC runs, which quickly hits the 100 GB free private quota.
Deleting the previous repo reclaims `used_storage` immediately:
  - Peak private usage during upload: ~2 x 39.4 GB = ~78.8 GB (< 100 GB free limit)
  - Steady-state private usage: ~39.4 GB (1 full resumable checkpoint incl. optimizer)
  - Zero window with 0 cloud backups.

Usage (watch mode, run detached alongside veRL):
    python scripts/tools/sync_ckpts_hf.py \
        --ckpt-dir checkpoints/k2-horizon-3p7b-lora64-stage3 \
        --repo-id <user>/k2-stage3-ckpt

Usage (restore mode after a machine restart, before launching veRL with resume_mode=auto):
    python scripts/tools/sync_ckpts_hf.py \
        --ckpt-dir checkpoints/k2-horizon-3p7b-lora64-stage3 \
        --repo-id <user>/k2-stage3-ckpt \
        --restore
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError


def _slot_repos(base_repo_id: str) -> tuple[str, str]:
    base = base_repo_id.removesuffix("-a").removesuffix("-b")
    return f"{base}-a", f"{base}-b"


def _repo_exists(api: HfApi, repo_id: str) -> bool:
    try:
        api.repo_info(repo_id=repo_id, repo_type="model")
        return True
    except (RepositoryNotFoundError, HfHubHTTPError):
        return False


def _read_remote_step(api: HfApi, repo_id: str) -> int:
    try:
        local = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename="latest/latest_checkpointed_iteration.txt",
        )
        return int(Path(local).read_text(encoding="utf-8").strip())
    except Exception:
        return -1


def _wait_for_stable_dir(path: Path, settle_seconds: float = 10.0) -> None:
    """Wait until total size under `path` stops changing for `settle_seconds`."""
    prev_size = -1
    stable_since = time.time()
    while True:
        total = 0
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        if total == prev_size and total > 0:
            if time.time() - stable_since >= settle_seconds:
                return
        else:
            prev_size = total
            stable_since = time.time()
        time.sleep(2.0)


def restore_latest(api: HfApi, base_repo_id: str, ckpt_dir: Path) -> None:
    slot_a, slot_b = _slot_repos(base_repo_id)
    candidates = [slot_a, slot_b, base_repo_id]
    best_repo: str | None = None
    best_step = -1
    for repo in dict.fromkeys(candidates):
        if _repo_exists(api, repo):
            st = _read_remote_step(api, repo)
            print(f"[restore] Found {repo}: step={st}", flush=True)
            if st > best_step:
                best_step = st
                best_repo = repo

    if best_repo is None or best_step < 0:
        raise FileNotFoundError(f"No valid checkpoint found in {candidates}")

    print(f"[restore] Downloading latest/ (step {best_step}) from {best_repo} -> {ckpt_dir}...", flush=True)
    tmp_dl = ckpt_dir.parent / f".hf_restore_{ckpt_dir.name}"
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl)
    snapshot_download(
        repo_id=best_repo,
        repo_type="model",
        allow_patterns=["latest/**"],
        local_dir=str(tmp_dl),
    )
    src_latest = tmp_dl / "latest"
    iter_file = src_latest / "latest_checkpointed_iteration.txt"
    if not iter_file.exists():
        raise FileNotFoundError(f"No latest/latest_checkpointed_iteration.txt found in {best_repo}")
    step = iter_file.read_text(encoding="utf-8").strip()
    step_dir_name = f"global_step_{step}"
    src_step = src_latest / step_dir_name
    if not src_step.exists():
        raise FileNotFoundError(f"Expected {src_step} inside restored snapshot")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst_step = ckpt_dir / step_dir_name
    if dst_step.exists():
        shutil.rmtree(dst_step)
    shutil.move(str(src_step), str(dst_step))
    shutil.copy2(iter_file, ckpt_dir / "latest_checkpointed_iteration.txt")
    shutil.rmtree(tmp_dl, ignore_errors=True)
    print(f"[restore] Restored {dst_step} cleanly! veRL resume_mode=auto will pick up at step {step}.", flush=True)


def upload_step(api: HfApi, base_repo_id: str, ckpt_dir: Path, step: str) -> None:
    step_dir = ckpt_dir / f"global_step_{step}"
    if not step_dir.exists():
        print(f"[sync] Step dir {step_dir} missing, skipping.", flush=True)
        return
    _wait_for_stable_dir(step_dir, settle_seconds=10.0)
    size_gb = sum(p.stat().st_size for p in step_dir.rglob("*") if p.is_file()) / 1e9

    slot_a, slot_b = _slot_repos(base_repo_id)
    a_exists = _repo_exists(api, slot_a)
    b_exists = _repo_exists(api, slot_b)

    # Pick the inactive slot; if both exist (e.g. after crash), delete the older one first
    if a_exists and b_exists:
        sa, sb = _read_remote_step(api, slot_a), _read_remote_step(api, slot_b)
        if sa >= sb:
            target, active = slot_b, slot_a
        else:
            target, active = slot_a, slot_b
        print(f"[sync] Both slots exist (a={sa}, b={sb}); deleting stale {target} first...", flush=True)
        api.delete_repo(repo_id=target, repo_type="model", missing_ok=True)
    elif a_exists:
        target, active = slot_b, slot_a
    elif b_exists:
        target, active = slot_a, slot_b
    else:
        target, active = slot_a, None

    api.create_repo(repo_id=target, repo_type="model", private=True, exist_ok=True)
    print(f"[sync] Uploading global_step_{step} ({size_gb:.2f} GB) -> {target}/latest/...", flush=True)
    t0 = time.perf_counter()

    api.upload_folder(
        repo_id=target,
        repo_type="model",
        folder_path=str(step_dir),
        path_in_repo=f"latest/global_step_{step}",
        commit_message=f"Checkpoint global_step_{step} ({size_gb:.2f} GB)",
    )
    api.upload_file(
        repo_id=target,
        repo_type="model",
        path_or_fileobj=str(ckpt_dir / "latest_checkpointed_iteration.txt"),
        path_in_repo="latest/latest_checkpointed_iteration.txt",
        commit_message=f"Update latest_checkpointed_iteration.txt -> {step}",
    )
    dt = time.perf_counter() - t0
    print(f"[sync] Uploaded global_step_{step} to {target} in {dt:.1f}s ({(size_gb * 1024 / max(dt, 0.1)):.1f} MB/s)", flush=True)

    # Immediately delete the previous slot to reclaim HF private storage quota
    if active is not None:
        try:
            api.delete_repo(repo_id=active, repo_type="model", missing_ok=True)
            print(f"[sync] Deleted previous slot {active} cleanly (storage reclaimed immediately).", flush=True)
        except Exception as exc:
            print(f"[sync] Warning: failed to delete previous slot {active}: {exc}", flush=True)


def _remote_has_step(api: HfApi, repo_id: str, step: str) -> bool:
    try:
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
        prefix = f"global_step_{step}/"
        return any(f.startswith(prefix) for f in files)
    except Exception:
        return False


def upload_step_public_archive(
    api: HfApi,
    repo_id: str,
    ckpt_dir: Path,
    step: str,
    *,
    update_latest_marker: bool = True,
) -> None:
    """Upload `global_step_<step>/` into a single public HF repo without deleting prior steps."""
    step_dir = ckpt_dir / f"global_step_{step}"
    if not step_dir.exists() or not (step_dir / "actor").exists():
        print(f"[sync-public] Step dir {step_dir} missing actor/, skipping.", flush=True)
        return
    _wait_for_stable_dir(step_dir, settle_seconds=10.0)
    size_gb = sum(p.stat().st_size for p in step_dir.rglob("*") if p.is_file()) / 1e9

    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    print(f"[sync-public] Uploading global_step_{step} ({size_gb:.2f} GB) -> https://huggingface.co/{repo_id}/tree/main/global_step_{step}...", flush=True)
    t0 = time.perf_counter()

    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(step_dir),
        path_in_repo=f"global_step_{step}",
        commit_message=f"Archive checkpoint global_step_{step} ({size_gb:.2f} GB)",
    )
    if update_latest_marker and (ckpt_dir / "latest_checkpointed_iteration.txt").exists():
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(ckpt_dir / "latest_checkpointed_iteration.txt"),
            path_in_repo="latest_checkpointed_iteration.txt",
            commit_message=f"Update latest_checkpointed_iteration.txt -> {step}",
        )
    dt = time.perf_counter() - t0
    print(
        f"[sync-public] Archived global_step_{step} to {repo_id} in {dt:.1f}s ({(size_gb * 1024 / max(dt, 0.1)):.1f} MB/s)",
        flush=True,
    )


def restore_public_archive(api: HfApi, repo_id: str, ckpt_dir: Path, step: str | None = None) -> None:
    if step is None:
        local = hf_hub_download(repo_id=repo_id, repo_type="model", filename="latest_checkpointed_iteration.txt")
        step = Path(local).read_text(encoding="utf-8").strip()
    step_dir_name = f"global_step_{step}"
    print(f"[restore-public] Downloading {step_dir_name}/ from {repo_id} -> {ckpt_dir}...", flush=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[f"{step_dir_name}/**"],
        local_dir=str(ckpt_dir),
    )
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text(f"{step}\n", encoding="utf-8")
    print(f"[restore-public] Restored {ckpt_dir / step_dir_name} cleanly!", flush=True)


def main() -> None:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    p = argparse.ArgumentParser(description="Async Hugging Face Hub checkpoint watcher & restorer")
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--repo-id", type=str, required=True, help="HF repo id (uses <repo-id>-a/-b in private mode, or <repo-id> directly in --public-archive mode)")
    p.add_argument("--poll-seconds", type=float, default=15.0)
    p.add_argument("--restore", action="store_true", help="Restore latest (or --step) checkpoint from HF Hub and exit")
    p.add_argument("--step", type=str, default=None, help="Specific step to restore in --public-archive --restore mode")
    p.add_argument(
        "--public-archive",
        action="store_true",
        help="Archive EVERY checkpoint permanently under global_step_<N>/ in a single public HF model repo (no deletions).",
    )
    args = p.parse_args()

    api = HfApi()
    if args.public_archive:
        print(f"[sync-public] Permanent public HF archive repo: https://huggingface.co/{args.repo_id}", flush=True)
        if args.restore:
            restore_public_archive(api, args.repo_id, args.ckpt_dir, step=args.step)
            return

        # Backfill any existing intact local checkpoints (with actor/) not yet in the public archive
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
        existing_steps = sorted(
            (int(d.name.removeprefix("global_step_")), d.name.removeprefix("global_step_"))
            for d in args.ckpt_dir.glob("global_step_*")
            if d.is_dir() and d.name.removeprefix("global_step_").isdigit() and (d / "actor").exists()
        )
        for _, st in existing_steps:
            if not _remote_has_step(api, args.repo_id, st):
                upload_step_public_archive(api, args.repo_id, args.ckpt_dir, st, update_latest_marker=False)

        iter_file = args.ckpt_dir / "latest_checkpointed_iteration.txt"
        uploaded_steps: set[str] = {st for _, st in existing_steps}
        if iter_file.exists():
            cur = iter_file.read_text(encoding="utf-8").strip()
            if cur and cur in uploaded_steps:
                api.upload_file(
                    repo_id=args.repo_id,
                    repo_type="model",
                    path_or_fileobj=str(iter_file),
                    path_in_repo="latest_checkpointed_iteration.txt",
                    commit_message=f"Sync latest_checkpointed_iteration.txt -> {cur}",
                )
        print(f"[sync-public] Watching {iter_file} every {args.poll_seconds}s (keep every step)...", flush=True)
        while True:
            try:
                if iter_file.exists():
                    cur = iter_file.read_text(encoding="utf-8").strip()
                    if cur and cur not in uploaded_steps:
                        upload_step_public_archive(api, args.repo_id, args.ckpt_dir, cur, update_latest_marker=True)
                        uploaded_steps.add(cur)
            except Exception as exc:
                print(f"[sync-public] Error during sync poll: {exc}", flush=True)
            time.sleep(args.poll_seconds)
        return

    slot_a, slot_b = _slot_repos(args.repo_id)
    print(f"[sync] Alternating private HF repos: https://huggingface.co/{slot_a} <-> https://huggingface.co/{slot_b}", flush=True)

    if args.restore:
        restore_latest(api, args.repo_id, args.ckpt_dir)
        return

    iter_file = args.ckpt_dir / "latest_checkpointed_iteration.txt"
    last_uploaded: str | None = None
    print(f"[sync] Watching {iter_file} every {args.poll_seconds}s...", flush=True)
    while True:
        try:
            if iter_file.exists():
                cur = iter_file.read_text(encoding="utf-8").strip()
                if cur and cur != last_uploaded:
                    upload_step(api, args.repo_id, args.ckpt_dir, cur)
                    last_uploaded = cur
        except Exception as exc:
            print(f"[sync] Error during sync poll: {exc}", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
