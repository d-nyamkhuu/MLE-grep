"""Native veRL 0.9.1 V1 Full-DAPO (`filter_groups`) + 3-Phase Luna Curriculum trainer entrypoint.

Builds directly on veRL 0.9.1's V1 TransferQueue + Sync DAPO `ReplayBuffer` stack while adding:
1. `CurriculumIndexSampler` plugged into `StatefulDataLoader` (`gen_batch_size=1`, `num_workers=0`)
   for zero-lag Easy -> Easy+Med -> Easy+Med+Hard phase transitions with `shuffle=true` per phase.
2. `SmartSyncReplayBuffer`: GPU-saturating single-wave initial dispatch (`ceil(B / ema_keep_rate)`),
   fast `0.25s` TransferQueue polling (vs default `2.0s`), and exact expected-deficit refills that
   preserve strict unbiased on-policy draining (`inflight_count == 0` before group selection).
3. A `${read_file:<path>}` config resolver, so `actor_rollout_ref.model.custom_chat_template` can point at a
   pinned `.jinja` file (see `configs/train/`).
4. Exact checkpoint persistence/resume of curriculum tier pointers and EMA keep-rate.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from pprint import pprint
from typing import Any

from mle_grep_env.integrations.dapo_curriculum import (
    CurriculumIndexSampler,
    parse_curriculum_phases,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _extract_curriculum_tiers(train_dataset: Any) -> list[str]:
    """Extract per-row `curriculum_tier` labels from a veRL `RLHFDataset`."""
    df = getattr(train_dataset, "dataframe", None)
    if df is None:
        raise ValueError("train_dataset has no `dataframe` attribute for curriculum sampling")
    if hasattr(df, "column_names"):
        if "curriculum_tier" not in df.column_names:
            raise ValueError(
                f"Curriculum sampling enabled, but dataset columns {df.column_names} lack 'curriculum_tier'."
            )
        return [str(v or "unknown") for v in df["curriculum_tier"]]
    if "curriculum_tier" not in df:
        raise ValueError("Curriculum sampling enabled, but dataframe lacks 'curriculum_tier' column.")
    return [str(v or "unknown") for v in df["curriculum_tier"].tolist()]


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(obj, DictConfig):
            res = OmegaConf.to_container(obj, resolve=True)
            return res if isinstance(res, dict) else {}
    except Exception:
        pass
    return dict(obj)


try:
    import hydra
    import ray
    from omegaconf import DictConfig, OmegaConf, open_dict
    from torchdata.stateful_dataloader import StatefulDataLoader
    from transfer_queue import KVBatchMeta
    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.trainer.ppo.v1 import get_trainer_cls
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, _accumulate_eviction_metrics
    from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
    from verl.utils.config import validate_config
    from verl.utils.dataset.rl_dataset import collate_fn
    from verl.utils.device import auto_set_device
    from verl.utils.import_utils import load_class_from_fqn
    from verl.utils.logging_utils import configure_verl_logging
    from verl.utils.skip import SkipManager

    _HAS_VERL_V1 = True
except Exception:  # pragma: no cover - CPU unit-test environments without veRL
    _HAS_VERL_V1 = False
    DictConfig = Any  # type: ignore[assignment,misc]


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if hasattr(obj, "get"):
        return obj.get(key, default)
    return getattr(obj, key, default)


def configure_v1_bypass_mode(config: Any) -> bool:
    """Wire veRL V1 `bypass_mode` into `actor.policy_loss` BEFORE Ray worker init.

    veRL 0.9.1 V1's `_compute_old_log_prob()` skips recomputing `old_log_probs` when
    `algorithm.rollout_correction.bypass_mode=true`, but omits classic `ray_trainer.py`'s
    `apply_bypass_mode()` call — and in V1 the Ray actor worker freezes `ActorConfig`
    into `self.loss_fn = partial(ppo_loss, config=actor_config)` at worker startup.

    Wiring `actor_rollout_ref.actor.policy_loss` before `trainer.init()` guarantees the
    actor worker uses `compute_policy_loss_bypass_mode()` with Token-TIS + K3-RS.
    """
    algo_cfg = _cfg_get(config, "algorithm")
    rollout_corr = _cfg_get(algo_cfg, "rollout_correction")
    if not rollout_corr or not bool(_cfg_get(rollout_corr, "bypass_mode", False)):
        return False

    arr_cfg = _cfg_get(config, "actor_rollout_ref")
    actor_cfg = _cfg_get(arr_cfg, "actor")
    rollout_cfg = _cfg_get(arr_cfg, "rollout")
    data_cfg = _cfg_get(config, "data")

    if not bool(_cfg_get(rollout_cfg, "calculate_log_probs", False)):
        raise ValueError(
            "algorithm.rollout_correction.bypass_mode=true requires "
            "actor_rollout_ref.rollout.calculate_log_probs=true."
        )

    loss_type = str(_cfg_get(rollout_corr, "loss_type", "ppo_clip") or "ppo_clip")
    batch_normalize = bool(_cfg_get(rollout_corr, "rollout_is_batch_normalize", False))
    if loss_type == "reinforce":
        ppo_epochs = int(_cfg_get(actor_cfg, "ppo_epochs", 1) or 1)
        ppo_mini_batch_size = int(_cfg_get(actor_cfg, "ppo_mini_batch_size", 0) or 0)
        train_batch_size = int(_cfg_get(data_cfg, "train_batch_size", 0) or 0)
        if ppo_epochs != 1:
            raise ValueError(
                f"bypass_mode with loss_type='reinforce' requires ppo_epochs==1 (got {ppo_epochs}) "
                "because REINFORCE has no PPO clipping ratio."
            )
        if train_batch_size <= 0 or ppo_mini_batch_size != train_batch_size:
            raise ValueError(
                f"bypass_mode with loss_type='reinforce' requires strictly 1 mini-batch per step "
                f"(ppo_mini_batch_size={ppo_mini_batch_size} != train_batch_size={train_batch_size})."
            )
        if batch_normalize:
            raise ValueError(
                "bypass_mode with rollout_is_batch_normalize=true is disallowed because per-microbatch "
                "normalization differs from full-batch normalization."
            )
    elif loss_type != "ppo_clip":
        raise ValueError(f"Unsupported rollout_correction.loss_type={loss_type!r}; expected 'reinforce' or 'ppo_clip'.")

    rc_payload = {
        "_target_": "verl.trainer.config.algorithm.RolloutCorrectionConfig",
        "bypass_mode": True,
        "loss_type": loss_type,
        "rollout_is": _cfg_get(rollout_corr, "rollout_is", None),
        "rollout_is_threshold": _cfg_get(rollout_corr, "rollout_is_threshold", 2.0),
        "rollout_is_batch_normalize": batch_normalize,
        "rollout_rs": _cfg_get(rollout_corr, "rollout_rs", None),
        "rollout_rs_threshold": _cfg_get(rollout_corr, "rollout_rs_threshold", None),
    }

    try:
        from omegaconf import DictConfig as _OCDictConfig
        from omegaconf import open_dict as _open_dict
    except Exception:
        _OCDictConfig = None
        _open_dict = None

    if _OCDictConfig is not None and isinstance(actor_cfg, _OCDictConfig):
        with _open_dict(actor_cfg):
            if actor_cfg.get("policy_loss", None) is None:
                actor_cfg["policy_loss"] = {"_target_": "verl.workers.config.PolicyLossConfig"}
            with _open_dict(actor_cfg["policy_loss"]):
                actor_cfg["policy_loss"]["loss_mode"] = "bypass_mode"
                actor_cfg["policy_loss"]["rollout_correction"] = rc_payload
    else:
        if actor_cfg.get("policy_loss") is None:
            actor_cfg["policy_loss"] = {"_target_": "verl.workers.config.PolicyLossConfig"}
        actor_cfg["policy_loss"]["loss_mode"] = "bypass_mode"
        actor_cfg["policy_loss"]["rollout_correction"] = rc_payload

    logger.info(
        "[V1 bypass_mode] Wired actor.policy_loss.loss_mode='bypass_mode' pre-worker-init "
        "(loss_type=%s, rollout_is=%s@%s, rollout_rs=%s@%s)",
        loss_type,
        rc_payload["rollout_is"],
        rc_payload["rollout_is_threshold"],
        rc_payload["rollout_rs"],
        rc_payload["rollout_rs_threshold"],
    )
    return True


def compute_initial_dispatch_count(
    target_batch_size: int,
    ema_keep_rate: float,
    max_inflight_prompts: int,
    *,
    overshoot_cap: float = 1.65,
) -> int:
    """Compute GPU-saturating Wave-1 prompt count for unbiased Sync DAPO filtering."""
    target = max(1, int(target_batch_size))
    rate = max(0.30, min(0.98, float(ema_keep_rate)))
    est = int(math.ceil(target / rate))
    cap = min(max(target, int(max_inflight_prompts)), max(target, int(math.ceil(target * overshoot_cap))))
    return max(target, min(cap, est))


def compute_smart_refill_count(
    target_batch_size: int,
    n_sampleable: int,
    n_inflight: int,
    ema_keep_rate: float,
    max_inflight_prompts: int,
    *,
    gen_batch_size: int = 1,
) -> int:
    """Compute exact expected-deficit refill prompt count to keep SGLang saturated without wild overshoot."""
    if n_sampleable >= target_batch_size:
        return 0
    rate = max(0.30, min(0.98, float(ema_keep_rate)))
    expected_from_inflight = int(math.floor(n_inflight * rate))
    expected_total = n_sampleable + expected_from_inflight
    if expected_total >= target_batch_size and n_inflight > 0:
        return 0
    deficit = max(1, target_batch_size - expected_total)
    desired = max(1, int(math.ceil(deficit / rate)))
    available_slots = max(0, max_inflight_prompts - n_inflight)
    dispatch = min(desired, available_slots)
    gbs = max(1, int(gen_batch_size))
    dispatch -= dispatch % gbs
    return max(0, dispatch)


if _HAS_VERL_V1:

    class SmartSyncReplayBuffer(ReplayBuffer):
        """Sync DAPO ReplayBuffer optimized for maximum Blackwell GPU occupancy.

        Improvements over stock V1 `ReplayBuffer`:
        - `poll_interval=0.25s` (8x faster refill dispatch vs default `2.0s`).
        - Adaptive Wave-1 oversubscription (`recommended_initial_prompts`) based on EMA informative keep rate,
          launching ~40-48 prompts in one saturated parallel wave instead of sequential `32 -> 2k` waves.
        - Exact expected-deficit refills (`compute_smart_refill_count`) instead of flat `2k` overshoot.
        - Preserves strict unbiased on-policy draining (`inflight_count == 0` before selection).
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            skw = _to_plain_dict(kwargs.get("sampler_kwargs"))
            kwargs.setdefault("poll_interval", float(skw.get("poll_interval", 0.25)))
            super().__init__(*args, **kwargs)
            self._ema_keep_rate = float(skw.get("initial_keep_rate", 0.72))
            self._ema_alpha = float(skw.get("ema_alpha", 0.35))
            self._overshoot_cap = float(skw.get("initial_overshoot_cap", 1.65))

        def state_dict(self) -> dict[str, Any]:
            return {"ema_keep_rate": self._ema_keep_rate}

        def load_state_dict(self, state: dict[str, Any]) -> None:
            if "ema_keep_rate" in state:
                self._ema_keep_rate = max(0.25, min(0.95, float(state["ema_keep_rate"])))

        def recommended_initial_prompts(self, target_batch_size: int) -> int:
            if self.filter_groups_metric is None:
                return int(target_batch_size)
            max_inflight = self.max_inflight_gen_batches * (self.train_batch_size or int(target_batch_size))
            return compute_initial_dispatch_count(
                target_batch_size=target_batch_size,
                ema_keep_rate=self._ema_keep_rate,
                max_inflight_prompts=max_inflight,
                overshoot_cap=self._overshoot_cap,
            )

        @SkipManager.annotate_tq(role="rollout_tq", phase="sample")
        def sample(self, global_steps: int, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
            if partition_id == "val" or self.filter_groups_metric is None:
                return super().sample(global_steps=global_steps, partition_id=partition_id, batch_size=batch_size)

            last_debug_time = time.time()
            eviction_metrics: dict[str, Any] = {}
            draining = False
            max_inflight_prompts = self.max_inflight_gen_batches * (self.train_batch_size or batch_size)
            total_dapo_evicted = 0
            total_refill_dispatched = 0

            while True:
                self._sync_metadata_from_transfer_queue()

                eviction_reasons = self._terminal_eviction_reasons(global_steps, partition_id)
                evicted_uids, stale_count, dapo_count, metrics = self._evict_terminal_groups(
                    global_steps, partition_id, eviction_reasons
                )
                if evicted_uids:
                    _accumulate_eviction_metrics(eviction_metrics, metrics, stale_count)
                    total_dapo_evicted += dapo_count

                sampleable_keys = self._sampleable_terminal_keys(partition_id, eviction_reasons)
                has_enough_samples = len(sampleable_keys) >= batch_size
                inflight_count = len(self.pending_keys[partition_id]) + len(self.running_keys[partition_id])

                if has_enough_samples:
                    draining = True
                elif not draining:
                    dispatch_count = compute_smart_refill_count(
                        target_batch_size=batch_size,
                        n_sampleable=len(sampleable_keys),
                        n_inflight=inflight_count,
                        ema_keep_rate=self._ema_keep_rate,
                        max_inflight_prompts=max_inflight_prompts,
                        gen_batch_size=self.gen_batch_size or 1,
                    )
                    if dispatch_count > 0:
                        assert self.refill_fn is not None
                        self.refill_fn(dispatch_count)
                        total_refill_dispatched += dispatch_count
                        continue

                if has_enough_samples and inflight_count == 0:
                    selected_prompt_uids, partition_snapshot, _ = self._select_prompt_uids(
                        partition_id, sampleable_keys, batch_size
                    )
                    surplus_uids = sampleable_keys - set(selected_prompt_uids)
                    if surplus_uids:
                        self._clear_groups(partition_id, surplus_uids)
                        key = f"{self._metrics_prefix(partition_id)}/filter_groups/discarded_surplus_samples"
                        eviction_metrics[key] = eviction_metrics.get(key, 0) + len(surplus_uids)

                    total_completed = len(sampleable_keys) + total_dapo_evicted
                    step_keep_rate = len(sampleable_keys) / max(1, total_completed)
                    self._ema_keep_rate = max(
                        0.25,
                        min(0.95, (1.0 - self._ema_alpha) * self._ema_keep_rate + self._ema_alpha * step_keep_rate),
                    )
                    pfx = self._metrics_prefix(partition_id)
                    eviction_metrics[f"{pfx}/filter_groups/keep_rate"] = float(step_keep_rate)
                    eviction_metrics[f"{pfx}/filter_groups/ema_keep_rate"] = float(self._ema_keep_rate)
                    eviction_metrics[f"{pfx}/filter_groups/informative_groups_found"] = float(len(sampleable_keys))
                    eviction_metrics[f"{pfx}/filter_groups/refill_dispatched"] = float(total_refill_dispatched)
                    break

                last_debug_time = self._wait_for_next_poll(partition_id, last_debug_time)

            selected_uids = set(selected_prompt_uids)
            if not any(key.split("_")[0] in selected_uids for key in partition_snapshot):
                message = "Sync replay buffer selected terminal groups with no materializable trajectories."
                if not self.sync_refill_failed_groups:
                    message += " Enable trainer.v1.sampler.sync_refill_failed_groups to replace failed groups."
                raise RuntimeError(message)
            return self._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot), eviction_metrics

    class CurriculumPPOTrainerSync(PPOTrainerSync):
        """V1 Sync PPO/DAPO trainer with 3-phase `luna` curriculum + smart wave dispatch + template patching."""

        def __init__(self, config: DictConfig) -> None:
            self.curriculum_sampler: CurriculumIndexSampler | None = None
            self._last_logged_phase: int | None = None
            configure_v1_bypass_mode(config)
            super().__init__(config)

        def _build_replay_buffer(self) -> ReplayBuffer:
            sampler_config = self.config.trainer.v1.sampler
            custom_sampler = sampler_config.get("custom_sampler", None)
            has_custom_sampler = bool(
                custom_sampler is not None and custom_sampler.get("path") and custom_sampler.get("name")
            )
            if has_custom_sampler or self.trainer_mode != "sync":
                return super()._build_replay_buffer()

            filter_groups_metric = self._resolve_filter_groups_metric()
            sync_refill_failed_groups = bool(sampler_config.get("sync_refill_failed_groups", False))
            filter_groups = self.config.algorithm.get("filter_groups", None)
            max_inflight_gen_batches = 1
            if filter_groups_metric is not None and filter_groups is not None:
                max_inflight_gen_batches = int(filter_groups.get("max_inflight_gen_batches", 1))
            train_batch_size = int(self.config.data.train_batch_size)
            gen_batch_size = (
                1
                if filter_groups_metric is not None or sync_refill_failed_groups
                else int(self.config.data.get("gen_batch_size", None) or train_batch_size)
            )
            return SmartSyncReplayBuffer(
                trainer_mode=self.trainer_mode,
                trainer_config=self.config.trainer.v1.get(self.trainer_mode, {}),
                max_off_policy_threshold=sampler_config.max_off_policy_threshold,
                max_off_policy_strategy=sampler_config.max_off_policy_strategy,
                sampler_kwargs=sampler_config.sampler_kwargs,
                refill_fn=self._add_prompts_to_generate,
                filter_groups_metric=filter_groups_metric,
                sync_refill_failed_groups=sync_refill_failed_groups,
                train_batch_size=train_batch_size,
                gen_batch_size=gen_batch_size,
                max_inflight_gen_batches=max_inflight_gen_batches,
            )

        def _init_dataloader(self) -> None:
            super()._init_dataloader()
            self._apply_lr_schedule_steps()
            skw = _to_plain_dict(self.config.trainer.v1.sampler.get("sampler_kwargs", {}))
            curr_cfg = skw.get("curriculum") or {}
            if not curr_cfg or not bool(curr_cfg.get("enable", False)):
                logger.info("Curriculum sampling disabled; using standard veRL train_dataloader.")
                return

            tiers = _extract_curriculum_tiers(self.train_dataset)
            phases = parse_curriculum_phases(curr_cfg.get("phases"))
            seed = int(curr_cfg.get("seed", self.config.data.get("seed") or 2026))
            shuffle = bool(self.config.data.get("shuffle", True))
            self.curriculum_sampler = CurriculumIndexSampler(
                tiers=tiers,
                chunk_size=int(self.config.data.train_batch_size),
                phases=phases,
                shuffle=shuffle,
                seed=seed,
            )
            gen_batch_size = int(self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size)
            # num_workers=0 guarantees zero prefetch lag across curriculum phase boundaries (e.g. Step 25 -> 26).
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_size=gen_batch_size,
                num_workers=0,
                drop_last=True,
                collate_fn=collate_fn,
                sampler=self.curriculum_sampler,
            )
            self.train_dataloader_it = None
            tier_counts = {k: len(v) for k, v in sorted(self.curriculum_sampler._batch_sampler.indices_by_tier.items())}
            logger.info(
                "Enabled 3-phase CurriculumIndexSampler (shuffle=%s, seed=%d, gen_batch_size=%d, tiers=%s, phases=%s)",
                shuffle,
                seed,
                gen_batch_size,
                tier_counts,
                [(p.name, p.max_step, p.weights) for p in phases],
            )

        def _apply_lr_schedule_steps(self) -> None:
            """Let the LR schedule span `trainer.lr_schedule_steps` while training stops at `total_training_steps`.

            veRL sizes the scheduler from `total_training_steps`; the reported run used a 120-step cosine and was
            stopped at step 90, so the recipe sets lr_schedule_steps=120 and total_training_steps=90.
            """
            schedule_steps = self.config.trainer.get("lr_schedule_steps")
            if not schedule_steps:
                return
            if int(schedule_steps) < self.total_training_steps:
                raise ValueError(f"trainer.lr_schedule_steps={schedule_steps} < total_training_steps={self.total_training_steps}")
            optim_steps = int(schedule_steps) * self.parameter_sync_step  # scheduler steps once per optimizer update
            with open_dict(self.config):
                self.config.actor_rollout_ref.actor.optim.total_training_steps = optim_steps
            logger.info("LR schedule spans %d steps; training stops at step %d.", int(schedule_steps), self.total_training_steps)

        def on_step_begin(self) -> None:
            super().on_step_begin()
            if self.curriculum_sampler is not None:
                self.curriculum_sampler.set_step(self.global_steps)
                phase_idx, phase = self.curriculum_sampler.active_phase()
                if phase_idx != self._last_logged_phase:
                    self._last_logged_phase = phase_idx
                    logger.info(
                        "[Curriculum] Step %d -> active phase %d (%s, max_step=%s, weights=%s)",
                        self.global_steps,
                        phase_idx,
                        phase.name,
                        phase.max_step,
                        phase.weights,
                    )

        def prepare_step(self) -> dict:
            if (
                isinstance(self.replay_buffer, SmartSyncReplayBuffer)
                and self.replay_buffer.filter_groups_metric is not None
                and not self.config.skip.rollout_tq.enable
            ):
                n_init = self.replay_buffer.recommended_initial_prompts(self.config.data.train_batch_size)
                self._add_prompts_to_generate(n_init)
                return {"training/filter_groups/initial_dispatched": float(n_init)}
            return super().prepare_step()

        def _compute_metrics(self, batch: KVBatchMeta, metrics: dict, timing_raw: dict, global_steps: int, epoch: int):
            super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
            if self.curriculum_sampler is not None:
                phase_idx, _ = self.curriculum_sampler.active_phase(global_steps)
                metrics["dapo/curriculum_phase"] = float(phase_idx)

        def _save_checkpoint(self) -> None:
            super()._save_checkpoint()
            local_global_step_folder = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            state: dict[str, Any] = {}
            if self.curriculum_sampler is not None:
                state["curriculum_sampler"] = self.curriculum_sampler.state_dict()
            if isinstance(self.replay_buffer, SmartSyncReplayBuffer):
                state["replay_buffer"] = self.replay_buffer.state_dict()
            if state:
                local_global_step_folder.mkdir(parents=True, exist_ok=True)
                (local_global_step_folder / "curriculum_state.json").write_text(
                    json.dumps(state, indent=2), encoding="utf-8"
                )

        def _load_checkpoint(self) -> None:
            super()._load_checkpoint()
            if self.global_steps <= 0:
                return
            ckpt_folder = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            if self.config.trainer.resume_mode == "resume_path" and self.config.trainer.resume_from_path:
                ckpt_folder = Path(self.config.trainer.resume_from_path)
            state_path = ckpt_folder / "curriculum_state.json"
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if self.curriculum_sampler is not None and "curriculum_sampler" in state:
                    self.curriculum_sampler.load_state_dict(state["curriculum_sampler"])
                    self.curriculum_sampler.set_step(self.global_steps + 1)
                    self.train_dataloader_it = None
                if isinstance(self.replay_buffer, SmartSyncReplayBuffer) and "replay_buffer" in state:
                    self.replay_buffer.load_state_dict(state["replay_buffer"])
                logger.info("Restored curriculum & replay-buffer state from %s", state_path)
            elif self.curriculum_sampler is not None:
                self.curriculum_sampler.set_step(self.global_steps + 1)

    @ray.remote
    class CurriculumTaskRunnerV1:
        """V1 Ray TaskRunner using `CurriculumPPOTrainerSync` for `trainer_mode=sync`."""

        def __init__(self) -> None:
            self.config = None
            self.trainer = None
            self.agent_loop_manager = None

        def init_agent_loop_manager(self) -> None:
            from verl.trainer.ppo.v1 import AgentLoopManagerTQ

            manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
            if manager_class_fqn:
                agent_loop_manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
            else:
                agent_loop_manager_cls = AgentLoopManagerTQ

            self.agent_loop_manager = agent_loop_manager_cls.create(
                config=self.config,
                llm_client=self.trainer.get_llm_client(),
                teacher_client=self.trainer.get_teacher_client(),
                reward_loop_worker_handles=self.trainer.get_reward_handles(),
            )

        def run(self, config: DictConfig) -> None:
            configure_verl_logging()
            import transfer_queue as tq

            if config.trainer.v1.trainer_mode == "sync":
                trainer_cls = CurriculumPPOTrainerSync
            else:
                trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)

            config.transfer_queue.enable = True
            configure_v1_bypass_mode(config)
            pprint(OmegaConf.to_container(config, resolve=True))
            OmegaConf.resolve(config)
            self.config = config

            tq.init(config.transfer_queue)
            succeeded = False
            try:
                self.trainer = trainer_cls(config=config)
                self.trainer.init()
                self.init_agent_loop_manager()
                self.trainer.fit(self.agent_loop_manager)
                succeeded = True
            finally:
                try:
                    tracking = getattr(self.trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


def _read_file(path: str) -> str:
    return Path(path).expanduser().read_text(encoding="utf-8")


if _HAS_VERL_V1:
    OmegaConf.register_new_resolver("read_file", _read_file, replace=True)

    @hydra.main(config_path=None, config_name="k2_horizon_3p7b_lora64", version_base=None)
    def main(config: DictConfig) -> None:  # pragma: no cover
        # Resolve on the driver so file paths are read relative to the launch directory, not Ray workers' cwd.
        OmegaConf.resolve(config)
        auto_set_device(config)
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )
        run_ppo(config, task_runner_class=CurriculumTaskRunnerV1)

else:

    def main(config: Any = None) -> None:  # pragma: no cover
        raise RuntimeError("verl>=0.9.1 with V1 trainer is required to run verl_dapo_trainer.py")


if __name__ == "__main__":  # pragma: no cover
    main()
