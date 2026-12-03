"""Tiered curriculum sampling for the veRL trainer.

Phases come from `trainer.v1.sampler.sampler_kwargs.curriculum` in the training config: each phase gives
per-tier sampling weights until `max_step`. Pure Python (no GPU or veRL import), so it is unit-tested on CPU.
DAPO group filtering itself is verl's native `algorithm.filter_groups`.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CurriculumPhase:
    """One curriculum phase active while `current_step <= max_step` (inclusive, or `None` for final phase)."""

    name: str
    max_step: int | None
    weights: dict[str, float]


def parse_curriculum_phases(spec: Sequence[dict[str, Any]] | None) -> tuple[CurriculumPhase, ...]:
    """Parse the `phases` list of a curriculum YAML (plain dicts or OmegaConf)."""
    if not spec:
        raise ValueError("Curriculum is enabled but has no `phases`; set trainer.v1.sampler.sampler_kwargs.curriculum.phases.")
    phases: list[CurriculumPhase] = []
    for idx, raw in enumerate(spec):
        name = str(raw.get("name") or f"phase{idx + 1}")
        max_step_raw = raw.get("max_step")
        max_step = int(max_step_raw) if max_step_raw is not None else None
        weights = {str(k): float(v) for k, v in dict(raw.get("weights") or {}).items() if float(v) > 0.0}
        if not weights:
            raise ValueError(f"Curriculum phase {name!r} has empty positive weights")
        phases.append(CurriculumPhase(name=name, max_step=max_step, weights=weights))
    return tuple(phases)


def allocate_tier_counts(batch_size: int, weights: dict[str, float], available_tiers: set[str]) -> dict[str, int]:
    """Apportion `batch_size` slots across `available_tiers` via largest-remainder rounding."""
    active = {k: max(0.0, float(v)) for k, v in weights.items() if k in available_tiers and float(v) > 0.0}
    total_w = sum(active.values())
    if total_w <= 0.0:
        # Fallback: uniform across all available tiers
        active = {k: 1.0 for k in sorted(available_tiers)}
        total_w = float(len(active))
    exact = {k: (batch_size * w / total_w) for k, w in active.items()}
    counts = {k: int(math.floor(v)) for k, v in exact.items()}
    rem = batch_size - sum(counts.values())
    if rem > 0:
        order = sorted(exact.keys(), key=lambda k: (exact[k] - counts[k], active[k], k), reverse=True)
        for k in order[:rem]:
            counts[k] += 1
    return {k: c for k, c in counts.items() if c > 0}


class CurriculumBatchSampler:
    """Stateful shuffled curriculum batch sampler compatible with `torch.utils.data.DataLoader`.

    Guarantees `shuffle=True` inside every curriculum phase (reshuffling per-tier pools when
    cycled) while respecting Easy -> Easy+Med -> Easy+Med+Hard phase transitions driven by
    `set_step(global_step)`. Works cleanly with DAPO dynamic sampling: multiple generation
    batches drawn within the same optimizer step come from the same active phase without
    repeating prompts until a tier pool wraps.
    """

    def __init__(
        self,
        tiers: Sequence[str],
        batch_size: int,
        phases: Sequence[CurriculumPhase],
        *,
        shuffle: bool = True,
        seed: int = 2026,
        num_batches_per_epoch: int | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.batch_size = int(batch_size)
        self.phases = tuple(phases)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._step = 1
        self._draw_count = 0

        self.indices_by_tier: dict[str, list[int]] = defaultdict(list)
        for idx, tier in enumerate(tiers):
            self.indices_by_tier[str(tier or "unknown")].append(idx)
        if not self.indices_by_tier:
            raise ValueError("CurriculumBatchSampler received empty dataset tiers")
        self.available_tiers = set(self.indices_by_tier.keys())

        self._pools: dict[str, list[int]] = {}
        self._ptrs: dict[str, int] = {}
        self._cycles: dict[str, int] = {}
        for t in sorted(self.indices_by_tier):
            self._cycles[t] = 0
            self._refill_tier(t)

        self._num_batches = (
            int(num_batches_per_epoch)
            if num_batches_per_epoch is not None
            else max(1, len(tiers) // self.batch_size)
        )

    def _refill_tier(self, tier: str) -> None:
        pool = list(self.indices_by_tier[tier])
        if self.shuffle:
            cycle = self._cycles[tier]
            rng = random.Random(f"{self.seed}:{tier}:{cycle}")
            rng.shuffle(pool)
        self._pools[tier] = pool
        self._ptrs[tier] = 0
        self._cycles[tier] += 1

    def _take_from_tier(self, tier: str, k: int) -> list[int]:
        out: list[int] = []
        while len(out) < k:
            pool = self._pools[tier]
            ptr = self._ptrs[tier]
            if ptr >= len(pool):
                self._refill_tier(tier)
                pool = self._pools[tier]
                ptr = 0
            take = min(k - len(out), len(pool) - ptr)
            out.extend(pool[ptr : ptr + take])
            self._ptrs[tier] = ptr + take
        return out

    def set_step(self, step: int) -> None:
        """Update active 1-indexed optimizer step (call before drawing generation batches for `step`)."""
        self._step = max(1, int(step))

    def active_phase(self, step: int | None = None) -> tuple[int, CurriculumPhase]:
        """Return `(1-indexed phase_num, CurriculumPhase)` active at `step`."""
        s = self._step if step is None else max(1, int(step))
        for idx, ph in enumerate(self.phases, start=1):
            if ph.max_step is None or s <= ph.max_step:
                return idx, ph
        return len(self.phases), self.phases[-1]

    def sample_batch(self) -> list[int]:
        """Draw one shuffled batch of `self.batch_size` dataset indices from the active curriculum phase."""
        _, phase = self.active_phase()
        counts = allocate_tier_counts(self.batch_size, phase.weights, self.available_tiers)
        batch: list[int] = []
        for tier in sorted(counts):
            batch.extend(self._take_from_tier(tier, counts[tier]))
        if self.shuffle:
            random.Random(f"{self.seed}:batch:{self._draw_count}").shuffle(batch)
        self._draw_count += 1
        return batch

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self._num_batches):
            yield self.sample_batch()

    def __len__(self) -> int:
        return self._num_batches

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self._step,
            "draw_count": self._draw_count,
            "ptrs": dict(self._ptrs),
            "cycles": dict(self._cycles),
            "pools": {k: list(v) for k, v in self._pools.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._step = int(state.get("step", 1))
        self._draw_count = int(state.get("draw_count", 0))
        if "ptrs" in state:
            self._ptrs = {str(k): int(v) for k, v in state["ptrs"].items()}
        if "cycles" in state:
            self._cycles = {str(k): int(v) for k, v in state["cycles"].items()}
        if "pools" in state:
            self._pools = {str(k): [int(i) for i in v] for k, v in state["pools"].items()}


try:
    from torch.utils.data import Sampler as _TorchSampler
except Exception:  # pragma: no cover - environments without torch

    class _TorchSampler:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass


class CurriculumIndexSampler(_TorchSampler):
    """Single-index `torch.utils.data.Sampler` backed by `CurriculumBatchSampler`.

    Designed for veRL 0.9.1 V1 streaming DAPO (`gen_batch_size=1`): buffers one shuffled
    `chunk_size` batch from the active curriculum phase so every `chunk_size` prompts hit
    exact phase tier proportions, and flushes immediately when `set_step()` crosses into a
    new curriculum phase.
    """

    def __init__(
        self,
        tiers: Sequence[str],
        chunk_size: int,
        phases: Sequence[CurriculumPhase],
        *,
        shuffle: bool = True,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self._n_items = len(tiers)
        self._batch_sampler = CurriculumBatchSampler(
            tiers=tiers,
            batch_size=max(1, int(chunk_size)),
            phases=phases,
            shuffle=shuffle,
            seed=seed,
        )
        self._pending: list[int] = []
        self._pending_phase: int | None = None

    def set_step(self, step: int) -> None:
        self._batch_sampler.set_step(step)
        phase_idx, _ = self._batch_sampler.active_phase()
        if self._pending_phase is not None and self._pending_phase != phase_idx:
            # Drop buffered indices from the previous phase so phase transitions take effect immediately.
            self._pending.clear()
            self._pending_phase = phase_idx

    def active_phase(self, step: int | None = None) -> tuple[int, CurriculumPhase]:
        return self._batch_sampler.active_phase(step)

    def next_index(self) -> int:
        phase_idx, _ = self._batch_sampler.active_phase()
        if not self._pending or self._pending_phase != phase_idx:
            self._pending = self._batch_sampler.sample_batch()
            self._pending_phase = phase_idx
        return self._pending.pop(0)

    def __iter__(self) -> Iterator[int]:
        for _ in range(self._n_items):
            yield self.next_index()

    def __len__(self) -> int:
        return self._n_items

    def state_dict(self) -> dict[str, Any]:
        return {
            "batch_sampler": self._batch_sampler.state_dict(),
            "pending": list(self._pending),
            "pending_phase": self._pending_phase,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "batch_sampler" in state:
            self._batch_sampler.load_state_dict(state["batch_sampler"])
        self._pending = [int(i) for i in state.get("pending", [])]
        pp = state.get("pending_phase")
        self._pending_phase = int(pp) if pp is not None else None
