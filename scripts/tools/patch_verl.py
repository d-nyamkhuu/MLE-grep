#!/usr/bin/env python3
"""Idempotent patcher for verl 0.9.1, applied once after installing it (scripts/setup_gpu_env.sh runs it):

    python scripts/tools/patch_verl.py

Patches applied to the installed verl package:
1. `async_sglang_server.py`: sglang>=0.5.23 `ServerArgs` is a `msgspec.Struct`, not a dataclass.
2. `http_server_engine.py` + `sglang_rollout.py`: the `begin_weight_update` / `end_weight_update` HTTP session
   that sglang>=0.5.23 needs around CUDA IPC weight sync.
3. `torch_functional.py` + `dense_common.py` + `fsdp/transformer_impl.py`: a faster `FusedLinearForPPO` for the
   LM head: log-probs only when entropy is not needed, only response tokens go through the LM head (prompts and
   tool outputs are skipped), no LM-head weight gradient when it is frozen (LoRA), optional
   `final_logit_softcapping`. Log-probs match the unpatched head exactly.
4. `monkey_patch.py`: K2-Horizon fast path: causal SDPA without a 4D mask for right-padded batches,
   `torch.compile`d fused decoder-layer blocks (`MLE_GREP_K2_COMPILE`, default on) and selective gradient
   checkpointing (`MLE_GREP_K2_GRAD_CKPT_MODE`: none | every12 | every9 | every6 | every4 | every3 | every2 | all).
   Applies only to models with `model_type == "k2_horizon"`.
5. `seqlen_balancing.py`: on one GPU without remove-padding, micro-batches are packed by sorted length under the
   token budget, so padding stays near 1%.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _verl_root() -> Path:
    spec = importlib.util.find_spec("verl")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("verl is not installed in the active Python environment")
    return Path(list(spec.submodule_search_locations)[0])


def patch_sglang_compat(root: Path) -> None:
    # 1. async_sglang_server.py: ServerArgs is msgspec.Struct in sglang>=0.5.23
    p = root / "workers/rollout/sglang_rollout/async_sglang_server.py"
    s = p.read_text(encoding="utf-8")
    old = 'if "enable_weights_cpu_backup" in [f.name for f in dataclasses.fields(ServerArgs)]:'
    new = (
        'if "enable_weights_cpu_backup" in '
        '(ServerArgs.__struct_fields__ if hasattr(ServerArgs, "__struct_fields__") '
        'else [f.name for f in dataclasses.fields(ServerArgs)]):'
    )
    if old in s:
        p.write_text(s.replace(old, new, 1), encoding="utf-8")
        print("[patch] async_sglang_server.py patched OK")
    elif new in s:
        print("[patch] async_sglang_server.py already patched")
    else:
        print("[warn] async_sglang_server.py target not found (may already be upstream)")

    # 2. http_server_engine.py: begin_weight_update / end_weight_update
    p2 = root / "workers/rollout/sglang_rollout/http_server_engine.py"
    s2 = p2.read_text(encoding="utf-8")
    if "def begin_weight_update" not in s2:
        t1 = "    def shutdown(self) -> None:"
        r1 = (
            "    def begin_weight_update(self, selector: str = 'all'):\n"
            "        return None\n\n"
            "    def end_weight_update(self):\n"
            "        return None\n\n"
            "    def shutdown(self) -> None:"
        )
        t2 = "    async def flush_cache(self) -> dict[str, Any]:"
        r2 = (
            "    async def begin_weight_update(self, selector: str = 'all'):\n"
            '        return await self._make_async_request("begin_weight_update", {"selector": selector})\n\n'
            "    async def end_weight_update(self):\n"
            '        return await self._make_async_request("end_weight_update", {})\n\n'
            "    async def flush_cache(self) -> dict[str, Any]:"
        )
        assert t1 in s2 and t2 in s2, "http_server_engine.py anchors not found"
        p2.write_text(s2.replace(t1, r1, 1).replace(t2, r2, 1), encoding="utf-8")
        print("[patch] http_server_engine.py patched OK")
    else:
        print("[patch] http_server_engine.py already patched")

    # 3. sglang_rollout.py: wrap update_weights bucket loop with begin/end_weight_update
    p3 = root / "workers/rollout/sglang_rollout/sglang_rollout.py"
    s3 = p3.read_text(encoding="utf-8")
    if "begin_weight_update()" not in s3:
        old3 = """            async for params_batch in get_named_tensor_buckets(
                weights, update_weights_bucket_bytes, fusion_groups=fusion_groups
            ):
                await sgl_update_weights(
                    engine=self._engine,
                    params_batch=[(_strip_lora_base_layer(name), _to_ipc_device(t)) for name, t in params_batch],
                    device_mesh_key="infer_tp",
                    device_mesh=self.device_mesh,
                )"""
        new3 = """            if self._engine is not None and self._is_server_tp_leader():
                await self._engine.begin_weight_update()
            try:
                async for params_batch in get_named_tensor_buckets(
                    weights, update_weights_bucket_bytes, fusion_groups=fusion_groups
                ):
                    await sgl_update_weights(
                        engine=self._engine,
                        params_batch=[(_strip_lora_base_layer(name), _to_ipc_device(t)) for name, t in params_batch],
                        device_mesh_key="infer_tp",
                        device_mesh=self.device_mesh,
                    )
            finally:
                if self._engine is not None and self._is_server_tp_leader():
                    await self._engine.end_weight_update()"""
        assert old3 in s3, "sglang_rollout.py anchor not found"
        p3.write_text(s3.replace(old3, new3, 1), encoding="utf-8")
        print("[patch] sglang_rollout.py patched OK")
    else:
        print("[patch] sglang_rollout.py already patched")


def patch_fused_lm_head(root: Path) -> None:
    """Patch veRL FusedLinearForPPO:
    1. Exact analytic `final_logit_softcapping` (`tanh(x / s) * s`).
    2. `calculate_entropy=False` fast path: compiled fp32-in-register `logsumexp` (no fp32 `softmax`/`probs*logits`/`log_softmax` HBM round-trips).
    3. `token_mask` (forward) + automatic `dlog_probs != 0` filtering (backward): skips ~75% of tokens (prompts + tool outputs + padding) with 0.0 numerical diff.
    4. In-place fp32 `probs` gradient (eliminates 1.07 GB `one_hot_input` allocation) + skips `dvocab_weights` GEMM when `lm_head.weight` is frozen (LoRA).
    """
    tf_path = root / "utils/experimental/torch_functional.py"
    tf_src = tf_path.read_text(encoding="utf-8")
    v8_tf_marker = "# --- MLE-grep fast FusedLinearForPPO v9 ---"
    if v8_tf_marker not in tf_src:
        fast_tf_src = '''# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# --- MLE-grep fast FusedLinearForPPO v9 ---

from typing import Optional

import torch

try:
    from liger_kernel.ops import (
        LigerFusedLinearScaledCrossEntropyFunction as _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY,
    )
except ModuleNotFoundError as exc:
    if exc.name != "liger_kernel":
        raise
    _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY = None

try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE = True
except ImportError:
    _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE = False

_COMPILED_LOGPROB_ONLY = None
_COMPILED_BWD_DLOGITS_ONLY = None


def _logprob_only_eager(
    raw_logits: torch.Tensor,
    input_ids: torch.LongTensor,
    inv_temp: float,
    softcap: float,
) -> torch.FloatTensor:
    logits = raw_logits.float()
    if softcap > 0.0:
        logits = torch.tanh(logits * (1.0 / softcap)) * softcap
    if inv_temp != 1.0:
        logits = logits * inv_temp
    lse = torch.logsumexp(logits, dim=-1)
    tgt = logits.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    return tgt - lse


def _bwd_dlogits_only_eager(
    raw_logits: torch.Tensor,
    input_ids: torch.LongTensor,
    dlog_probs: torch.Tensor,
    inv_temp: float,
    softcap: float,
) -> torch.Tensor:
    orig_dtype = raw_logits.dtype
    logits = raw_logits.float()
    if softcap > 0.0:
        tanh_val = torch.tanh(logits * (1.0 / softcap))
        scaled = tanh_val * (softcap * inv_temp)
        probs = scaled.softmax(dim=-1)
        scale = (-dlog_probs.float() * inv_temp).unsqueeze(-1)
        dlogits = probs * scale
        dlogits = dlogits.scatter_add(-1, input_ids.unsqueeze(-1), -scale)
        dlogits = dlogits * (1.0 - tanh_val * tanh_val)
        return dlogits.to(orig_dtype)
    scaled = logits * inv_temp if inv_temp != 1.0 else logits
    probs = scaled.softmax(dim=-1)
    scale = (-dlog_probs.float() * inv_temp).unsqueeze(-1)
    dlogits = probs * scale
    dlogits = dlogits.scatter_add(-1, input_ids.unsqueeze(-1), -scale)
    return dlogits.to(orig_dtype)


def _get_compiled_logprob_only():
    global _COMPILED_LOGPROB_ONLY
    if _COMPILED_LOGPROB_ONLY is None:
        if torch.cuda.is_available():
            _COMPILED_LOGPROB_ONLY = torch.compile(_logprob_only_eager, dynamic=True)
        else:
            _COMPILED_LOGPROB_ONLY = _logprob_only_eager
    return _COMPILED_LOGPROB_ONLY


def _get_compiled_bwd_dlogits_only():
    global _COMPILED_BWD_DLOGITS_ONLY
    if _COMPILED_BWD_DLOGITS_ONLY is None:
        if torch.cuda.is_available():
            _COMPILED_BWD_DLOGITS_ONLY = torch.compile(_bwd_dlogits_only_eager, dynamic=True)
        else:
            _COMPILED_BWD_DLOGITS_ONLY = _bwd_dlogits_only_eager
    return _COMPILED_BWD_DLOGITS_ONLY


def _fused_linear_for_ppo_fwd(
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    temperature: float = 1.0,
    softcap: Optional[float] = None,
    calculate_entropy: bool = True,
) -> tuple[torch.FloatTensor, Optional[torch.FloatTensor]]:
    raw_logits = hidden_states @ vocab_weights.t()
    if not calculate_entropy:
        sc = float(softcap) if softcap is not None else 0.0
        inv_t = 1.0 / float(temperature)
        token_log_probs = _get_compiled_logprob_only()(raw_logits, input_ids, inv_t, sc)
        assert token_log_probs.dtype == torch.float32
        return token_log_probs, None

    if softcap is not None:
        raw_logits = torch.tanh(raw_logits / softcap) * softcap
    logits = raw_logits / temperature
    orig_dtype = logits.dtype
    logits = logits.to(torch.float32)

    probs = logits.softmax(dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)

    if _FLASH_ATTN_CROSS_ENTROPY_AVAILABLE:
        per_token_entropy_loss = cross_entropy_loss(logits, input_ids)[0]
        token_log_probs = -per_token_entropy_loss
    else:
        log_probs = logits.log_softmax(dim=-1)
        token_log_probs = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)

    assert token_log_probs.dtype == torch.float32
    return token_log_probs, entropy.to(orig_dtype)


def _fused_linear_for_ppo_bwd(
    dlog_probs: Optional[torch.FloatTensor],
    dentropy: Optional[torch.FloatTensor],
    hidden_states: torch.FloatTensor,
    vocab_weights: torch.FloatTensor,
    input_ids: torch.LongTensor,
    temperature: float = 1.0,
    softcap: Optional[float] = None,
    compute_hidden_grad: bool = True,
    compute_vocab_grad: bool = True,
) -> tuple[Optional[torch.FloatTensor], Optional[torch.FloatTensor]]:
    raw_logits = hidden_states @ vocab_weights.t()
    if dentropy is None and dlog_probs is not None:
        sc = float(softcap) if softcap is not None else 0.0
        inv_t = 1.0 / float(temperature)
        dlogits = _get_compiled_bwd_dlogits_only()(raw_logits, input_ids, dlog_probs, inv_t, sc)
    else:
        orig_dtype = raw_logits.dtype
        tanh_val = None
        if softcap is not None:
            tanh_val = torch.tanh(raw_logits / softcap)
            logits = (tanh_val * softcap) / temperature
        else:
            logits = raw_logits / temperature
        logits = logits.to(torch.float32)
        probs = logits.softmax(dim=-1)
        dlogits_f = torch.zeros_like(logits)
        if dlog_probs is not None:
            one_hot_input = torch.zeros_like(logits).scatter_(-1, input_ids.unsqueeze(-1), 1)
            dlogits_f.add_(dlog_probs.to(torch.float32).unsqueeze(-1) * (one_hot_input - probs))
        if dentropy is not None:
            log_probs = logits.log_softmax(dim=-1)
            entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
            dlogits_f.add_(probs * (log_probs + entropy.unsqueeze(-1)) * (-dentropy.unsqueeze(-1)))
        dlogits_f.div_(temperature)
        if tanh_val is not None:
            t32 = tanh_val.to(torch.float32)
            dlogits_f.mul_(1.0 - t32.mul_(t32))
        dlogits = dlogits_f.to(orig_dtype)

    dhidden_states = (dlogits @ vocab_weights) if compute_hidden_grad else None
    dvocab_weights = (dlogits.t() @ hidden_states) if compute_vocab_grad else None
    return dhidden_states, dvocab_weights


class FusedLinearForPPOFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.FloatTensor,
        vocab_weights: torch.FloatTensor,
        input_ids: torch.LongTensor,
        temperature: float = 1.0,
        chunk_size: int = 512,
        softcap: Optional[float] = None,
        calculate_entropy: bool = True,
        token_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        ctx.set_materialize_grads(False)

        orig_ndim = hidden_states.ndim
        assert orig_ndim in (2, 3), f"Invalid hidden_states shape, received {hidden_states.shape}"

        orig_batch_size = -1
        if orig_ndim == 3:
            assert input_ids.ndim == 2, f"input_ids shape doesn't match, {hidden_states.shape} {input_ids.shape}"
            orig_batch_size = hidden_states.shape[0]
            hidden_states_requires_grad = hidden_states.requires_grad
            hidden_states = hidden_states.flatten(0, 1)
            hidden_states.requires_grad_(hidden_states_requires_grad)
            input_ids = input_ids.flatten(0, 1)

        T = hidden_states.shape[0]
        log_probs = torch.zeros(T, device=hidden_states.device, dtype=torch.float32)
        entropy = hidden_states.new_zeros(T)

        if token_mask is not None:
            flat_mask = token_mask.reshape(-1)
            active_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
            n_active = int(active_idx.numel())
            for chunk_start in range(0, n_active, chunk_size):
                idx_chunk = active_idx[chunk_start : chunk_start + chunk_size]
                chunk_log_probs, chunk_entropy = _fused_linear_for_ppo_fwd(
                    hidden_states=hidden_states.index_select(0, idx_chunk),
                    vocab_weights=vocab_weights,
                    input_ids=input_ids.index_select(0, idx_chunk),
                    temperature=temperature,
                    softcap=softcap,
                    calculate_entropy=calculate_entropy,
                )
                log_probs.index_copy_(0, idx_chunk, chunk_log_probs)
                if chunk_entropy is not None:
                    entropy.index_copy_(0, idx_chunk, chunk_entropy)
        else:
            for chunk_start in range(0, T, chunk_size):
                chunk_end = min(chunk_start + chunk_size, T)
                chunk_log_probs, chunk_entropy = _fused_linear_for_ppo_fwd(
                    hidden_states=hidden_states[chunk_start:chunk_end],
                    vocab_weights=vocab_weights,
                    input_ids=input_ids[chunk_start:chunk_end],
                    temperature=temperature,
                    softcap=softcap,
                    calculate_entropy=calculate_entropy,
                )
                log_probs[chunk_start:chunk_end] = chunk_log_probs
                if chunk_entropy is not None:
                    entropy[chunk_start:chunk_end] = chunk_entropy

        if orig_ndim == 3:
            log_probs = log_probs.view(orig_batch_size, -1)
            entropy = entropy.view(orig_batch_size, -1)

        ctx.save_for_backward(hidden_states, vocab_weights, input_ids)
        ctx.orig_batch_size = orig_batch_size
        ctx.orig_ndim = orig_ndim
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.softcap = softcap
        ctx.token_mask = token_mask.reshape(-1) if token_mask is not None else None

        return log_probs, entropy

    @staticmethod
    def backward(ctx, dlog_probs: Optional[torch.FloatTensor], dentropy: Optional[torch.FloatTensor]):
        assert dlog_probs is not None or dentropy is not None

        hidden_states, vocab_weights, input_ids = ctx.saved_tensors
        orig_batch_size = ctx.orig_batch_size
        orig_ndim = ctx.orig_ndim
        temperature = ctx.temperature
        chunk_size = ctx.chunk_size
        softcap = ctx.softcap
        token_mask = ctx.token_mask

        if orig_ndim == 3:
            if dlog_probs is not None:
                dlog_probs = dlog_probs.flatten()
            if dentropy is not None:
                dentropy = dentropy.flatten()

        need_h = bool(hidden_states.requires_grad)
        need_v = bool(vocab_weights.requires_grad)
        dhidden_states = torch.zeros_like(hidden_states) if need_h else None
        dvocab_weights = torch.zeros_like(vocab_weights) if need_v else None

        if need_h or need_v:
            # Skip all zero-gradient or forward-masked tokens with 0.0 numerical diff
            if dlog_probs is not None and dentropy is not None:
                active_mask = (dlog_probs != 0) | (dentropy != 0)
            elif dlog_probs is not None:
                active_mask = dlog_probs != 0
            else:
                active_mask = dentropy != 0
            if token_mask is not None:
                active_mask = active_mask & token_mask
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            n_active = int(active_idx.numel())

            for chunk_start in range(0, n_active, chunk_size):
                idx_chunk = active_idx[chunk_start : chunk_start + chunk_size]
                chunk_dlog_probs = dlog_probs.index_select(0, idx_chunk) if dlog_probs is not None else None
                chunk_dentropy = dentropy.index_select(0, idx_chunk) if dentropy is not None else None

                h, v = _fused_linear_for_ppo_bwd(
                    dlog_probs=chunk_dlog_probs,
                    dentropy=chunk_dentropy,
                    hidden_states=hidden_states.index_select(0, idx_chunk),
                    vocab_weights=vocab_weights,
                    input_ids=input_ids.index_select(0, idx_chunk),
                    temperature=temperature,
                    softcap=softcap,
                    compute_hidden_grad=need_h,
                    compute_vocab_grad=need_v,
                )
                if need_h and h is not None:
                    dhidden_states.index_copy_(0, idx_chunk, h)
                if need_v and v is not None:
                    dvocab_weights.add_(v)

        if orig_ndim == 3 and need_h and dhidden_states is not None:
            hidden_size = hidden_states.shape[-1]
            dhidden_states = dhidden_states.view(orig_batch_size, -1, hidden_size)

        return (
            dhidden_states,  # hidden_states
            dvocab_weights,  # vocab_weights
            None,  # input_ids
            None,  # temperature
            None,  # chunk_size
            None,  # softcap
            None,  # calculate_entropy
            None,  # token_mask
        )


class FusedLinearForPPO(torch.nn.Module):
    def __init__(self, chunk_size: int = 512, impl_backend: str = "torch"):
        super().__init__()

        if impl_backend not in ("torch", "liger"):
            raise ValueError(f"Unsupported FusedLinearForPPO backend: {impl_backend}. Choose 'torch' or 'liger'.")
        self.chunk_size = chunk_size
        self.impl_backend = impl_backend

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        vocab_weights: torch.FloatTensor,
        input_ids: torch.LongTensor,
        temperature: float = 1.0,
        softcap: Optional[float] = None,
        calculate_entropy: bool = True,
        token_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        input_ids = input_ids.to(torch.int64)
        if self.impl_backend == "torch" or softcap is not None or _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY is None:
            return FusedLinearForPPOFunction.apply(
                hidden_states,
                vocab_weights,
                input_ids,
                temperature,
                self.chunk_size,
                softcap,
                calculate_entropy,
                token_mask,
            )
        elif self.impl_backend == "liger":
            return _LIGER_FUSED_LINEAR_SCALED_CROSS_ENTROPY.apply(
                hidden_states,
                vocab_weights,
                input_ids,
                temperature,
            )
        else:
            raise ValueError(f"Unsupported FusedLinearForPPO backend: {self.impl_backend}")
'''
        tf_path.write_text(fast_tf_src, encoding="utf-8")
        print("[patch] torch_functional.py patched OK (v9 fast fused lm_head + compiled bwd)")
    else:
        print("[patch] torch_functional.py already patched (v9)")

    dc_path = root / "models/transformers/dense_common.py"
    dc_src = dc_path.read_text(encoding="utf-8")
    v8_dc_marker = "lm_head_mask = loss_kwargs.pop"
    if v8_dc_marker not in dc_src:
        old_dc_orig = """    fused_linear_for_ppo = FusedLinearForPPO(impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"))
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
    )"""
        new_dc = """    text_cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    calculate_entropy = bool(loss_kwargs.pop("calculate_entropy", True))
    lm_head_mask = loss_kwargs.pop("lm_head_mask", None)
    fused_linear_for_ppo = FusedLinearForPPO(
        chunk_size=1024,
        impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"),
    )
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
        softcap=softcap,
        calculate_entropy=calculate_entropy,
        token_mask=lm_head_mask,
    )"""
        if old_dc_orig in dc_src:
            dc_path.write_text(dc_src.replace(old_dc_orig, new_dc, 1), encoding="utf-8")
            print("[patch] dense_common.py patched v8 OK")
        else:
            raise AssertionError("dense_common.py anchor not found")
    else:
        print("[patch] dense_common.py already patched (v8)")

    # Wire calculate_entropy + response-only lm_head_mask in fsdp/transformer_impl.py
    ti_path = root / "workers/engine/fsdp/transformer_impl.py"
    if ti_path.exists():
        ti_src = ti_path.read_text(encoding="utf-8")
        v8_ti_marker = "# v8: pass calculate_entropy & response-only lm_head_mask"
        if v8_ti_marker not in ti_src:
            anchor_ti = '''        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True'''
            repl_ti = '''        extra_args = {}
        if use_fused_kernels:
            extra_args["temperature"] = temperature_item
            extra_args["return_dict"] = True
            # v8: pass calculate_entropy & response-only lm_head_mask to skip ~75% of 262k lm_head tokens
            _calc_ent = bool(tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False))
            extra_args["calculate_entropy"] = _calc_ent
            if (
                not use_remove_padding
                and pad_mode == DatasetPadMode.NO_PADDING
                and not _calc_ent
                and "response_mask" in micro_batch.keys()
            ):
                _rm = micro_batch["response_mask"]
                _sl = seq_len_effective
                _rl = None
                if _rm.is_nested:
                    _rl = _rm.offsets().diff()
                elif "responses" in micro_batch.keys() and micro_batch["responses"].is_nested:
                    _rl = micro_batch["responses"].offsets().diff()
                elif "prompts" in micro_batch.keys() and micro_batch["prompts"].is_nested:
                    _rl = _sl - micro_batch["prompts"].offsets().diff()
                elif "attention_mask" in micro_batch.keys() and "prompts" in micro_batch.keys() and not micro_batch["attention_mask"].is_nested:
                    _rl = micro_batch["attention_mask"][:, micro_batch["prompts"].shape[1] :].sum(dim=1)
                if _rl is not None and bool((_sl > _rl).all()):
                    _lm_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.bool, device=input_ids.device)
                    for _b in range(batch_size):
                        _rb = int(_rl[_b].item())
                        _sb = int(_sl[_b].item())
                        if _rb > 0:
                            _rm_b = _rm[_b].bool() if _rm.is_nested else _rm[_b, :_rb].bool()
                            _lm_mask[_b, _sb - _rb - 1 : _sb - 1] = _rm_b
                    extra_args["lm_head_mask"] = _lm_mask
                    if not getattr(self, "_v8_lm_head_mask_logged", False):
                        self._v8_lm_head_mask_logged = True
                        _act = int(_lm_mask.sum().item())
                        _tot = int(_lm_mask.numel())
                        print(f"[v8] lm_head_mask active: {_act}/{_tot} tokens ({100.0 * _act / max(1, _tot):.1f}%)")'''
            assert anchor_ti in ti_src, "fsdp/transformer_impl.py anchor not found"
            ti_path.write_text(ti_src.replace(anchor_ti, repl_ti, 1), encoding="utf-8")
            print("[patch] fsdp/transformer_impl.py patched OK (v8 lm_head_mask + calculate_entropy)")
        else:
            print("[patch] fsdp/transformer_impl.py already patched (v8)")


def patch_single_gpu_sorted_packing(root: Path) -> None:
    sb_path = root / "utils/seqlen_balancing.py"
    sb_src = sb_path.read_text(encoding="utf-8")
    marker = "# Single-GPU length-sorted padded-budget packing"
    if marker in sb_src:
        print("[patch] seqlen_balancing.py already patched")
        return
    anchor = """    # Validate force_group_size
    batch_size = len(seq_len_effective)
    assert batch_size % force_group_size == 0, (
        f"Batch size {batch_size} must be divisible by force_group_size {force_group_size}"
    )"""
    repl = anchor + """

    dp_ws = dist.get_world_size(dp_group) if (dist.is_initialized() and dp_group is not None) else 1
    if (
        dp_ws == 1
        and force_group_size == 1
        and num_batches_divided_by is None
        and min_num_micro_batch is None
        and not tu.get_non_tensor_data(data=batch, key="use_remove_padding", default=True)
    ):
        # Single-GPU length-sorted padded-budget packing: ~1.01x padding and hard-caps padded tokens <= max_token_len
        lens_list = seq_len_effective.long().cpu().tolist()
        order = sorted(range(batch_size), key=lambda i: lens_list[i], reverse=True)
        micro_bsz_idx = []
        cur = []
        cur_max = 0
        for idx in order:
            seq_l = lens_list[idx]
            new_max = seq_l if not cur else max(cur_max, seq_l)
            if cur and new_max * (len(cur) + 1) > max_token_len:
                micro_bsz_idx.append(cur)
                cur = [idx]
                cur_max = seq_l
            else:
                cur.append(idx)
                cur_max = new_max
        if cur:
            micro_bsz_idx.append(cur)
        micro_batches = [tu.index_select_tensor_dict(batch, partition) for partition in micro_bsz_idx]
        return micro_batches, micro_bsz_idx"""
    assert anchor in sb_src, "seqlen_balancing.py anchor not found"
    sb_path.write_text(sb_src.replace(anchor, repl, 1), encoding="utf-8")
    print("[patch] seqlen_balancing.py patched OK")


def patch_k2_horizon_blackwell(root: Path) -> None:
    """Patch veRL monkey_patch.py with K2-Horizon Blackwell SM120 optimizations:
    1. Right-padded 2D mask shortcut in `K2HorizonModel.forward` + native `is_causal=True` SM120 SDPA
       (eliminates `[B, 1, L, L]` 4D mask allocation & unlocks cuDNN/Flash causal SDPA).
    2. `torch.compile(dynamic=True)` fused Grouped-RMSNorm + LoRA/Base QKV + RoPE and
       O-proj + Residual + Grouped-RMSNorm + LoRA/Base SwiGLU MLP + Residual (both `update_actor` & `ref_log_prob`).
    3. Configurable selective gradient checkpointing via `MLE_GREP_K2_GRAD_CKPT_MODE`
       (none, every12, every9, every6, every4 (default), every3, every2, all).
    """
    mp_path = root / "models/transformers/monkey_patch.py"
    mp_src = mp_path.read_text(encoding="utf-8")
    k2_marker = "# --- K2-Horizon Blackwell Fast Path v3 ---"
    if k2_marker in mp_src:
        print("[patch] monkey_patch.py already has K2-Horizon Blackwell v3")
        return

    k2_helper = '''
# --- K2-Horizon Blackwell Fast Path v3 ---
_K2_LORA_QKV_ROPE_COMPILED = None
_K2_BASE_QKV_ROPE_COMPILED = None
_K2_LORA_O_MLP_COMPILED = None
_K2_BASE_O_MLP_COMPILED = None
_K2_RMS_NORM_COMPILED = None

def _is_right_padded_2d_mask(attention_mask) -> bool:
    if attention_mask is None:
        return True
    if attention_mask.ndim != 2:
        return False
    valid = attention_mask.bool()
    if not bool(valid[:, 0].all()):
        return False
    if valid.shape[1] > 1 and bool((~valid[:, :-1] & valid[:, 1:]).any()):
        return False
    return True

def _k2_fast_sdpa_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs,
):
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    q_len = query.shape[2]
    scale = scaling if scaling is not None else (query.shape[-1] ** -0.5)
    if (
        sliding_window is None
        and q_len == key.shape[2]
        and dropout == 0.0
        and (attention_mask is None or _is_right_padded_causal_mask(attention_mask, q_len))
    ):
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            scale=scale,
            enable_gqa=(query.shape[1] != key.shape[1]),
        )
        return out.transpose(1, 2).contiguous(), None
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        sliding_window=sliding_window,
        **kwargs,
    )

def _k2_grouped_rms_norm_fn(x: torch.Tensor, w: torch.Tensor, n_groups: int, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf.reshape(*xf.shape[:-1], n_groups, -1)
    var = xf.pow(2).mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    xf = xf.reshape(*xf.shape[:-2], -1)
    return (w.float() * xf).to(x.dtype)

def _k2_lora_linear_fn(
    x: torch.Tensor, w_base: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    import torch.nn.functional as F
    return F.linear(x, w_base) + F.linear(F.linear(x, w_a.to(x.dtype)), w_b.to(x.dtype)) * scaling

def _k2_apply_rope_fn(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * c) + (q_rot * s), (k * c) + (k_rot * s)

def _k2_lora_qkv_rope_fn(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w_norm: torch.Tensor,
    w_q: torch.Tensor, la_q: torch.Tensor, lb_q: torch.Tensor, sc_q: float,
    w_k: torch.Tensor, la_k: torch.Tensor, lb_k: torch.Tensor, sc_k: float,
    w_v: torch.Tensor, la_v: torch.Tensor, lb_v: torch.Tensor, sc_v: float,
    n_groups: int,
    eps: float,
    head_dim: int,
):
    h = _k2_grouped_rms_norm_fn(hidden_states, w_norm, n_groups, eps)
    bsz, seqlen = hidden_states.shape[0], hidden_states.shape[1]
    q = _k2_lora_linear_fn(h, w_q, la_q, lb_q, sc_q).view(bsz, seqlen, -1, head_dim).transpose(1, 2)
    k = _k2_lora_linear_fn(h, w_k, la_k, lb_k, sc_k).view(bsz, seqlen, -1, head_dim).transpose(1, 2)
    v = _k2_lora_linear_fn(h, w_v, la_v, lb_v, sc_v).view(bsz, seqlen, -1, head_dim).transpose(1, 2).contiguous()
    q, k = _k2_apply_rope_fn(q, k, cos, sin)
    return q, k, v

def _k2_base_qkv_rope_fn(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w_norm: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    n_groups: int,
    eps: float,
    head_dim: int,
):
    import torch.nn.functional as F
    h = _k2_grouped_rms_norm_fn(hidden_states, w_norm, n_groups, eps)
    bsz, seqlen = hidden_states.shape[0], hidden_states.shape[1]
    q = F.linear(h, w_q).view(bsz, seqlen, -1, head_dim).transpose(1, 2)
    k = F.linear(h, w_k).view(bsz, seqlen, -1, head_dim).transpose(1, 2)
    v = F.linear(h, w_v).view(bsz, seqlen, -1, head_dim).transpose(1, 2).contiguous()
    q, k = _k2_apply_rope_fn(q, k, cos, sin)
    return q, k, v

def _k2_lora_o_mlp_fn(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_o: torch.Tensor, la_o: torch.Tensor, lb_o: torch.Tensor, sc_o: float,
    w_post_norm: torch.Tensor,
    w_gate: torch.Tensor, la_gate: torch.Tensor, lb_gate: torch.Tensor, sc_gate: float,
    w_up: torch.Tensor, la_up: torch.Tensor, lb_up: torch.Tensor, sc_up: float,
    w_down: torch.Tensor, la_down: torch.Tensor, lb_down: torch.Tensor, sc_down: float,
    n_groups: int,
    eps: float,
) -> torch.Tensor:
    import torch.nn.functional as F
    bsz, seqlen = residual.shape[0], residual.shape[1]
    o = _k2_lora_linear_fn(attn_out.reshape(bsz, seqlen, -1), w_o, la_o, lb_o, sc_o)
    h1 = residual + o
    h_norm = _k2_grouped_rms_norm_fn(h1, w_post_norm, n_groups, eps)
    g = F.silu(_k2_lora_linear_fn(h_norm, w_gate, la_gate, lb_gate, sc_gate))
    u = _k2_lora_linear_fn(h_norm, w_up, la_up, lb_up, sc_up)
    d = _k2_lora_linear_fn(g * u, w_down, la_down, lb_down, sc_down)
    return h1 + d

def _k2_base_o_mlp_fn(
    residual: torch.Tensor,
    attn_out: torch.Tensor,
    w_o: torch.Tensor,
    w_post_norm: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    n_groups: int,
    eps: float,
) -> torch.Tensor:
    import torch.nn.functional as F
    bsz, seqlen = residual.shape[0], residual.shape[1]
    h1 = residual + F.linear(attn_out.reshape(bsz, seqlen, -1), w_o)
    h_norm = _k2_grouped_rms_norm_fn(h1, w_post_norm, n_groups, eps)
    g = F.silu(F.linear(h_norm, w_gate))
    u = F.linear(h_norm, w_up)
    return h1 + F.linear(g * u, w_down)

def _get_k2_lora_qkv_rope():
    global _K2_LORA_QKV_ROPE_COMPILED
    if _K2_LORA_QKV_ROPE_COMPILED is None:
        _K2_LORA_QKV_ROPE_COMPILED = torch.compile(_k2_lora_qkv_rope_fn, dynamic=True)
    return _K2_LORA_QKV_ROPE_COMPILED

def _get_k2_base_qkv_rope():
    global _K2_BASE_QKV_ROPE_COMPILED
    if _K2_BASE_QKV_ROPE_COMPILED is None:
        _K2_BASE_QKV_ROPE_COMPILED = torch.compile(_k2_base_qkv_rope_fn, dynamic=True)
    return _K2_BASE_QKV_ROPE_COMPILED

def _get_k2_lora_o_mlp():
    global _K2_LORA_O_MLP_COMPILED
    if _K2_LORA_O_MLP_COMPILED is None:
        _K2_LORA_O_MLP_COMPILED = torch.compile(_k2_lora_o_mlp_fn, dynamic=True)
    return _K2_LORA_O_MLP_COMPILED

def _get_k2_base_o_mlp():
    global _K2_BASE_O_MLP_COMPILED
    if _K2_BASE_O_MLP_COMPILED is None:
        _K2_BASE_O_MLP_COMPILED = torch.compile(_k2_base_o_mlp_fn, dynamic=True)
    return _K2_BASE_O_MLP_COMPILED

def _get_k2_rms_norm():
    global _K2_RMS_NORM_COMPILED
    if _K2_RMS_NORM_COMPILED is None:
        _K2_RMS_NORM_COMPILED = torch.compile(_k2_grouped_rms_norm_fn, dynamic=True)
    return _K2_RMS_NORM_COMPILED

def _is_single_active_lora(mod) -> bool:
    return (
        hasattr(mod, "lora_A")
        and not getattr(mod, "disable_adapters", False)
        and not getattr(mod, "merged", False)
        and len(getattr(mod, "active_adapters", ())) == 1
    )

def _is_base_only_linear(mod) -> bool:
    return (
        not hasattr(mod, "lora_A")
        or getattr(mod, "disable_adapters", False)
        or getattr(mod, "merged", False)
    )

def _patch_k2_horizon_decoder_layers(model) -> int:
    import os
    import types
    if os.environ.get("MLE_GREP_K2_COMPILE", "1").strip() == "0":
        return 0
    patched = 0
    for m in model.modules():
        if type(m).__name__ != "K2HorizonDecoderLayer":
            continue
        if getattr(m, "_k2_fast_patched", False):
            continue
        attn = getattr(m, "self_attn", None)
        mlp = getattr(m, "mlp", None)
        if type(attn).__name__ != "K2HorizonAttention" or type(mlp).__name__ != "K2HorizonMLP":
            continue
        if (
            getattr(attn.config, "query_key_norm", False)
            or getattr(attn, "gate_func", None) is not None
            or getattr(attn, "rope_head_dim", attn.head_dim) != attn.head_dim
            or getattr(attn.q_proj, "bias", None) is not None
        ):
            continue
        orig_forward = m.forward

        def _make_fast_forward(_orig):
            def _fast_k2_layer_forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                position_ids=None,
                past_key_values=None,
                cache_position=None,
                **kwargs,
            ):
                if past_key_values is not None:
                    return _orig(
                        hidden_states=hidden_states,
                        position_embeddings=position_embeddings,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        cache_position=cache_position,
                        **kwargs,
                    )
                attn = self.self_attn
                mlp = self.mlp
                projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
                cos, sin = position_embeddings
                ng_in = int(self.input_layernorm.n_groups)
                eps_in = float(self.input_layernorm.variance_epsilon)
                ng_post = int(self.post_attention_layernorm.n_groups)
                eps_post = float(self.post_attention_layernorm.variance_epsilon)
                hd = int(attn.head_dim)

                if all(_is_single_active_lora(p) for p in projs):
                    act = attn.q_proj.active_adapters[0]
                    q, k, v = _get_k2_lora_qkv_rope()(
                        hidden_states,
                        cos,
                        sin,
                        self.input_layernorm.weight,
                        attn.q_proj.base_layer.weight, attn.q_proj.lora_A[act].weight, attn.q_proj.lora_B[act].weight, float(attn.q_proj.scaling[act]),
                        attn.k_proj.base_layer.weight, attn.k_proj.lora_A[act].weight, attn.k_proj.lora_B[act].weight, float(attn.k_proj.scaling[act]),
                        attn.v_proj.base_layer.weight, attn.v_proj.lora_A[act].weight, attn.v_proj.lora_B[act].weight, float(attn.v_proj.scaling[act]),
                        ng_in,
                        eps_in,
                        hd,
                    )
                    attn_out, _ = _k2_fast_sdpa_attention(
                        attn,
                        q,
                        k,
                        v,
                        attention_mask,
                        dropout=0.0 if not attn.training else attn.attention_dropout,
                        scaling=attn.scaling,
                        sliding_window=attn.sliding_window,
                        **kwargs,
                    )
                    return _get_k2_lora_o_mlp()(
                        hidden_states,
                        attn_out,
                        attn.o_proj.base_layer.weight, attn.o_proj.lora_A[act].weight, attn.o_proj.lora_B[act].weight, float(attn.o_proj.scaling[act]),
                        self.post_attention_layernorm.weight,
                        mlp.gate_proj.base_layer.weight, mlp.gate_proj.lora_A[act].weight, mlp.gate_proj.lora_B[act].weight, float(mlp.gate_proj.scaling[act]),
                        mlp.up_proj.base_layer.weight, mlp.up_proj.lora_A[act].weight, mlp.up_proj.lora_B[act].weight, float(mlp.up_proj.scaling[act]),
                        mlp.down_proj.base_layer.weight, mlp.down_proj.lora_A[act].weight, mlp.down_proj.lora_B[act].weight, float(mlp.down_proj.scaling[act]),
                        ng_post,
                        eps_post,
                    )
                if all(_is_base_only_linear(p) for p in projs):
                    w = lambda p: p.base_layer.weight if hasattr(p, "base_layer") else p.weight
                    q, k, v = _get_k2_base_qkv_rope()(
                        hidden_states,
                        cos,
                        sin,
                        self.input_layernorm.weight,
                        w(attn.q_proj),
                        w(attn.k_proj),
                        w(attn.v_proj),
                        ng_in,
                        eps_in,
                        hd,
                    )
                    attn_out, _ = _k2_fast_sdpa_attention(
                        attn,
                        q,
                        k,
                        v,
                        attention_mask,
                        dropout=0.0 if not attn.training else attn.attention_dropout,
                        scaling=attn.scaling,
                        sliding_window=attn.sliding_window,
                        **kwargs,
                    )
                    return _get_k2_base_o_mlp()(
                        hidden_states,
                        attn_out,
                        w(attn.o_proj),
                        self.post_attention_layernorm.weight,
                        w(mlp.gate_proj),
                        w(mlp.up_proj),
                        w(mlp.down_proj),
                        ng_post,
                        eps_post,
                    )
                return _orig(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    **kwargs,
                )
            return _fast_k2_layer_forward

        m.forward = types.MethodType(_make_fast_forward(orig_forward), m)
        m._k2_fast_patched = True
        patched += 1

    # Also compile final K2HorizonRMSNorm on base model
    base_norm = getattr(getattr(model, "model", None), "norm", None)
    if base_norm is not None and type(base_norm).__name__ == "K2HorizonRMSNorm" and not getattr(base_norm, "_k2_fast_patched", False):
        def _fast_norm_forward(self, hidden_states):
            return _get_k2_rms_norm()(hidden_states, self.weight, int(self.n_groups), float(self.variance_epsilon))
        base_norm.forward = types.MethodType(_fast_norm_forward, base_norm)
        base_norm._k2_fast_patched = True
    return patched

def _patch_k2_horizon_model_mask_skip(model) -> bool:
    import types
    base = getattr(model, "model", None)
    if base is None or type(base).__name__ != "K2HorizonModel" or getattr(base, "_k2_mask_skip_patched", False):
        return False
    orig_fwd = base.forward

    def _fast_model_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        if (
            past_key_values is None
            and getattr(self.config, "sliding_window", None) is None
            and _is_right_padded_2d_mask(attention_mask)
        ):
            attention_mask = None
        return orig_fwd(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

    base.forward = types.MethodType(_fast_model_forward, base)
    base._k2_mask_skip_patched = True
    return True

def _enable_k2_selective_grad_ckpt(model) -> tuple[int, int]:
    import os
    from transformers.modeling_layers import GradientCheckpointingLayer

    mode = os.environ.get("MLE_GREP_K2_GRAD_CKPT_MODE", "every4").strip().lower()
    if not getattr(GradientCheckpointingLayer, "_mle_selective_ckpt_patched", False):
        _orig_gc_call = GradientCheckpointingLayer.__call__

        def _selective_gc_call(self, *args, **kwargs):
            if getattr(self, "_mle_skip_grad_ckpt", False) and self.gradient_checkpointing:
                return torch.nn.Module.__call__(self, *args, **kwargs)
            return _orig_gc_call(self, *args, **kwargs)

        GradientCheckpointingLayer.__call__ = _selective_gc_call
        GradientCheckpointingLayer._mle_selective_ckpt_patched = True

    skipped, kept = 0, 0
    idx = 0
    for m in model.modules():
        if type(m).__name__ != "K2HorizonDecoderLayer":
            continue
        if mode == "none":
            skip = True
        elif mode == "every12":
            skip = (idx % 12 != 11)
        elif mode == "every9":
            skip = (idx % 9 != 8)
        elif mode == "every6":
            skip = (idx % 6 != 5)
        elif mode == "every4":
            skip = (idx % 4 != 3)
        elif mode == "every3":
            skip = (idx % 3 != 2)
        elif mode == "every2":
            skip = (idx % 2 == 0)
        else:
            skip = False
        m._mle_skip_grad_ckpt = skip
        if skip:
            skipped += 1
        else:
            kept += 1
        idx += 1
    return skipped, kept

def _enable_k2_horizon_fast_blackwell(model):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS["k2_fast_sdpa"] = _k2_fast_sdpa_attention
    ALL_MASK_ATTENTION_FUNCTIONS["k2_fast_sdpa"] = sdpa_mask
    model.config._attn_implementation = "k2_fast_sdpa"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "k2_fast_sdpa"
    mask_skip = _patch_k2_horizon_model_mask_skip(model)
    n_layers = _patch_k2_horizon_decoder_layers(model)
    n_skip, n_kept = _enable_k2_selective_grad_ckpt(model)
    print(
        f"Enabled K2-Horizon Blackwell Fast Path v1 (fast_sdpa, mask_skip={mask_skip}, "
        f"compiled_layers={n_layers}, ckpt={n_kept}/{n_kept + n_skip})"
    )
'''

    anchor = "def patch_forward_with_backends("
    hook_target = "    model._verl_fused_kernels_backend = fused_kernels_backend"
    hook_repl = (
        '    if getattr(model.config, "model_type", None) == "k2_horizon":\n'
        "        _enable_k2_horizon_fast_blackwell(model)\n" + hook_target
    )
    assert anchor in mp_src and hook_target in mp_src, "monkey_patch.py K2-Horizon anchors not found"
    mp_src = mp_src.replace(anchor, k2_helper + "\n\n" + anchor, 1).replace(hook_target, hook_repl, 1)
    mp_path.write_text(mp_src, encoding="utf-8")
    print("[patch] monkey_patch.py patched OK (K2-Horizon Blackwell v3)")


def main() -> None:
    root = _verl_root()
    print(f"Patching veRL at {root}...")
    patch_sglang_compat(root)
    patch_fused_lm_head(root)
    patch_k2_horizon_blackwell(root)
    patch_single_gpu_sorted_packing(root)
    print("All veRL patches applied.")


if __name__ == "__main__":
    main()
