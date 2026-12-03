"""Parity tests for the patched FusedLinearForPPO (masked tokens, entropy-free fast path, in-place bwd, softcap)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _load_v8_fused_module(tmp_path: Path):
    """Extract and import the exact v8 `torch_functional.py` emitted by `scripts/tools/patch_verl.py`."""
    patch_script = Path(__file__).resolve().parents[1] / "scripts/tools/patch_verl.py"
    p_spec = importlib.util.spec_from_file_location("patch_verl_mod", patch_script)
    assert p_spec is not None and p_spec.loader is not None
    p_mod = importlib.util.module_from_spec(p_spec)
    p_spec.loader.exec_module(p_mod)
    patch_fused_lm_head = p_mod.patch_fused_lm_head

    # Build a minimal fake veRL root containing torch_functional.py + dense_common.py
    tf_dir = tmp_path / "utils/experimental"
    dc_dir = tmp_path / "models/transformers"
    tf_dir.mkdir(parents=True)
    dc_dir.mkdir(parents=True)
    (tf_dir / "torch_functional.py").write_text("# stub\n", encoding="utf-8")
    (dc_dir / "dense_common.py").write_text(
        '    fused_linear_for_ppo = FusedLinearForPPO(impl_backend=getattr(self, "_verl_fused_kernels_backend", "torch"))\n'
        "    log_probs, entropy = fused_linear_for_ppo.forward(\n"
        "        hidden_states=hidden_states,\n"
        "        vocab_weights=self.lm_head.weight,\n"
        "        input_ids=rolled_labels,\n"
        "        temperature=temperature,\n"
        "    )\n",
        encoding="utf-8",
    )
    patch_fused_lm_head(tmp_path)

    spec = importlib.util.spec_from_file_location("v8_tf", tf_dir / "torch_functional.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _naive_ref_logprob(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    temperature: float,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = hidden @ weight.t()
    if softcap is not None:
        raw = torch.tanh(raw / softcap) * softcap
    logits = (raw / temperature).float()
    logp = logits.log_softmax(dim=-1).gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
    probs = logits.softmax(dim=-1)
    ent = torch.logsumexp(logits, dim=-1) - (probs * logits).sum(dim=-1)
    return logp, ent.to(raw.dtype)


@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("vocab_requires_grad", [False, True])
def test_v8_fused_lm_head_exact_parity(tmp_path: Path, softcap, temperature, vocab_requires_grad) -> None:
    torch.manual_seed(123)
    mod = _load_v8_fused_module(tmp_path)

    B, S, D, V = 2, 16, 32, 128
    hidden_base = torch.randn(B, S, D, dtype=torch.float32)
    weight_base = torch.randn(V, D, dtype=torch.float32) * 0.2
    input_ids = torch.randint(0, V, (B, S), dtype=torch.long)

    # Simulate multi-turn response_mask (~25% active assistant tokens)
    token_mask = torch.zeros(B, S, dtype=torch.bool)
    token_mask[0, [4, 5, 10, 11, 12]] = True
    token_mask[1, [7, 8, 14]] = True
    grad_weights = torch.randn(B, S, dtype=torch.float32) * token_mask.float()

    # 1. Naive PyTorch reference
    h_ref = hidden_base.clone().requires_grad_(True)
    w_ref = weight_base.clone().requires_grad_(vocab_requires_grad)
    lp_ref, _ = _naive_ref_logprob(h_ref, w_ref, input_ids, temperature=temperature, softcap=softcap)
    loss_ref = (lp_ref * grad_weights).sum()
    loss_ref.backward()

    # 2. v8 FusedLinearForPPO with calculate_entropy=False + token_mask + chunk_size=3
    h_v8 = hidden_base.clone().requires_grad_(True)
    w_v8 = weight_base.clone().requires_grad_(vocab_requires_grad)
    fused = mod.FusedLinearForPPO(chunk_size=3, impl_backend="torch")
    lp_v8, ent_v8 = fused(
        hidden_states=h_v8,
        vocab_weights=w_v8,
        input_ids=input_ids,
        temperature=temperature,
        softcap=softcap,
        calculate_entropy=False,
        token_mask=token_mask,
    )
    loss_v8 = (lp_v8 * grad_weights).sum()
    loss_v8.backward()

    # Active positions must match exactly; inactive positions must be 0
    assert torch.allclose(lp_v8[token_mask], lp_ref[token_mask], atol=1e-5, rtol=1e-5)
    assert torch.all(lp_v8[~token_mask] == 0.0)
    assert torch.all(ent_v8 == 0.0)
    assert h_v8.grad is not None and h_ref.grad is not None
    assert torch.allclose(h_v8.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if vocab_requires_grad:
        assert w_v8.grad is not None and w_ref.grad is not None
        assert torch.allclose(w_v8.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    else:
        assert w_v8.grad is None


def test_v8_fused_lm_head_with_entropy_and_zero_active(tmp_path: Path) -> None:
    torch.manual_seed(7)
    mod = _load_v8_fused_module(tmp_path)

    B, S, D, V = 2, 10, 16, 64
    h_ref = torch.randn(B, S, D, requires_grad=True)
    w_ref = torch.randn(V, D, requires_grad=False) * 0.2
    input_ids = torch.randint(0, V, (B, S), dtype=torch.long)

    lp_ref, ent_ref = _naive_ref_logprob(h_ref, w_ref, input_ids, temperature=1.0, softcap=30.0)
    (lp_ref.sum() + 0.1 * ent_ref.sum()).backward()

    h_v8 = h_ref.detach().clone().requires_grad_(True)
    fused = mod.FusedLinearForPPO(chunk_size=4, impl_backend="torch")
    lp_v8, ent_v8 = fused(h_v8, w_ref, input_ids, temperature=1.0, softcap=30.0, calculate_entropy=True)
    (lp_v8.sum() + 0.1 * ent_v8.sum()).backward()

    assert torch.allclose(lp_v8, lp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ent_v8, ent_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_v8.grad, h_ref.grad, atol=1e-5, rtol=1e-5)

    # Edge case: all-False token_mask (0 active tokens)
    h_empty = h_ref.detach().clone().requires_grad_(True)
    zero_mask = torch.zeros(B, S, dtype=torch.bool)
    lp_0, ent_0 = fused(h_empty, w_ref, input_ids, temperature=1.0, softcap=30.0, calculate_entropy=False, token_mask=zero_mask)
    lp_0.sum().backward()
    assert torch.all(lp_0 == 0.0) and torch.all(ent_0 == 0.0)
    assert torch.all(h_empty.grad == 0.0)
