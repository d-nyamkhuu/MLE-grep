#!/usr/bin/env python3
"""Step 8: merge a trained LoRA checkpoint into a standalone BF16 Hugging Face model for serving.

    python scripts/08_merge_lora.py --steps checkpoints/k2-horizon-3p7b-lora64-stage3/global_step_90 --output-dir models/step90
    python scripts/08_merge_lora.py --steps 90 --output-dir models/step90   # from the published checkpoint repo (--hf-repo)

Several --steps give an exact linear weight soup of those checkpoints.

Supports two checkpoint formats automatically:
  1. veRL FSDP rank-0 checkpoint (`global_step_<N>/actor/model_world_size_1_rank_0.pt` + `lora_train_meta.json` + `huggingface/`)
  2. Standalone PEFT adapter dir (`adapter_config.json` + `adapter_model.safetensors`)

Computes the exact linear weight soup in fp32:
    W_soup = W_0 + sum_i w_i * (alpha_i / r_i) * (B_i @ A_i)
and writes a single-file or sharded HF safetensors directory ready for SGLang / vLLM serving with zero LoRA overhead.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file


def _to_plain_tensor(t: torch.Tensor) -> torch.Tensor:
    if hasattr(t, "to_local"):
        t = t.to_local()
    return t.detach().cpu()


def _extract_lora_pairs(state: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Map base parameter prefix (e.g. `model.layers.0.self_attn.q_proj`) -> (lora_A, lora_B)."""
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        clean = k
        clean = clean.removeprefix("base_model.model.")
        if ".lora_A." in clean:
            prefix = clean.split(".lora_A.", 1)[0]
            a_map[prefix] = _to_plain_tensor(v)
        elif ".lora_B." in clean:
            prefix = clean.split(".lora_B.", 1)[0]
            b_map[prefix] = _to_plain_tensor(v)
    missing = set(a_map) ^ set(b_map)
    if missing:
        raise ValueError(f"Unmatched LoRA A/B keys: {sorted(missing)[:5]}")
    return {p: (a_map[p], b_map[p]) for p in sorted(a_map)}


def _extract_base_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Extract base model tensors from a PEFT-wrapped FSDP state_dict."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if ".lora_A." in k or ".lora_B." in k or ".lora_embedding_" in k:
            continue
        clean = k
        clean = clean.removeprefix("base_model.model.")
        clean = clean.replace(".base_layer.", ".")
        out[clean] = _to_plain_tensor(v)
    return out


def _load_step_checkpoint(
    step_or_path: str,
    hf_repo: str | None,
) -> tuple[dict[str, torch.Tensor], dict[str, float], Path | None]:
    """Load (state_dict, lora_meta, hf_assets_dir) from local path or HF repo."""
    p = Path(step_or_path)
    if p.exists():
        pt_file = p / "actor" / "model_world_size_1_rank_0.pt"
        if pt_file.exists():
            meta = json.loads((p / "actor" / "lora_train_meta.json").read_text(encoding="utf-8"))
            sd = torch.load(pt_file, map_location="cpu", weights_only=False, mmap=True)
            hf_dir = p / "actor" / "huggingface"
            return sd, meta, hf_dir if hf_dir.exists() else None
        if (p / "adapter_config.json").exists():
            meta = json.loads((p / "adapter_config.json").read_text(encoding="utf-8"))
            st_p = p / "adapter_model.safetensors"
            sd = load_file(str(st_p), device="cpu") if st_p.exists() else torch.load(p / "adapter_model.bin", map_location="cpu")
            return sd, meta, None
        raise FileNotFoundError(f"Unsupported checkpoint layout under {p}")

    if not hf_repo:
        raise ValueError(f"'{step_or_path}' does not exist locally and --hf-repo was not provided.")

    step_name = step_or_path if step_or_path.startswith("global_step_") else f"global_step_{step_or_path}"
    print(f"[merge] Fetching {step_name}/actor/(lora_train_meta.json, model_world_size_1_rank_0.pt) from {hf_repo}...", flush=True)
    meta_path = hf_hub_download(repo_id=hf_repo, repo_type="model", filename=f"{step_name}/actor/lora_train_meta.json")
    pt_path = hf_hub_download(repo_id=hf_repo, repo_type="model", filename=f"{step_name}/actor/model_world_size_1_rank_0.pt")
    hf_snap = Path(
        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=[f"{step_name}/actor/huggingface/**"],
        )
    )
    hf_dir = hf_snap / step_name / "actor" / "huggingface"
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    sd = torch.load(pt_path, map_location="cpu", weights_only=False, mmap=True)
    return sd, meta, hf_dir if hf_dir.exists() else None


def merge_steps_to_hf(
    steps: list[str],
    output_dir: Path,
    hf_repo: str | None = None,
    base_model: str = "IFM/K2-Horizon-3.7B",
    weights: list[float] | None = None,
) -> dict[str, object]:
    t0 = time.monotonic()
    k = len(steps)
    w_list = weights if weights is not None else [1.0 / k] * k
    if len(w_list) != k:
        raise ValueError("weights length must match steps length")

    base_state: dict[str, torch.Tensor] | None = None
    hf_assets_dir: Path | None = None
    # Only the small LoRA factors of each step are kept; checkpoints are memory-mapped, and each weight's delta is
    # formed and applied one at a time, so peak memory stays near one copy of the base model.
    step_pairs: list[tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]] = []
    nonzero_b = 0
    total_b = 0

    for idx, (st, w_i) in enumerate(zip(steps, w_list, strict=True)):
        sd, meta, hdir = _load_step_checkpoint(st, hf_repo)
        if hf_assets_dir is None and hdir is not None:
            hf_assets_dir = hdir
        if base_state is None:
            extracted = _extract_base_state(sd)
            if extracted:
                base_state = extracted

        r = float(meta["r"])
        alpha = float(meta["lora_alpha"])
        scale = w_i * (alpha / (r**0.5) if meta.get("use_rslora", False) else alpha / r)
        pairs = _extract_lora_pairs(sd)
        if not pairs:
            raise ValueError(f"No LoRA A/B pairs found in checkpoint '{st}'")
        total_b += len(pairs)
        nonzero_b += sum(1 for _, b_t in pairs.values() if b_t.abs().max().item() > 0)
        step_pairs.append((pairs, scale))
        del sd
        print(
            f"[merge] Loaded {idx + 1}/{k}: {st} (r={int(r)}, alpha={int(alpha)}, w={w_i:.3f}, modules={len(pairs)})",
            flush=True,
        )

    if base_state is None:
        from transformers import AutoModelForCausalLM

        print(f"[merge] Loading base weights from {base_model}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=True
        )
        base_state = {name: p.detach().cpu() for name, p in model.state_dict().items()}
        del model

    # W = W_0 + sum_i scale_i * (B_i @ A_i), summed in fp32 in step order, then cast back to the base dtype.
    max_delta = 0.0
    for prefix in sorted({p for pairs, _ in step_pairs for p in pairs}):
        param_key = f"{prefix}.weight"
        if param_key not in base_state:
            raise KeyError(f"LoRA target '{param_key}' missing from base_state (sample keys: {list(base_state)[:5]})")
        delta: torch.Tensor | None = None
        for pairs, scale in step_pairs:
            if prefix in pairs:
                a_t, b_t = pairs[prefix]
                d = (b_t.to(torch.float32) @ a_t.to(torch.float32)) * scale
                delta = d if delta is None else delta.add_(d)
        assert delta is not None
        max_delta = max(max_delta, float(delta.abs().max().item()))
        orig = base_state[param_key]
        base_state[param_key] = (orig.to(torch.float32) + delta).to(orig.dtype).contiguous()
    del step_pairs

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save weights as single safetensors file (3.7B bf16 = ~7.4 GB; fast load in SGLang)
    save_file(base_state, str(output_dir / "model.safetensors"))

    if hf_assets_dir is not None and hf_assets_dir.exists():
        for f in hf_assets_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, output_dir / f.name)
    else:
        base_snap = Path(
            snapshot_download(
                repo_id=base_model,
                allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "*.model"],
            )
        )
        for f in base_snap.iterdir():
            if f.is_file() and f.name != "model.safetensors.index.json":
                shutil.copy2(f, output_dir / f.name)

    meta_out: dict[str, object] = {
        "base_model": base_model,
        "hf_repo": hf_repo,
        "steps": steps,
        "weights": w_list,
        "base_tensors": len(base_state),
        "modules_merged": total_b // k,
        "nonzero_lora_b": nonzero_b,
        "total_lora_b": total_b,
        "max_abs_weight_delta": round(max_delta, 6),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (output_dir / "merge_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[merge] Saved merged BF16 HF model -> {output_dir} | {meta_out}", flush=True)
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-model", default="IFM/K2-Horizon-3.7B")
    ap.add_argument("--hf-repo", default="nyamkhuu/k2-horizon-3p7b-stage3-dapo-lora64-ckpt", help="Checkpoint repo for bare step numbers")
    ap.add_argument(
        "--steps",
        nargs="+",
        required=True,
        help="One or more step numbers / global_step_<N> names / local checkpoint paths. Multiple = exact linear weight soup.",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    merge_steps_to_hf(steps=args.steps, output_dir=args.output_dir, hf_repo=args.hf_repo, base_model=args.base_model)


if __name__ == "__main__":
    main()
