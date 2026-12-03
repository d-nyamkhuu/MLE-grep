#!/usr/bin/env python3
"""Export the LoRA weights of a veRL FSDP checkpoint as a standard PEFT adapter.

A veRL checkpoint (`global_step_<N>/actor/model_world_size_1_rank_0.pt`) holds the whole model: the frozen base
weights and the LoRA factors. This writes only the LoRA factors as `adapter_model.safetensors` plus
`adapter_config.json`, loadable with `peft.PeftModel.from_pretrained` on top of the base model.

    python scripts/tools/export_lora_adapter.py checkpoints/k2-horizon-3p7b-lora64-stage3/global_step_90 \\
        --target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --output-dir adapters/step90
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file


def export_adapter(step_dir: Path, output_dir: Path, base_model: str, target_modules: list[str]) -> dict[str, int]:
    actor = step_dir / "actor"
    meta = json.loads((actor / "lora_train_meta.json").read_text(encoding="utf-8"))
    state = torch.load(actor / "model_world_size_1_rank_0.pt", map_location="cpu", weights_only=False, mmap=True)

    # veRL keys look like `base_model.model.<module>.lora_A.default.weight`; PEFT files drop the adapter name.
    lora: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if ".lora_A." in key or ".lora_B." in key:
            tensor = value.to_local() if hasattr(value, "to_local") else value
            lora[key.replace(".default.", ".")] = tensor.detach().cpu().contiguous()
    if not lora:
        raise ValueError(f"no LoRA weights in {actor}")
    modules = {k.split(".lora_")[0].rsplit(".", 1)[-1] for k in lora}
    if not modules <= set(target_modules):
        raise ValueError(f"checkpoint has LoRA on {sorted(modules)}, not covered by --target-modules {target_modules}")

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora, str(output_dir / "adapter_model.safetensors"))
    LoraConfig(
        r=int(meta["r"]),
        lora_alpha=int(meta["lora_alpha"]),
        use_rslora=bool(meta.get("use_rslora", False)),
        target_modules=sorted(modules),
        lora_dropout=0.0,
        bias="none",
        task_type=meta.get("task_type", "CAUSAL_LM"),
        base_model_name_or_path=base_model,
    ).save_pretrained(str(output_dir))
    return {"tensors": len(lora), "parameters": sum(t.numel() for t in lora.values())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step_dir", type=Path, help="veRL checkpoint directory, global_step_<N>")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-model", default="IFM/K2-Horizon-3.7B")
    p.add_argument("--target-modules", nargs="+", required=True, help="LoRA target modules of the training config")
    args = p.parse_args()
    print(export_adapter(args.step_dir, args.output_dir, args.base_model, args.target_modules))


if __name__ == "__main__":
    main()
