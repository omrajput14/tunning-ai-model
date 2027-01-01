"""Convert a Hugging Face PEFT LoRA adapter (e.g. from Unsloth/Colab) to Apple Silicon MLX format.

Usage:
  /Users/0mrajput/.local/share/uv/tools/mlx-lm/bin/python scripts/convert_peft_to_mlx.py \
    --peft-dir "/path/to/adapter" --out-dir adapters/devpilot-qwen-7b
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+?)\.lora_[ab]$")


def convert_key(peft_key: str) -> str:
    """Map a PEFT safetensors key to the weight key expected by mlx_lm.tuner.utils.load_adapters."""
    key = peft_key
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    if key.endswith(".lora_A.weight"):
        return key[: -len(".lora_A.weight")] + ".lora_a"
    if key.endswith(".lora_B.weight"):
        return key[: -len(".lora_B.weight")] + ".lora_b"
    raise ValueError(f"Unsupported PEFT LoRA key: {peft_key}")


def build_mlx_adapter_config(peft_cfg: dict, mlx_keys: list[str]) -> dict:
    """Build MLX adapter_config.json metadata from PEFT adapter_config.json and converted keys."""
    rank = int(peft_cfg["r"])
    alpha = float(peft_cfg["lora_alpha"])
    scale = alpha / (math.sqrt(rank) if peft_cfg.get("use_rslora") else rank)
    dropout = float(peft_cfg.get("lora_dropout", 0.0))

    layer_indices: list[int] = []
    module_keys: set[str] = set()
    for key in mlx_keys:
        match = _LAYER_KEY_RE.match(key)
        if not match:
            continue
        layer_indices.append(int(match.group(1)))
        module_keys.add(match.group(2))

    if not layer_indices:
        raise ValueError("No transformer layer LoRA keys found in adapter weights.")

    return {
        "fine_tune_type": "lora",
        "num_layers": max(layer_indices) + 1,
        "lora_parameters": {
            "rank": rank,
            "scale": round(scale, 6),
            "dropout": dropout,
            "keys": sorted(module_keys),
        },
    }


def convert_peft_dir(peft_dir: Path, out_dir: Path) -> dict:
    """Convert adapter_model.safetensors + adapter_config.json into MLX format."""
    import mlx.core as mx

    peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    peft_weights = mx.load(str(peft_dir / "adapter_model.safetensors"))

    mlx_weights: dict = {}
    for k, tensor in peft_weights.items():
        mlx_key = convert_key(k)
        # PEFT stores lora_A as (r, in) and lora_B as (out, r); MLX expects (in, r) and (r, out).
        mlx_weights[mlx_key] = mx.transpose(tensor).astype(mx.float16)

    mlx_cfg = build_mlx_adapter_config(peft_cfg, list(mlx_weights.keys()))
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), mlx_weights)
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2) + "\n")
    return {"tensors": len(mlx_weights), "config": mlx_cfg, "out_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a PEFT LoRA adapter directory to MLX format.")
    parser.add_argument("--peft-dir", required=True, help="Directory with adapter_model.safetensors and adapter_config.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for MLX adapters.safetensors")
    args = parser.parse_args(argv)

    summary = convert_peft_dir(Path(args.peft_dir), Path(args.out_dir))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
