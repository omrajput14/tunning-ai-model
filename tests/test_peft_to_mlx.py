"""Offline unit tests for scripts/convert_peft_to_mlx.py (no mlx runtime required)."""

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("convert_peft_to_mlx", ROOT / "scripts" / "convert_peft_to_mlx.py")
assert SPEC is not None and SPEC.loader is not None
conv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(conv)


def test_convert_key_strips_prefix_and_renames_lora_suffix():
    assert (
        conv.convert_key("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight")
        == "model.layers.0.self_attn.q_proj.lora_a"
    )
    assert (
        conv.convert_key("base_model.model.model.layers.27.mlp.down_proj.lora_B.weight")
        == "model.layers.27.mlp.down_proj.lora_b"
    )
    with pytest.raises(ValueError):
        conv.convert_key("base_model.model.embed_tokens.weight")


def test_build_mlx_adapter_config_standard_and_rslora():
    keys = [
        "model.layers.0.self_attn.q_proj.lora_a",
        "model.layers.0.self_attn.q_proj.lora_b",
        "model.layers.27.mlp.down_proj.lora_a",
        "model.layers.27.mlp.down_proj.lora_b",
    ]
    cfg = conv.build_mlx_adapter_config({"r": 16, "lora_alpha": 16, "lora_dropout": 0, "use_rslora": False}, keys)
    assert cfg == {
        "fine_tune_type": "lora",
        "num_layers": 28,
        "lora_parameters": {
            "rank": 16,
            "scale": 1.0,
            "dropout": 0.0,
            "keys": ["mlp.down_proj", "self_attn.q_proj"],
        },
    }

    rs_cfg = conv.build_mlx_adapter_config({"r": 16, "lora_alpha": 32, "use_rslora": True}, keys)
    assert rs_cfg["lora_parameters"]["scale"] == round(32 / math.sqrt(16), 6)
