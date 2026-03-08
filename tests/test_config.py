"""Tests for config loading and LoRA scanning."""
import os
import textwrap
import pytest
import yaml
from lora_grid.config import load_config, resolve_style_loras


def test_load_config(tmp_path):
    config_yaml = textwrap.dedent("""\
        workflow_source:
          image: "/path/to/image.png"
        seed: 12345
        style_loras:
          strength: 0.75
          items:
            - "style_a.safetensors"
            - "style_b.safetensors"
        enhancement_loras:
          - name: "detail.safetensors"
            strengths: [0.0, 0.5, 1.0]
        output:
          dir: "/tmp/grid_output"
          prefix: "grid"
    """)
    config_path = os.path.join(str(tmp_path), "config.yaml")
    with open(config_path, "w") as f:
        f.write(config_yaml)
    config = load_config(config_path)
    assert config["seed"] == 12345
    assert config["style_loras"]["strength"] == 0.75
    assert len(config["style_loras"]["items"]) == 2


def test_resolve_style_loras_items():
    config = {"items": ["a.safetensors", "b.safetensors"]}
    result = resolve_style_loras(config, loras_base_dir="/unused")
    assert result == ["a.safetensors", "b.safetensors"]


def test_resolve_style_loras_folder(tmp_path):
    lora_dir = os.path.join(str(tmp_path), "styles")
    os.makedirs(lora_dir)
    for name in ["a.safetensors", "b.safetensors", "readme.txt"]:
        open(os.path.join(lora_dir, name), "w").close()
    config = {"folder": "styles", "recursive": False}
    result = resolve_style_loras(config, loras_base_dir=str(tmp_path))
    assert sorted(result) == ["styles/a.safetensors", "styles/b.safetensors"]


def test_resolve_style_loras_recursive(tmp_path):
    sub = os.path.join(str(tmp_path), "styles", "sub")
    os.makedirs(sub)
    open(os.path.join(str(tmp_path), "styles", "a.safetensors"), "w").close()
    open(os.path.join(sub, "b.safetensors"), "w").close()
    config = {"folder": "styles", "recursive": True}
    result = resolve_style_loras(config, loras_base_dir=str(tmp_path))
    assert sorted(result) == ["styles/a.safetensors", "styles/sub/b.safetensors"]
