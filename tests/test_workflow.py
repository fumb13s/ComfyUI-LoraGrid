"""Tests for workflow manipulation."""
import copy
import pytest
from lora_grid.workflow import find_lora_stack_node, find_ksampler_node, apply_combination


SAMPLE_PROMPT = {
    "6": {
        "inputs": {"seed": 12345, "steps": 8, "cfg": 1.0,
                   "sampler_name": "euler", "scheduler": "normal",
                   "denoise": 1.0, "model": ["15", 0],
                   "positive": ["7", 0], "negative": ["4", 0],
                   "latent_image": ["3", 0]},
        "class_type": "KSampler",
    },
    "8": {
        "inputs": {"unet_name": "model.safetensors", "weight_dtype": "default"},
        "class_type": "UNETLoader",
    },
    "15": {
        "inputs": {"lora_01": "old_style.safetensors", "strength_01": 0.5,
                   "lora_02": "old_enh.safetensors", "strength_02": 0.8,
                   "lora_03": "None", "strength_03": 1.0,
                   "lora_04": "None", "strength_04": 1.0,
                   "model": ["8", 0], "clip": ["1", 0]},
        "class_type": "Lora Loader Stack (rgthree)",
    },
    "10": {
        "inputs": {"filename_prefix": "original_prefix", "images": ["5", 0]},
        "class_type": "SaveImage",
    },
}


def test_find_lora_stack_node():
    node_id, node = find_lora_stack_node(SAMPLE_PROMPT)
    assert node_id == "15"
    assert node["class_type"] == "Lora Loader Stack (rgthree)"


def test_find_ksampler_node():
    node_id, node = find_ksampler_node(SAMPLE_PROMPT)
    assert node_id == "6"


def test_find_lora_stack_missing():
    prompt = {"1": {"inputs": {}, "class_type": "CLIPLoader"}}
    with pytest.raises(ValueError, match="No Lora Loader Stack"):
        find_lora_stack_node(prompt)


def test_apply_combination():
    prompt = copy.deepcopy(SAMPLE_PROMPT)
    style_lora = ("new_style.safetensors", 0.75)
    enhancement_loras = [
        ("detail.safetensors", 0.5),
        ("sharp.safetensors", 1.0),
    ]
    result = apply_combination(
        prompt,
        style_lora=style_lora,
        enhancement_loras=enhancement_loras,
        seed=99999,
        filename_prefix="grid/test_001",
    )
    lora_node = result["15"]["inputs"]
    assert lora_node["lora_01"] == "new_style.safetensors"
    assert lora_node["strength_01"] == 0.75
    assert lora_node["lora_02"] == "detail.safetensors"
    assert lora_node["strength_02"] == 0.5
    assert lora_node["lora_03"] == "sharp.safetensors"
    assert lora_node["strength_03"] == 1.0
    assert lora_node["lora_04"] == "None"
    assert result["6"]["inputs"]["seed"] == 99999
    assert result["10"]["inputs"]["filename_prefix"] == "grid/test_001"
    assert SAMPLE_PROMPT["15"]["inputs"]["lora_01"] == "old_style.safetensors"
