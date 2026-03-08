"""Tests for PNG metadata extraction."""
import json
import os
import tempfile
from PIL import Image, PngImagePlugin
import pytest
from lora_grid.metadata import extract_prompt_and_seed


def _make_test_png(prompt_data, tmp_path):
    """Create a test PNG with embedded ComfyUI metadata."""
    img = Image.new("RGB", (64, 64), color="red")
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(prompt_data))
    path = os.path.join(tmp_path, "test.png")
    img.save(path, pnginfo=info)
    return path


SAMPLE_PROMPT = {
    "6": {
        "inputs": {"seed": 12345, "steps": 8, "cfg": 1.0,
                   "sampler_name": "euler", "scheduler": "normal",
                   "denoise": 1.0, "model": ["15", 0],
                   "positive": ["7", 0], "negative": ["4", 0],
                   "latent_image": ["3", 0]},
        "class_type": "KSampler",
    },
    "15": {
        "inputs": {"lora_01": "style/test.safetensors", "strength_01": 0.75,
                   "lora_02": "None", "strength_02": 1.0,
                   "model": ["8", 0], "clip": ["1", 0]},
        "class_type": "Lora Loader Stack (rgthree)",
    },
}


def test_extract_prompt_and_seed(tmp_path):
    path = _make_test_png(SAMPLE_PROMPT, str(tmp_path))
    prompt, seed = extract_prompt_and_seed(path)
    assert prompt == SAMPLE_PROMPT
    assert seed == 12345


def test_extract_no_metadata(tmp_path):
    img = Image.new("RGB", (64, 64))
    path = os.path.join(str(tmp_path), "empty.png")
    img.save(path)
    with pytest.raises(ValueError, match="No prompt metadata"):
        extract_prompt_and_seed(path)


def test_extract_no_ksampler(tmp_path):
    prompt = {"1": {"inputs": {}, "class_type": "CLIPLoader"}}
    path = _make_test_png(prompt, str(tmp_path))
    prompt_data, seed = extract_prompt_and_seed(path)
    assert seed is None
