"""Tests for grid runner orchestration."""
import json
import os
from unittest.mock import patch, MagicMock
from PIL import Image, PngImagePlugin
import pytest
from lora_grid.grid_runner import run_grid


def _make_source_png(tmp_path):
    prompt = {
        "6": {"inputs": {"seed": 42, "steps": 8, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "normal",
                         "denoise": 1.0, "model": ["15", 0],
                         "positive": ["7", 0], "negative": ["4", 0],
                         "latent_image": ["3", 0]},
              "class_type": "KSampler"},
        "15": {"inputs": {"lora_01": "old.safetensors", "strength_01": 0.5,
                          "lora_02": "None", "strength_02": 1.0,
                          "model": ["8", 0], "clip": ["1", 0]},
               "class_type": "Lora Loader Stack (rgthree)"},
        "10": {"inputs": {"filename_prefix": "test", "images": ["5", 0]},
               "class_type": "SaveImage"},
    }
    img = Image.new("RGB", (64, 64))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(prompt))
    path = os.path.join(str(tmp_path), "source.png")
    img.save(path, pnginfo=info)
    return path


@patch("lora_grid.grid_runner.ComfyUIClient")
@patch("lora_grid.grid_runner.generate_contact_sheet")
def test_run_grid(mock_contact_sheet, mock_client_cls, tmp_path):
    source_png = _make_source_png(tmp_path)
    output_dir = os.path.join(str(tmp_path), "output")

    comfy_output = os.path.join(str(tmp_path), "comfy_output")
    os.makedirs(comfy_output)
    fake_img = Image.new("RGB", (64, 64))

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.submit_prompt.return_value = "prompt-1"

    def make_history(prompt_id):
        fname = f"{prompt_id}.png"
        fake_img.save(os.path.join(comfy_output, fname))
        return {prompt_id: {"outputs": {"10": {"images": [
            {"filename": fname, "subfolder": "", "type": "output"}
        ]}}}}

    mock_client.wait_for_completion.side_effect = make_history
    mock_contact_sheet.return_value = "/fake/sheet.html"

    config = {
        "workflow_source": {"image": source_png},
        "seed": "from_source",
        "style_loras": {"strength": 0.75, "items": ["style_a.safetensors"]},
        "enhancement_loras": [
            {"name": "detail.safetensors", "strengths": [0.0, 1.0]},
        ],
        "output": {"dir": output_dir, "prefix": "test"},
    }

    run_grid(config, comfy_output_dir=comfy_output)

    assert mock_client.submit_prompt.call_count == 2
    assert mock_client.wait_for_completion.call_count == 2
    assert mock_contact_sheet.called
