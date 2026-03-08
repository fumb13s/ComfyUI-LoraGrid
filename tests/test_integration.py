"""Integration test for the full grid pipeline."""
import json
import os
from unittest.mock import patch, MagicMock

import yaml
from PIL import Image, PngImagePlugin

from lora_grid.grid_runner import run_grid


def _make_source_png(tmp_path):
    prompt = {
        "1": {"inputs": {"clip_name": "clip.safetensors", "type": "lumina2",
                         "device": "default"}, "class_type": "CLIPLoader"},
        "6": {"inputs": {"seed": 42, "steps": 8, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "normal",
                         "denoise": 1.0, "model": ["15", 0],
                         "positive": ["7", 0], "negative": ["4", 0],
                         "latent_image": ["3", 0]},
              "class_type": "KSampler"},
        "15": {"inputs": {"lora_01": "old.safetensors", "strength_01": 0.5,
                          "lora_02": "None", "strength_02": 1.0,
                          "lora_03": "None", "strength_03": 1.0,
                          "lora_04": "None", "strength_04": 1.0,
                          "model": ["8", 0], "clip": ["1", 0]},
               "class_type": "Lora Loader Stack (rgthree)"},
        "10": {"inputs": {"filename_prefix": "test", "images": ["5", 0]},
               "class_type": "SaveImage"},
    }
    img = Image.new("RGB", (256, 256), color="red")
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(prompt))
    path = os.path.join(str(tmp_path), "source.png")
    img.save(path, pnginfo=info)
    return path


@patch("lora_grid.grid_runner.ComfyUIClient")
def test_full_pipeline(mock_client_cls, tmp_path):
    source_png = _make_source_png(tmp_path)
    output_dir = os.path.join(str(tmp_path), "output")
    comfy_output = os.path.join(str(tmp_path), "comfy_output")
    os.makedirs(comfy_output)

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client

    call_count = [0]
    def mock_submit(prompt_data):
        call_count[0] += 1
        pid = f"prompt-{call_count[0]}"
        # Create a fake output image in comfy_output
        fake_prefix = prompt_data["10"]["inputs"]["filename_prefix"]
        fname = f"{os.path.basename(fake_prefix)}_00001_.png"
        subfolder = os.path.dirname(fake_prefix)
        full_dir = os.path.join(comfy_output, subfolder)
        os.makedirs(full_dir, exist_ok=True)
        Image.new("RGB", (256, 256)).save(os.path.join(full_dir, fname))
        mock_client.wait_for_completion.return_value = {
            pid: {"outputs": {"10": {"images": [
                {"filename": fname, "subfolder": subfolder, "type": "output"}
            ]}}}
        }
        return pid

    mock_client.submit_prompt.side_effect = mock_submit

    config = {
        "workflow_source": {"image": source_png},
        "seed": "from_source",
        "style_loras": {
            "strength": 0.75,
            "items": ["style_a.safetensors", "style_b.safetensors"],
        },
        "enhancement_loras": [
            {"name": "detail.safetensors", "strengths": [0.0, 1.0]},
        ],
        "output": {"dir": output_dir, "prefix": "test"},
    }

    run_grid(config, comfy_output_dir=comfy_output)

    # 2 styles x 2 strengths = 4 submissions
    assert mock_client.submit_prompt.call_count == 4

    # Check contact sheet was generated
    html_files = [f for f in os.listdir(output_dir) if f.endswith(".html")]
    assert len(html_files) == 1

    # Check images were collected
    png_files = [f for f in os.listdir(output_dir) if f.endswith(".png")]
    assert len(png_files) == 4
