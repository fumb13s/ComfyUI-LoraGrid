# LoRA Grid Search Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Two CLI scripts that automate LoRA grid search in ComfyUI — a config generator with interactive file picking and a grid runner that submits jobs and produces HTML contact sheets.

**Architecture:** Config generator (`lora_grid_config.py`) uses InquirerPy to interactively build a YAML config. Grid runner (`lora_grid_run.py`) reads the config, extracts the workflow from a source PNG, generates all LoRA combinations, submits each to ComfyUI's HTTP API, and produces HTML contact sheets with thumbnails.

**Tech Stack:** Python 3.10+, InquirerPy, PyYAML, Pillow, requests, websocket-client

---

## Task 1: Project scaffolding and dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `lora_grid/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "comfyui-lora-grid"
version = "0.1.0"
description = "LoRA grid search automation for ComfyUI"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "InquirerPy>=0.3.4",
    "PyYAML>=6.0",
    "Pillow>=10.0",
    "requests>=2.31",
    "websocket-client>=1.6",
]

[project.scripts]
lora-grid-config = "lora_grid.config_generator:main"
lora-grid-run = "lora_grid.grid_runner:main"
```

**Step 2: Create requirements.txt**

```
InquirerPy>=0.3.4
PyYAML>=6.0
Pillow>=10.0
requests>=2.31
websocket-client>=1.6
```

**Step 3: Create package init**

```python
"""ComfyUI LoRA Grid Search automation."""
```

**Step 4: Commit**

```bash
git add pyproject.toml requirements.txt lora_grid/__init__.py
git commit -m "Scaffold project with dependencies"
```

---

## Task 2: PNG metadata extraction module

**Files:**
- Create: `lora_grid/metadata.py`
- Create: `tests/test_metadata.py`

This module reads prompt JSON and seed from a ComfyUI-generated PNG file. Shared by both the config generator and the grid runner.

**Step 1: Write the failing test**

```python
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
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_metadata.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Extract ComfyUI prompt metadata from PNG files."""
import json
from PIL import Image


def extract_prompt_and_seed(png_path):
    """Read prompt JSON and seed from a ComfyUI-generated PNG.

    Args:
        png_path: Path to PNG file with embedded ComfyUI metadata.

    Returns:
        Tuple of (prompt_dict, seed) where seed may be None if no KSampler found.

    Raises:
        ValueError: If no prompt metadata found in the PNG.
    """
    with Image.open(png_path) as img:
        info = img.info or {}

    prompt_raw = info.get("prompt")
    if not prompt_raw:
        raise ValueError(f"No prompt metadata found in {png_path}")

    prompt = json.loads(prompt_raw)

    seed = None
    for node_data in prompt.values():
        if node_data.get("class_type") in ("KSampler", "KSamplerAdvanced"):
            inputs = node_data.get("inputs", {})
            seed = inputs.get("seed") or inputs.get("noise_seed")
            break

    return prompt, seed
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_metadata.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/metadata.py tests/test_metadata.py
git commit -m "Add PNG metadata extraction module"
```

---

## Task 3: Workflow manipulation module

**Files:**
- Create: `lora_grid/workflow.py`
- Create: `tests/test_workflow.py`

This module finds target nodes in a prompt and modifies LoRA slots and seed.

**Step 1: Write the failing tests**

```python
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
    # Check slot 1 = style
    lora_node = result["15"]["inputs"]
    assert lora_node["lora_01"] == "new_style.safetensors"
    assert lora_node["strength_01"] == 0.75
    # Check slots 2-3 = enhancements
    assert lora_node["lora_02"] == "detail.safetensors"
    assert lora_node["strength_02"] == 0.5
    assert lora_node["lora_03"] == "sharp.safetensors"
    assert lora_node["strength_03"] == 1.0
    # Check remaining slots cleared
    assert lora_node["lora_04"] == "None"
    # Check seed pinned
    assert result["6"]["inputs"]["seed"] == 99999
    # Check filename prefix
    assert result["10"]["inputs"]["filename_prefix"] == "grid/test_001"
    # Check original not mutated
    assert SAMPLE_PROMPT["15"]["inputs"]["lora_01"] == "old_style.safetensors"
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_workflow.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Manipulate ComfyUI prompt workflows for LoRA grid search."""
import copy

LORA_STACK_CLASS_TYPES = (
    "Lora Loader Stack (rgthree)",
    "Power Lora Loader (rgthree)",
)

KSAMPLER_CLASS_TYPES = ("KSampler", "KSamplerAdvanced", "SamplerCustom")

MAX_LORA_SLOTS = 19


def find_lora_stack_node(prompt):
    """Find the rgthree Lora Loader Stack node in a prompt.

    Returns:
        Tuple of (node_id, node_data).

    Raises:
        ValueError: If no Lora Loader Stack node found.
    """
    for node_id, node_data in prompt.items():
        if node_data.get("class_type") in LORA_STACK_CLASS_TYPES:
            return node_id, node_data
    raise ValueError("No Lora Loader Stack node found in workflow")


def find_ksampler_node(prompt):
    """Find the KSampler node in a prompt.

    Returns:
        Tuple of (node_id, node_data).

    Raises:
        ValueError: If no KSampler node found.
    """
    for node_id, node_data in prompt.items():
        if node_data.get("class_type") in KSAMPLER_CLASS_TYPES:
            return node_id, node_data
    raise ValueError("No KSampler node found in workflow")


def apply_combination(prompt, style_lora, enhancement_loras, seed, filename_prefix):
    """Apply a LoRA combination to a prompt, returning a modified copy.

    Args:
        prompt: Original prompt dict (not mutated).
        style_lora: Tuple of (lora_name, strength) for slot 1.
        enhancement_loras: List of (lora_name, strength) tuples for slots 2+.
        seed: Seed value to pin on KSampler.
        filename_prefix: Prefix for SaveImage node.

    Returns:
        New prompt dict with the combination applied.
    """
    result = copy.deepcopy(prompt)

    lora_node_id, _ = find_lora_stack_node(result)
    ksampler_node_id, _ = find_ksampler_node(result)

    lora_inputs = result[lora_node_id]["inputs"]

    # Slot 1: style LoRA
    lora_inputs["lora_01"] = style_lora[0]
    lora_inputs["strength_01"] = style_lora[1]

    # Slots 2+: enhancement LoRAs
    for i, (lora_name, strength) in enumerate(enhancement_loras, start=2):
        lora_inputs[f"lora_{i:02d}"] = lora_name
        lora_inputs[f"strength_{i:02d}"] = strength

    # Clear remaining slots
    next_slot = len(enhancement_loras) + 2
    for i in range(next_slot, MAX_LORA_SLOTS + 1):
        key = f"lora_{i:02d}"
        if key in lora_inputs:
            lora_inputs[key] = "None"

    # Pin seed
    result[ksampler_node_id]["inputs"]["seed"] = seed

    # Set filename prefix
    for node_data in result.values():
        if node_data.get("class_type") == "SaveImage":
            node_data["inputs"]["filename_prefix"] = filename_prefix

    return result
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_workflow.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/workflow.py tests/test_workflow.py
git commit -m "Add workflow manipulation module"
```

---

## Task 4: Combination generator module

**Files:**
- Create: `lora_grid/combinations.py`
- Create: `tests/test_combinations.py`

Generates all combinations (cartesian product) from style LoRAs and enhancement LoRA strength values.

**Step 1: Write the failing tests**

```python
"""Tests for combination generation."""
from lora_grid.combinations import generate_combinations


def test_single_style_single_enhancement():
    styles = ["style_a.safetensors"]
    enhancements = [
        {"name": "detail.safetensors", "strengths": [0.0, 0.5, 1.0]},
    ]
    combos = list(generate_combinations(styles, enhancements, style_strength=0.75))
    assert len(combos) == 3
    assert combos[0] == {
        "style_lora": ("style_a.safetensors", 0.75),
        "enhancement_loras": [("detail.safetensors", 0.0)],
    }
    assert combos[2]["enhancement_loras"] == [("detail.safetensors", 1.0)]


def test_multi_style_multi_enhancement():
    styles = ["style_a.safetensors", "style_b.safetensors"]
    enhancements = [
        {"name": "detail.safetensors", "strengths": [0.0, 1.0]},
        {"name": "sharp.safetensors", "strengths": [0.5, 1.0]},
    ]
    combos = list(generate_combinations(styles, enhancements, style_strength=0.75))
    # 2 styles x 2 detail strengths x 2 sharp strengths = 8
    assert len(combos) == 8
    # First combo: style_a, detail 0.0, sharp 0.5
    assert combos[0]["style_lora"] == ("style_a.safetensors", 0.75)
    assert combos[0]["enhancement_loras"] == [
        ("detail.safetensors", 0.0),
        ("sharp.safetensors", 0.5),
    ]


def test_no_enhancements():
    styles = ["style_a.safetensors"]
    combos = list(generate_combinations(styles, [], style_strength=0.75))
    assert len(combos) == 1
    assert combos[0]["enhancement_loras"] == []


def test_combination_count():
    styles = ["a.safetensors", "b.safetensors", "c.safetensors"]
    enhancements = [
        {"name": "d.safetensors", "strengths": [0.0, 0.5, 1.0, 1.5]},
        {"name": "e.safetensors", "strengths": [0.0, 0.5, 1.0]},
    ]
    combos = list(generate_combinations(styles, enhancements, style_strength=0.75))
    assert len(combos) == 3 * 4 * 3  # 36
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_combinations.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Generate LoRA combinations for grid search."""
import itertools


def generate_combinations(style_loras, enhancement_loras, style_strength):
    """Generate all LoRA combinations as a cartesian product.

    Args:
        style_loras: List of style LoRA filenames.
        enhancement_loras: List of dicts with "name" and "strengths" keys.
        style_strength: Fixed strength for all style LoRAs.

    Yields:
        Dict with "style_lora" (name, strength) and "enhancement_loras" [(name, strength), ...].
    """
    if not enhancement_loras:
        for style in style_loras:
            yield {
                "style_lora": (style, style_strength),
                "enhancement_loras": [],
            }
        return

    # Build list of (name, strength) options per enhancement LoRA
    enh_options = []
    for enh in enhancement_loras:
        enh_options.append([(enh["name"], s) for s in enh["strengths"]])

    for style in style_loras:
        for enh_combo in itertools.product(*enh_options):
            yield {
                "style_lora": (style, style_strength),
                "enhancement_loras": list(enh_combo),
            }
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_combinations.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/combinations.py tests/test_combinations.py
git commit -m "Add combination generator module"
```

---

## Task 5: Config loading and LoRA folder scanning

**Files:**
- Create: `lora_grid/config.py`
- Create: `tests/test_config.py`

Loads the YAML config and resolves LoRA paths (expanding folder scans).

**Step 1: Write the failing tests**

```python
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
    # Create fake lora files
    lora_dir = os.path.join(str(tmp_path), "styles")
    os.makedirs(lora_dir)
    for name in ["a.safetensors", "b.safetensors", "readme.txt"]:
        open(os.path.join(lora_dir, name), "w").close()
    config = {"folder": "styles", "recursive": False}
    result = resolve_style_loras(config, loras_base_dir=str(tmp_path))
    assert sorted(result) == ["styles/a.safetensors", "styles/b.safetensors"]


def test_resolve_style_loras_recursive(tmp_path):
    # Create nested lora files
    sub = os.path.join(str(tmp_path), "styles", "sub")
    os.makedirs(sub)
    open(os.path.join(str(tmp_path), "styles", "a.safetensors"), "w").close()
    open(os.path.join(sub, "b.safetensors"), "w").close()
    config = {"folder": "styles", "recursive": True}
    result = resolve_style_loras(config, loras_base_dir=str(tmp_path))
    assert sorted(result) == ["styles/a.safetensors", "styles/sub/b.safetensors"]
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_config.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Load and validate grid search config."""
import os
import yaml


def load_config(config_path):
    """Load and return grid search config from YAML file.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Config dictionary.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def resolve_style_loras(style_config, loras_base_dir):
    """Resolve style LoRA list from config.

    If "items" is specified, return them directly.
    If "folder" is specified, scan for .safetensors files.

    Args:
        style_config: The style_loras section of the config.
        loras_base_dir: Base directory for LoRA files.

    Returns:
        List of LoRA paths relative to loras_base_dir.
    """
    if "items" in style_config:
        return list(style_config["items"])

    folder = style_config["folder"]
    recursive = style_config.get("recursive", False)
    abs_folder = os.path.join(loras_base_dir, folder)

    loras = []
    if recursive:
        for root, _, files in os.walk(abs_folder):
            for f in sorted(files):
                if f.endswith(".safetensors"):
                    rel = os.path.relpath(os.path.join(root, f), loras_base_dir)
                    loras.append(rel)
    else:
        for f in sorted(os.listdir(abs_folder)):
            if f.endswith(".safetensors"):
                loras.append(os.path.join(folder, f))

    return loras
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_config.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/config.py tests/test_config.py
git commit -m "Add config loading and LoRA folder scanning"
```

---

## Task 6: ComfyUI API client

**Files:**
- Create: `lora_grid/comfy_api.py`
- Create: `tests/test_comfy_api.py`

Client that submits prompts to ComfyUI and polls for completion.

**Step 1: Write the failing tests**

```python
"""Tests for ComfyUI API client."""
import json
from unittest.mock import patch, MagicMock
import pytest
from lora_grid.comfy_api import ComfyUIClient


@patch("lora_grid.comfy_api.requests")
def test_submit_prompt(mock_requests):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"prompt_id": "abc-123", "number": 1}
    mock_requests.post.return_value = mock_resp

    client = ComfyUIClient("http://localhost:8188")
    prompt_id = client.submit_prompt({"1": {"inputs": {}, "class_type": "Test"}})
    assert prompt_id == "abc-123"
    mock_requests.post.assert_called_once()


@patch("lora_grid.comfy_api.requests")
def test_get_history(mock_requests):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "abc-123": {"outputs": {"10": {"images": [{"filename": "test.png", "subfolder": "", "type": "output"}]}}}
    }
    mock_requests.get.return_value = mock_resp

    client = ComfyUIClient("http://localhost:8188")
    history = client.get_history("abc-123")
    assert "abc-123" in history


@patch("lora_grid.comfy_api.requests")
def test_wait_for_completion(mock_requests):
    # First call: empty history (not done), second call: has result
    mock_resp_empty = MagicMock()
    mock_resp_empty.status_code = 200
    mock_resp_empty.json.return_value = {}

    mock_resp_done = MagicMock()
    mock_resp_done.status_code = 200
    mock_resp_done.json.return_value = {
        "abc-123": {"outputs": {"10": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}
    }

    mock_requests.get.side_effect = [mock_resp_empty, mock_resp_done]

    client = ComfyUIClient("http://localhost:8188")
    result = client.wait_for_completion("abc-123", poll_interval=0.01)
    assert "abc-123" in result
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_comfy_api.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""ComfyUI HTTP API client."""
import time
import requests


class ComfyUIClient:
    """Client for ComfyUI's HTTP API."""

    def __init__(self, base_url="http://localhost:8188"):
        self.base_url = base_url.rstrip("/")

    def submit_prompt(self, prompt):
        """Submit a prompt to ComfyUI for execution.

        Args:
            prompt: Prompt dict (node graph).

        Returns:
            prompt_id string.

        Raises:
            RuntimeError: If submission fails.
        """
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": prompt},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to submit prompt: {resp.status_code} {resp.text}")
        return resp.json()["prompt_id"]

    def get_history(self, prompt_id):
        """Get execution history for a prompt_id.

        Returns:
            History dict (empty if not yet complete).
        """
        resp = requests.get(f"{self.base_url}/history/{prompt_id}")
        resp.raise_for_status()
        return resp.json()

    def wait_for_completion(self, prompt_id, poll_interval=1.0, timeout=600):
        """Poll until a prompt completes.

        Args:
            prompt_id: The prompt ID to wait for.
            poll_interval: Seconds between polls.
            timeout: Max seconds to wait.

        Returns:
            History dict for the completed prompt.

        Raises:
            TimeoutError: If prompt doesn't complete within timeout.
        """
        start = time.time()
        while time.time() - start < timeout:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                return history
            time.sleep(poll_interval)
        raise TimeoutError(f"Prompt {prompt_id} did not complete within {timeout}s")
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_comfy_api.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/comfy_api.py tests/test_comfy_api.py
git commit -m "Add ComfyUI API client with polling"
```

---

## Task 7: HTML contact sheet generator

**Files:**
- Create: `lora_grid/contact_sheet.py`
- Create: `tests/test_contact_sheet.py`

Generates HTML contact sheets with thumbnails and labels.

**Step 1: Write the failing tests**

```python
"""Tests for HTML contact sheet generation."""
import os
from PIL import Image
from lora_grid.contact_sheet import generate_contact_sheet, generate_thumbnail


def test_generate_thumbnail(tmp_path):
    img = Image.new("RGB", (1024, 1024), color="blue")
    src = os.path.join(str(tmp_path), "full.png")
    img.save(src)
    thumb_path = generate_thumbnail(src, str(tmp_path), max_size=256)
    assert os.path.exists(thumb_path)
    with Image.open(thumb_path) as thumb:
        assert max(thumb.size) <= 256


def test_generate_contact_sheet(tmp_path):
    # Create fake grid images
    images_dir = os.path.join(str(tmp_path), "images")
    os.makedirs(images_dir)
    grid_data = []
    for style in ["style_a", "style_b"]:
        for strength in [0.0, 0.5, 1.0]:
            fname = f"{style}_detail-{strength}.png"
            img = Image.new("RGB", (256, 256), color="green")
            path = os.path.join(images_dir, fname)
            img.save(path)
            grid_data.append({
                "image_path": path,
                "style_lora": style,
                "enhancement_loras": [("detail.safetensors", strength)],
            })

    html_path = generate_contact_sheet(
        grid_data=grid_data,
        output_dir=str(tmp_path),
        prefix="test_grid",
        row_key="style_lora",
        col_keys=[("detail.safetensors",)],
        thumbnail_size=128,
    )
    assert os.path.exists(html_path)
    with open(html_path) as f:
        html = f.read()
    assert "style_a" in html
    assert "style_b" in html
    assert "detail.safetensors" in html
    assert "<img" in html
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_contact_sheet.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Generate HTML contact sheets for LoRA grid search results."""
import os
from html import escape
from PIL import Image


def generate_thumbnail(image_path, thumb_dir, max_size=256):
    """Create a thumbnail for an image.

    Args:
        image_path: Path to source image.
        thumb_dir: Directory to save thumbnail.
        max_size: Maximum dimension of thumbnail.

    Returns:
        Path to thumbnail file.
    """
    os.makedirs(thumb_dir, exist_ok=True)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    thumb_path = os.path.join(thumb_dir, f"{name}_thumb{ext}")

    with Image.open(image_path) as img:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
        img.save(thumb_path)

    return thumb_path


def _format_lora_name(lora_path):
    """Extract a short display name from a LoRA path."""
    basename = os.path.basename(lora_path)
    name, _ = os.path.splitext(basename)
    return name


def generate_contact_sheet(grid_data, output_dir, prefix, row_key, col_keys, thumbnail_size=256):
    """Generate an HTML contact sheet from grid search results.

    Args:
        grid_data: List of dicts with "image_path", "style_lora", "enhancement_loras".
        output_dir: Directory to write HTML and thumbnails.
        prefix: Filename prefix for the HTML file.
        row_key: Key for row grouping ("style_lora").
        col_keys: List of tuples identifying column dimensions.
        thumbnail_size: Max thumbnail dimension.

    Returns:
        Path to the generated HTML file.
    """
    thumb_dir = os.path.join(output_dir, f"{prefix}_thumbs")
    os.makedirs(thumb_dir, exist_ok=True)

    # Group by row (style) and columns (enhancement strength combos)
    rows = {}
    col_values = set()
    for entry in grid_data:
        row_label = _format_lora_name(entry["style_lora"])
        col_label = ", ".join(
            f"{_format_lora_name(name)}: {strength}"
            for name, strength in entry["enhancement_loras"]
        ) or "no enhancement"
        col_values.add(col_label)
        rows.setdefault(row_label, {})[col_label] = entry["image_path"]

    col_values = sorted(col_values)
    row_labels = sorted(rows.keys())

    # Generate thumbnails and build HTML
    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        f"<title>{escape(prefix)} - LoRA Grid Search</title>",
        "<style>",
        "body { font-family: sans-serif; background: #1a1a1a; color: #e0e0e0; padding: 20px; }",
        "h1 { text-align: center; }",
        "table { border-collapse: collapse; margin: 20px auto; }",
        "th, td { border: 1px solid #444; padding: 8px; text-align: center; vertical-align: top; }",
        "th { background: #2a2a2a; font-size: 12px; max-width: 150px; word-wrap: break-word; }",
        "td img { cursor: pointer; border-radius: 4px; transition: transform 0.2s; }",
        "td img:hover { transform: scale(1.05); }",
        ".row-header { font-weight: bold; font-size: 12px; max-width: 120px; word-wrap: break-word; }",
        "</style>",
        "</head><body>",
        f"<h1>{escape(prefix)} - LoRA Grid Search</h1>",
        "<table>",
        "<tr><th></th>",
    ]

    for col in col_values:
        html_parts.append(f"<th>{escape(col)}</th>")
    html_parts.append("</tr>")

    for row_label in row_labels:
        html_parts.append(f'<tr><td class="row-header">{escape(row_label)}</td>')
        for col_label in col_values:
            image_path = rows[row_label].get(col_label)
            if image_path and os.path.exists(image_path):
                thumb_path = generate_thumbnail(image_path, thumb_dir, max_size=thumbnail_size)
                rel_thumb = os.path.relpath(thumb_path, output_dir)
                rel_full = os.path.relpath(image_path, output_dir)
                html_parts.append(
                    f'<td><a href="{escape(rel_full)}" target="_blank">'
                    f'<img src="{escape(rel_thumb)}" width="{thumbnail_size}"></a></td>'
                )
            else:
                html_parts.append("<td>-</td>")
        html_parts.append("</tr>")

    html_parts.extend(["</table>", "</body></html>"])

    html_path = os.path.join(output_dir, f"{prefix}_contact_sheet.html")
    with open(html_path, "w") as f:
        f.write("\n".join(html_parts))

    return html_path
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_contact_sheet.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/contact_sheet.py tests/test_contact_sheet.py
git commit -m "Add HTML contact sheet generator"
```

---

## Task 8: Grid runner script

**Files:**
- Create: `lora_grid/grid_runner.py`
- Create: `tests/test_grid_runner.py`

Main orchestrator: loads config, generates combinations, submits jobs, collects results, generates contact sheets.

**Step 1: Write the failing test**

```python
"""Tests for grid runner orchestration."""
import json
import os
import textwrap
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

    # Create fake output images that ComfyUI would produce
    comfy_output = os.path.join(str(tmp_path), "comfy_output")
    os.makedirs(comfy_output)
    fake_img = Image.new("RGB", (64, 64))

    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    mock_client.submit_prompt.return_value = "prompt-1"

    # Simulate history returning output images
    def make_history(prompt_id):
        # Create a fake output image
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
```

**Step 2: Run test to verify it fails**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_grid_runner.py -v`
Expected: FAIL (module not found)

**Step 3: Write implementation**

```python
"""Grid runner: orchestrates LoRA grid search execution."""
import argparse
import os
import shutil
import sys

from .comfy_api import ComfyUIClient
from .combinations import generate_combinations
from .config import load_config, resolve_style_loras
from .contact_sheet import generate_contact_sheet
from .metadata import extract_prompt_and_seed
from .workflow import apply_combination


def run_grid(config, comfy_url="http://localhost:8188", comfy_output_dir=None):
    """Execute a full LoRA grid search.

    Args:
        config: Parsed config dict.
        comfy_url: ComfyUI server URL.
        comfy_output_dir: ComfyUI's output directory (for collecting images).
    """
    # Extract workflow from source image
    source_image = config["workflow_source"]["image"]
    prompt, source_seed = extract_prompt_and_seed(source_image)

    # Resolve seed
    seed = config.get("seed", "from_source")
    if seed == "from_source":
        if source_seed is None:
            raise ValueError("No seed found in source image and seed is 'from_source'")
        seed = source_seed

    # Resolve style LoRAs
    style_config = config["style_loras"]
    # For folder-based resolution we need the loras base dir
    # Default: detect from ComfyUI's extra_model_paths or use a sensible default
    loras_base_dir = config.get("loras_base_dir", "")
    style_loras = resolve_style_loras(style_config, loras_base_dir)
    style_strength = style_config.get("strength", 0.75)

    enhancement_loras = config.get("enhancement_loras", [])

    # Generate all combinations
    combinations = list(generate_combinations(style_loras, enhancement_loras, style_strength))

    output_dir = config["output"]["dir"]
    prefix = config["output"].get("prefix", "grid")
    os.makedirs(output_dir, exist_ok=True)

    total = len(combinations)
    print(f"Running {total} combinations...")

    client = ComfyUIClient(comfy_url)
    grid_data = []

    for i, combo in enumerate(combinations):
        # Build filename from combination
        style_name = os.path.splitext(os.path.basename(combo["style_lora"][0]))[0]
        enh_parts = "_".join(
            f"{os.path.splitext(os.path.basename(name))[0]}-{strength}"
            for name, strength in combo["enhancement_loras"]
        )
        combo_name = f"{style_name}_{enh_parts}" if enh_parts else style_name
        filename_prefix = f"{prefix}/{combo_name}"

        modified_prompt = apply_combination(
            prompt,
            style_lora=combo["style_lora"],
            enhancement_loras=combo["enhancement_loras"],
            seed=seed,
            filename_prefix=filename_prefix,
        )

        print(f"[{i+1}/{total}] {combo_name}")
        prompt_id = client.submit_prompt(modified_prompt)
        history = client.wait_for_completion(prompt_id)

        # Collect output image paths
        prompt_history = history[prompt_id]
        for node_output in prompt_history.get("outputs", {}).values():
            for image_info in node_output.get("images", []):
                fname = image_info["filename"]
                subfolder = image_info.get("subfolder", "")
                if comfy_output_dir:
                    src_path = os.path.join(comfy_output_dir, subfolder, fname)
                    dst_path = os.path.join(output_dir, f"{combo_name}.png")
                    if os.path.exists(src_path):
                        shutil.copy2(src_path, dst_path)
                        grid_data.append({
                            "image_path": dst_path,
                            "style_lora": combo["style_lora"][0],
                            "enhancement_loras": combo["enhancement_loras"],
                        })

    # Generate contact sheet
    if grid_data:
        col_keys = [(enh["name"],) for enh in enhancement_loras]
        html_path = generate_contact_sheet(
            grid_data=grid_data,
            output_dir=output_dir,
            prefix=prefix,
            row_key="style_lora",
            col_keys=col_keys,
        )
        print(f"Contact sheet: {html_path}")
    else:
        print("No images collected — skipping contact sheet.")


def main():
    parser = argparse.ArgumentParser(description="Run LoRA grid search")
    parser.add_argument("config", help="Path to grid search YAML config")
    parser.add_argument("--comfy-url", default="http://localhost:8188", help="ComfyUI server URL")
    parser.add_argument("--comfy-output-dir", help="ComfyUI output directory")
    parser.add_argument("--loras-base-dir", help="Base directory for LoRA files")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.loras_base_dir:
        config["loras_base_dir"] = args.loras_base_dir
    run_grid(config, comfy_url=args.comfy_url, comfy_output_dir=args.comfy_output_dir)


if __name__ == "__main__":
    main()
```

**Step 4: Run test to verify it passes**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_grid_runner.py -v`
Expected: all PASS

**Step 5: Commit**

```bash
git add lora_grid/grid_runner.py tests/test_grid_runner.py
git commit -m "Add grid runner orchestration script"
```

---

## Task 9: Interactive config generator

**Files:**
- Create: `lora_grid/config_generator.py`

Interactive CLI using InquirerPy. This task has no automated tests — it's a TUI that requires manual testing.

**Step 1: Write implementation**

```python
"""Interactive config generator for LoRA grid search."""
import argparse
import os
import sys

import yaml
from InquirerPy import inquirer
from InquirerPy.base.control import Choice

from .metadata import extract_prompt_and_seed


def _scan_loras(base_dir, folder, recursive=False):
    """Scan a folder for .safetensors files."""
    abs_folder = os.path.join(base_dir, folder)
    loras = []
    if recursive:
        for root, _, files in os.walk(abs_folder):
            for f in sorted(files):
                if f.endswith(".safetensors"):
                    rel = os.path.relpath(os.path.join(root, f), base_dir)
                    loras.append(rel)
    else:
        if os.path.isdir(abs_folder):
            for f in sorted(os.listdir(abs_folder)):
                if f.endswith(".safetensors"):
                    loras.append(os.path.join(folder, f))
    return loras


def _browse_directory(base_dir, current="", select_mode="folder"):
    """Interactive directory browser rooted at base_dir.

    Args:
        base_dir: Root directory.
        current: Current subdirectory relative to base_dir.
        select_mode: "folder" to select directories, "file" to select files.

    Returns:
        Selected path relative to base_dir, or None if cancelled.
    """
    while True:
        abs_current = os.path.join(base_dir, current) if current else base_dir
        entries = sorted(os.listdir(abs_current))

        choices = []
        if current:
            choices.append(Choice(value="..", name=".. (parent directory)"))
        if select_mode == "folder":
            choices.append(Choice(value="__SELECT__", name=f">> Select this folder: {current or '/'}"))

        for entry in entries:
            full = os.path.join(abs_current, entry)
            if os.path.isdir(full):
                choices.append(Choice(value=f"dir:{entry}", name=f"[DIR] {entry}"))
            elif select_mode == "file" and entry.endswith(".safetensors"):
                choices.append(Choice(value=f"file:{entry}", name=entry))

        if not choices:
            print("  (empty directory)")
            return None

        result = inquirer.fuzzy(
            message=f"Navigate: {current or '/'}",
            choices=choices,
        ).execute()

        if result is None:
            return None
        elif result == "..":
            current = os.path.dirname(current)
        elif result == "__SELECT__":
            return current
        elif result.startswith("dir:"):
            dirname = result[4:]
            current = os.path.join(current, dirname) if current else dirname
        elif result.startswith("file:"):
            filename = result[5:]
            return os.path.join(current, filename) if current else filename


def _ask_strength_range():
    """Ask for a strength range (start, end, step)."""
    start = float(inquirer.text(message="Start strength:", default="0.0").execute())
    end = float(inquirer.text(message="End strength:", default="1.5").execute())
    step = float(inquirer.text(message="Step:", default="0.5").execute())

    strengths = []
    val = start
    while val <= end + 1e-9:
        strengths.append(round(val, 4))
        val += step
    return strengths


def generate_config(loras_base_dir):
    """Interactively generate a grid search config.

    Args:
        loras_base_dir: Base directory for LoRA model files.

    Returns:
        Config dict.
    """
    # 1. Source image
    source_image = inquirer.filepath(
        message="Source image (PNG with ComfyUI metadata):",
        validate=lambda p: os.path.isfile(p) and p.endswith(".png"),
    ).execute()

    prompt, source_seed = extract_prompt_and_seed(source_image)
    print(f"  Found seed: {source_seed}")

    # 2. Style LoRAs
    style_mode = inquirer.select(
        message="Style LoRAs source:",
        choices=[
            Choice(value="folder", name="Scan a folder"),
            Choice(value="pick", name="Pick individual files"),
        ],
    ).execute()

    style_config = {}
    if style_mode == "folder":
        folder = _browse_directory(loras_base_dir, select_mode="folder")
        if folder is None:
            print("No folder selected, aborting.")
            sys.exit(1)
        recursive = inquirer.confirm(message="Include subfolders?", default=True).execute()
        found = _scan_loras(loras_base_dir, folder, recursive)
        print(f"  Found {len(found)} LoRA files")
        for lora in found:
            print(f"    {lora}")
        style_config["folder"] = folder
        style_config["recursive"] = recursive
    else:
        items = []
        while True:
            lora = _browse_directory(loras_base_dir, select_mode="file")
            if lora:
                items.append(lora)
                print(f"  Added: {lora}")
            if not inquirer.confirm(message="Add another style LoRA?", default=True).execute():
                break
        style_config["items"] = items

    # 3. Style strength
    style_strength = float(inquirer.text(message="Style LoRA strength:", default="0.75").execute())
    style_config["strength"] = style_strength

    # 4. Enhancement LoRAs
    enhancement_loras = []
    while True:
        add = inquirer.confirm(
            message="Add an enhancement LoRA?" if not enhancement_loras else "Add another enhancement LoRA?",
            default=True if not enhancement_loras else False,
        ).execute()
        if not add:
            break

        lora = _browse_directory(loras_base_dir, select_mode="file")
        if not lora:
            continue
        print(f"  Selected: {lora}")
        strengths = _ask_strength_range()
        print(f"  Strengths: {strengths}")
        enhancement_loras.append({"name": lora, "strengths": strengths})

    # 5. Seed
    seed_choice = inquirer.select(
        message="Seed:",
        choices=[
            Choice(value="from_source", name=f"Use source image seed ({source_seed})"),
            Choice(value="custom", name="Enter custom seed"),
        ],
    ).execute()
    seed = "from_source"
    if seed_choice == "custom":
        seed = int(inquirer.text(message="Seed value:").execute())

    # 6. Output
    default_output = os.path.join(os.path.dirname(source_image), "grid_search")
    output_dir = inquirer.text(message="Output directory:", default=default_output).execute()
    prefix = inquirer.text(message="Output prefix:", default="grid").execute()

    config = {
        "workflow_source": {"image": source_image},
        "seed": seed,
        "style_loras": style_config,
        "enhancement_loras": enhancement_loras,
        "output": {"dir": output_dir, "prefix": prefix},
    }

    # 7. Show summary
    style_loras = style_config.get("items", [])
    if "folder" in style_config:
        style_loras = _scan_loras(loras_base_dir, style_config["folder"],
                                   style_config.get("recursive", False))

    total = len(style_loras)
    for enh in enhancement_loras:
        total *= len(enh["strengths"])

    print(f"\n  Style LoRAs: {len(style_loras)}")
    for enh in enhancement_loras:
        print(f"  Enhancement: {enh['name']} x {len(enh['strengths'])} strengths")
    print(f"  Total combinations: {total}")

    return config


def main():
    parser = argparse.ArgumentParser(description="Generate LoRA grid search config")
    parser.add_argument("--loras-dir", required=True, help="Base directory for LoRA files")
    parser.add_argument("--output", "-o", default="lora_grid.yaml", help="Output YAML path")
    args = parser.parse_args()

    config = generate_config(args.loras_dir)

    with open(args.output, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    print(f"\nConfig saved to: {args.output}")


if __name__ == "__main__":
    main()
```

**Step 2: Manual smoke test**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m lora_grid.config_generator --loras-dir /mnt/g/Dropbox/comfyui/models/loras`

Verify: interactive prompts appear, can navigate folders, selects produce valid YAML output.

**Step 3: Commit**

```bash
git add lora_grid/config_generator.py
git commit -m "Add interactive config generator with folder navigation"
```

---

## Task 10: End-to-end integration test

**Files:**
- Create: `tests/test_integration.py`

A mock-based integration test that exercises the full pipeline without a live ComfyUI.

**Step 1: Write the test**

```python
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
        # Simulate ComfyUI's output naming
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
```

**Step 2: Run test**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/test_integration.py -v`
Expected: PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "Add end-to-end integration test"
```

---

## Task 11: Final polish and README

**Files:**
- Create: `tests/__init__.py`
- Create: `README.md`

**Step 1: Create test package init**

Empty file: `tests/__init__.py`

**Step 2: Create README**

```markdown
# ComfyUI-LoraGrid

LoRA grid search automation for ComfyUI. Generate comparison grids across multiple style LoRAs and enhancement LoRA strengths.

## Install

```bash
pip install -e .
```

## Usage

### 1. Generate config

```bash
lora-grid-config --loras-dir /path/to/comfyui/models/loras -o my_grid.yaml
```

Interactive prompts guide you through selecting LoRAs and strength ranges.

### 2. Run grid search

```bash
lora-grid-run my_grid.yaml --comfy-output-dir /path/to/comfyui/output --loras-base-dir /path/to/comfyui/models/loras
```

ComfyUI must be running. The script submits jobs one at a time, waits for each to complete, then generates an HTML contact sheet.

### 3. View results

Open the generated HTML contact sheet in your browser. Rows = style LoRAs, columns = enhancement LoRA strengths. Click thumbnails for full-size images.
```

**Step 3: Run all tests**

Run: `cd ~/git_tree/ComfyUI-LoraGrid && python -m pytest tests/ -v`
Expected: all PASS

**Step 4: Commit**

```bash
git add tests/__init__.py README.md
git commit -m "Add README and finalize project structure"
```
