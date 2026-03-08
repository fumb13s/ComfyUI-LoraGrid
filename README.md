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
