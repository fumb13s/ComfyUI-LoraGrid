# LoRA Grid Search Design

## Goal

Automate grid search over LoRA combinations for ComfyUI: multiple stylistic LoRAs × multiple enhancement LoRAs at varying strengths, all on the same prompt and seed. Produces individual images plus HTML contact sheets for comparison.

## Architecture

Two scripts, one shared YAML config:

1. **`lora_grid_config.py`** — Interactive config generator
2. **`lora_grid_run.py`** — Grid runner that submits jobs and generates contact sheets

Both operate against a running ComfyUI instance via its HTTP API. The workflow is extracted from an existing generated image's PNG metadata — no workflow files to manage.

## Config Format

```yaml
workflow_source:
  image: "/path/to/source_image.png"

seed: 135146576799121  # or "from_source" to reuse source image's seed

style_loras:
  strength: 0.75  # fixed for now
  folder: "zit/art style"
  recursive: true  # scan subfolders
  # or explicit list:
  # items:
  #   - "zit/art style/gist974/z_meziere_000008000.safetensors"

enhancement_loras:
  - name: "zit/Z-Detail-Slider.safetensors"
    strengths: [0.0, 0.5, 1.0, 1.5]
  - name: "zit/Z-Sharpness.safetensors"
    strengths: [0.0, 0.5, 1.0]

output:
  dir: "/path/to/output/grid_search"
  prefix: "grid"
```

- Style LoRAs go in slot 1 of the rgthree Lora Loader Stack
- Enhancement LoRAs fill slots 2+
- LoRA paths are relative to ComfyUI's `loras` model folder
- `folder` with `recursive: true` scans all `.safetensors` files in the folder and subfolders

## Config Generator (`lora_grid_config.py`)

Interactive CLI using `InquirerPy` for navigation/selection:

1. Ask for source image path — validate PNG metadata, extract seed
2. Style LoRAs — interactive folder/file picker rooted at ComfyUI's `loras` directory, with recursive option
3. Set style strength — default 0.75
4. Enhancement LoRAs — repeat for each:
   - Pick file via interactive navigator
   - Define strength range (start, end, step)
   - "Add another?"
5. Seed — default from source image, allow override
6. Output dir — default based on source image location
7. Show total combination count for sanity check
8. Write YAML to specified path

## Grid Runner (`lora_grid_run.py`)

1. **Load config** — read YAML, resolve LoRA paths (expand folders)
2. **Extract workflow** — read prompt JSON from source image's PNG metadata
3. **Find target nodes** — locate `Lora Loader Stack (rgthree)` and `KSampler` nodes
4. **Generate combinations** — cartesian product: style LoRAs × enhancement LoRA strength values per enhancement LoRA
5. **Submit jobs** — for each combination:
   - Clone the prompt JSON
   - Set slot 1 = style LoRA at fixed strength
   - Set slots 2+ = enhancement LoRAs at current strength combination
   - Pin seed on KSampler
   - Modify SaveImage filename prefix to identify the combination
   - `POST /prompt` to ComfyUI
   - Wait for completion before next submission (avoid VRAM pressure)
6. **Collect outputs** — gather saved images
7. **Generate HTML contact sheets**:
   - Thumbnails (resized) in grid layout, click for full-size originals
   - Rows = style LoRAs, columns = first enhancement LoRA strengths
   - Multiple sheets if >2 dimensions (one per combination of extra dimensions)
   - Row/column headers with LoRA names and strengths
   - Responsive CSS layout
   - Embedded metadata per image

## Dependencies

- `InquirerPy` — interactive CLI prompts with fuzzy search
- `PyYAML` — config file format
- `Pillow` — PNG metadata reading, thumbnail generation
- `aiohttp` or `requests` — ComfyUI API communication

## Future Enhancements

- Serve HTML contact sheets inside ComfyUI's UI (sidebar panel via MetadataOverlay plugin or new plugin)
- Variable style LoRA strengths as an additional grid dimension
- Resume interrupted grid runs
