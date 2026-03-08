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
