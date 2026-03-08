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
    """Execute a full LoRA grid search."""
    source_image = config["workflow_source"]["image"]
    prompt, source_seed = extract_prompt_and_seed(source_image)

    seed = config.get("seed", "from_source")
    if seed == "from_source":
        if source_seed is None:
            raise ValueError("No seed found in source image and seed is 'from_source'")
        seed = source_seed

    style_config = config["style_loras"]
    loras_base_dir = config.get("loras_base_dir", "")
    style_loras = resolve_style_loras(style_config, loras_base_dir)
    style_strength = style_config.get("strength", 0.75)

    enhancement_loras = config.get("enhancement_loras", [])

    combinations = list(generate_combinations(style_loras, enhancement_loras, style_strength))

    output_dir = config["output"]["dir"]
    prefix = config["output"].get("prefix", "grid")
    os.makedirs(output_dir, exist_ok=True)

    total = len(combinations)
    print(f"Running {total} combinations...")

    client = ComfyUIClient(comfy_url)
    grid_data = []

    for i, combo in enumerate(combinations):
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
