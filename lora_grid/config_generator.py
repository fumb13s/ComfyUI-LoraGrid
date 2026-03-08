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
    """Interactive directory browser rooted at base_dir."""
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
    """Interactively generate a grid search config."""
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
