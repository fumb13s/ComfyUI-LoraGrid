"""Load and validate grid search config."""
import os
import yaml


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def resolve_style_loras(style_config, loras_base_dir):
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
