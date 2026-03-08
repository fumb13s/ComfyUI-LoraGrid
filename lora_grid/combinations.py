"""Generate LoRA combinations for grid search."""
import itertools


def generate_combinations(style_loras, enhancement_loras, style_strength):
    if not enhancement_loras:
        for style in style_loras:
            yield {
                "style_lora": (style, style_strength),
                "enhancement_loras": [],
            }
        return

    enh_options = []
    for enh in enhancement_loras:
        enh_options.append([(enh["name"], s) for s in enh["strengths"]])

    for style in style_loras:
        for enh_combo in itertools.product(*enh_options):
            yield {
                "style_lora": (style, style_strength),
                "enhancement_loras": list(enh_combo),
            }
