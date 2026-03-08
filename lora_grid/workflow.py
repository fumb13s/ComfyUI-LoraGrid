"""Manipulate ComfyUI prompt workflows for LoRA grid search."""
import copy

LORA_STACK_CLASS_TYPES = (
    "Lora Loader Stack (rgthree)",
    "Power Lora Loader (rgthree)",
)

KSAMPLER_CLASS_TYPES = ("KSampler", "KSamplerAdvanced", "SamplerCustom")

MAX_LORA_SLOTS = 19


def find_lora_stack_node(prompt):
    for node_id, node_data in prompt.items():
        if node_data.get("class_type") in LORA_STACK_CLASS_TYPES:
            return node_id, node_data
    raise ValueError("No Lora Loader Stack node found in workflow")


def find_ksampler_node(prompt):
    for node_id, node_data in prompt.items():
        if node_data.get("class_type") in KSAMPLER_CLASS_TYPES:
            return node_id, node_data
    raise ValueError("No KSampler node found in workflow")


def apply_combination(prompt, style_lora, enhancement_loras, seed, filename_prefix):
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
