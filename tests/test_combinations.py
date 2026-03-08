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
    assert len(combos) == 8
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
    assert len(combos) == 3 * 4 * 3
