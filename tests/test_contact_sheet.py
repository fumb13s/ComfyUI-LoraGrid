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
    assert "detail:" in html
    assert "<img" in html
