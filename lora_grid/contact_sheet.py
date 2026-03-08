"""Generate HTML contact sheets for LoRA grid search results."""
import os
from html import escape
from PIL import Image


def generate_thumbnail(image_path, thumb_dir, max_size=256):
    os.makedirs(thumb_dir, exist_ok=True)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    thumb_path = os.path.join(thumb_dir, f"{name}_thumb{ext}")

    with Image.open(image_path) as img:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
        img.save(thumb_path)

    return thumb_path


def _format_lora_name(lora_path):
    basename = os.path.basename(lora_path)
    name, _ = os.path.splitext(basename)
    return name


def generate_contact_sheet(grid_data, output_dir, prefix, row_key, col_keys, thumbnail_size=256):
    thumb_dir = os.path.join(output_dir, f"{prefix}_thumbs")
    os.makedirs(thumb_dir, exist_ok=True)

    rows = {}
    col_values = set()
    for entry in grid_data:
        row_label = _format_lora_name(entry["style_lora"])
        col_label = ", ".join(
            f"{_format_lora_name(name)}: {strength}"
            for name, strength in entry["enhancement_loras"]
        ) or "no enhancement"
        col_values.add(col_label)
        rows.setdefault(row_label, {})[col_label] = entry["image_path"]

    col_values = sorted(col_values)
    row_labels = sorted(rows.keys())

    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        f"<title>{escape(prefix)} - LoRA Grid Search</title>",
        "<style>",
        "body { font-family: sans-serif; background: #1a1a1a; color: #e0e0e0; padding: 20px; }",
        "h1 { text-align: center; }",
        "table { border-collapse: collapse; margin: 20px auto; }",
        "th, td { border: 1px solid #444; padding: 8px; text-align: center; vertical-align: top; }",
        "th { background: #2a2a2a; font-size: 12px; max-width: 150px; word-wrap: break-word; }",
        "td img { cursor: pointer; border-radius: 4px; transition: transform 0.2s; }",
        "td img:hover { transform: scale(1.05); }",
        ".row-header { font-weight: bold; font-size: 12px; max-width: 120px; word-wrap: break-word; }",
        "</style>",
        "</head><body>",
        f"<h1>{escape(prefix)} - LoRA Grid Search</h1>",
        "<table>",
        "<tr><th></th>",
    ]

    for col in col_values:
        html_parts.append(f"<th>{escape(col)}</th>")
    html_parts.append("</tr>")

    for row_label in row_labels:
        html_parts.append(f'<tr><td class="row-header">{escape(row_label)}</td>')
        for col_label in col_values:
            image_path = rows[row_label].get(col_label)
            if image_path and os.path.exists(image_path):
                thumb_path = generate_thumbnail(image_path, thumb_dir, max_size=thumbnail_size)
                rel_thumb = os.path.relpath(thumb_path, output_dir)
                rel_full = os.path.relpath(image_path, output_dir)
                html_parts.append(
                    f'<td><a href="{escape(rel_full)}" target="_blank">'
                    f'<img src="{escape(rel_thumb)}" width="{thumbnail_size}"></a></td>'
                )
            else:
                html_parts.append("<td>-</td>")
        html_parts.append("</tr>")

    html_parts.extend(["</table>", "</body></html>"])

    html_path = os.path.join(output_dir, f"{prefix}_contact_sheet.html")
    with open(html_path, "w") as f:
        f.write("\n".join(html_parts))

    return html_path
