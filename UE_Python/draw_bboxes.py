"""Draw bounding boxes from bboxes.json onto rgb.png for every frame in a run.

Usage:
    python3 draw_bboxes.py renders/run_0088
    python3 draw_bboxes.py renders/run_0088 --pad 4 --thickness 2

For each frame_XXXX folder containing both rgb.png and bboxes.json, writes
rgb_bboxes.png next to them with each box drawn in a per-character color and
labeled with the character id, stencil id, and pixel area.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _color_for(key: str) -> tuple[int, int, int]:
    """Stable, distinct color per character id."""
    h = (abs(hash(key)) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_bboxes_on_frame(
    frame_dir: Path,
    pad: int = 2,
    thickness: int = 2,
    min_box_size: int = 14,
) -> bool:
    """Write rgb_bboxes.png in ``frame_dir``. Returns False if inputs missing."""
    rgb_path = frame_dir / "rgb.png"
    bbox_path = frame_dir / "bboxes.json"
    if not rgb_path.exists() or not bbox_path.exists():
        return False

    data = json.loads(bbox_path.read_text())
    bboxes: dict = data.get("bboxes") or {}

    img = Image.open(rgb_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    width, height = img.size
    font = _load_font(13)

    for cid, box in bboxes.items():
        x_min = int(box["x_min"]) - pad
        y_min = int(box["y_min"]) - pad
        x_max = int(box["x_max"]) + pad
        y_max = int(box["y_max"]) + pad
        # Enforce a minimum on-screen size so tiny boxes stay clickable.
        w = x_max - x_min
        h = y_max - y_min
        if w < min_box_size:
            extra = (min_box_size - w) // 2
            x_min -= extra
            x_max += min_box_size - w - extra
        if h < min_box_size:
            extra = (min_box_size - h) // 2
            y_min -= extra
            y_max += min_box_size - h - extra
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(width - 1, x_max)
        y_max = min(height - 1, y_max)

        color = _color_for(cid)
        draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=thickness)

        label = f"{cid} s{box.get('stencil_id', '?')} a{box.get('area', '?')}"
        tx, ty, tx2, ty2 = draw.textbbox((0, 0), label, font=font)
        tw = tx2 - tx
        th = ty2 - ty
        label_y = y_min - th - 4
        if label_y < 0:
            label_y = min(y_max + 2, height - th - 4)
        label_x = max(0, min(x_min, width - tw - 6))
        draw.rectangle(
            [label_x, label_y, label_x + tw + 6, label_y + th + 4],
            fill=color,
        )
        draw.text((label_x + 3, label_y + 2), label, fill=(0, 0, 0), font=font)

    out_path = frame_dir / "rgb_bboxes.png"
    img.save(out_path, optimize=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path to a renders/run_XXXX directory.")
    parser.add_argument(
        "--pad",
        type=int,
        default=2,
        help="Pixels to grow each box outward before drawing (default: 2).",
    )
    parser.add_argument(
        "--thickness",
        type=int,
        default=2,
        help="Outline thickness in pixels (default: 2).",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=14,
        help="Minimum drawn box width/height in pixels (default: 14).",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"run_dir does not exist: {run_dir}")

    frame_dirs = sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("frame_"))
    if not frame_dirs:
        raise SystemExit(f"no frame_* subdirectories found in {run_dir}")

    written = 0
    skipped = 0
    for frame_dir in frame_dirs:
        ok = draw_bboxes_on_frame(
            frame_dir,
            pad=args.pad,
            thickness=args.thickness,
            min_box_size=args.min_size,
        )
        if ok:
            written += 1
        else:
            skipped += 1
            print(f"skip {frame_dir.name}: missing rgb.png or bboxes.json")

    print(f"wrote rgb_bboxes.png in {written} frame(s), skipped {skipped}")


if __name__ == "__main__":
    main()
