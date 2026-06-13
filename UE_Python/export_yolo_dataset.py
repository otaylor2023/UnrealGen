"""Convert UE_Bridge render runs into a YOLO detection dataset.

Reads the per-frame ``rgb.png`` + ``bboxes.json`` produced by
``ue_bridge_client.py`` and emits the standard Ultralytics YOLO layout::

    <out>/
      images/train/<scene>_f<frame>.png
      images/val/<scene>_f<frame>.png
      labels/train/<scene>_f<frame>.txt   # class cx cy w h  (normalized)
      labels/val/<scene>_f<frame>.txt
      dataset.yaml

Key choices (see the CS195 data-gen discussion):
  * Single ``person`` class by default (one detector, identity-agnostic).
  * SCENE-AWARE split: every frame from one capture batch goes entirely to
    train OR val. Frames within a batch are near-identical (same camera/sun,
    characters barely move), so a per-frame split would leak val into train and
    inflate metrics. Scenes are derived from each run's ``scene_manifest.json``.
  * Min-box filter drops sub-threshold noise boxes (e.g. a 7x8px speck).
  * Empty frames are kept as negatives by default (background images reduce
    false positives); disable with --drop-empty.
  * Optional --downscale to shrink the long side at export (e.g. for upload).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any, Optional

try:
    from PIL import Image as _PILImage  # type: ignore
    _HAVE_PIL = True
except ImportError:
    _PILImage = None
    _HAVE_PIL = False


def _build_frame_to_scene(run_dir: Path) -> dict[int, str]:
    """Map frame_idx -> scene key using the run's scene_manifest.json batches.

    Falls back to one-scene-per-frame if no manifest is found (conservative:
    avoids leaking, just yields more, smaller scenes).
    """
    manifest = run_dir / "scene_manifest.json"
    mapping: dict[int, str] = {}
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text())
        except (OSError, ValueError):
            data = None
        if data and isinstance(data.get("batches"), list):
            for b in data["batches"]:
                end = b.get("next_frame_idx")
                bidx = b.get("batch_idx")
                # The batch result dict carries next_frame_idx + frames_written
                # (not frame_idx_start), so reconstruct the frame range from them.
                start = b.get("frame_idx_start")
                if start is None and end is not None and b.get("frames_written") is not None:
                    start = int(end) - int(b["frames_written"])
                if start is None or end is None or bidx is None:
                    continue
                for fi in range(int(start), int(end)):
                    mapping[fi] = f"{run_dir.name}_b{int(bidx):04d}"
    return mapping


def _frame_index(frame_dir: Path) -> Optional[int]:
    suffix = frame_dir.name.removeprefix("frame_")
    return int(suffix) if suffix.isdigit() else None


def _iter_frames(src_dirs: list[Path]) -> list[tuple[Path, str, int]]:
    """Return (frame_dir, scene_key, frame_idx) for every frame with an rgb.png."""
    out: list[tuple[Path, str, int]] = []
    run_dirs: list[Path] = []
    for src in src_dirs:
        if (src / "scene_manifest.json").exists() or any(src.glob("frame_*")):
            run_dirs.append(src)
        run_dirs.extend(
            p for p in src.glob("run_*") if p.is_dir() and p not in run_dirs
        )

    for run_dir in sorted(set(run_dirs)):
        frame_to_scene = _build_frame_to_scene(run_dir)
        for frame_dir in sorted(run_dir.glob("frame_*")):
            if not (frame_dir / "rgb.png").exists():
                continue
            fi = _frame_index(frame_dir)
            if fi is None:
                continue
            scene = frame_to_scene.get(fi, f"{run_dir.name}_f{fi:06d}")
            out.append((frame_dir, scene, fi))
    return out


def _convert_boxes(
    bboxes_path: Path,
    min_box_px: int,
    min_area: int,
) -> tuple[list[str], int, int]:
    """Return (yolo_lines, kept, dropped) for one frame's bboxes.json."""
    if not bboxes_path.exists():
        return [], 0, 0
    try:
        data = json.loads(bboxes_path.read_text())
    except (OSError, ValueError):
        return [], 0, 0

    w_img = float(data.get("width", 0)) or 0.0
    h_img = float(data.get("height", 0)) or 0.0
    if w_img <= 0 or h_img <= 0:
        return [], 0, 0

    lines: list[str] = []
    kept = 0
    dropped = 0
    for box in data.get("bboxes", {}).values():
        x_min = float(box["x_min"])
        y_min = float(box["y_min"])
        x_max = float(box["x_max"])
        y_max = float(box["y_max"])
        bw = x_max - x_min
        bh = y_max - y_min
        area = box.get("area", bw * bh)
        if bw < min_box_px or bh < min_box_px or area < min_area:
            dropped += 1
            continue
        cx = (x_min + x_max) / 2.0 / w_img
        cy = (y_min + y_max) / 2.0 / h_img
        nw = bw / w_img
        nh = bh / h_img
        # Clamp to [0,1] in case a box grazes the frame edge.
        cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
        nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
        lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        kept += 1
    return lines, kept, dropped


def _place_image(src_png: Path, dst_png: Path, downscale: int, symlink: bool) -> None:
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    if downscale > 0:
        if not _HAVE_PIL:
            raise RuntimeError("--downscale requires Pillow (pip install pillow)")
        with _PILImage.open(src_png) as im:
            long_side = max(im.width, im.height)
            if long_side > downscale:
                scale = downscale / long_side
                new_size = (round(im.width * scale), round(im.height * scale))
                im = im.resize(new_size, _PILImage.LANCZOS)
            im.save(dst_png)
        return
    if symlink:
        if dst_png.exists() or dst_png.is_symlink():
            dst_png.unlink()
        dst_png.symlink_to(src_png.resolve())
    else:
        shutil.copy2(src_png, dst_png)


def export_dataset(
    src_dirs: list[Path],
    out_dir: Path,
    *,
    val_frac: float = 0.2,
    min_box_px: int = 10,
    min_area: int = 0,
    drop_empty: bool = False,
    downscale: int = 0,
    symlink: bool = False,
    class_name: str = "person",
    seed: int = 0,
) -> dict[str, Any]:
    frames = _iter_frames(src_dirs)
    if not frames:
        raise SystemExit(f"no frames with rgb.png found under: {[str(s) for s in src_dirs]}")

    # Group frames by scene, then split SCENES (not frames) into train/val.
    scenes: dict[str, list[tuple[Path, int]]] = {}
    for frame_dir, scene, fi in frames:
        scenes.setdefault(scene, []).append((frame_dir, fi))

    scene_keys = sorted(scenes.keys())
    rng = random.Random(seed)
    rng.shuffle(scene_keys)
    n_val = int(round(len(scene_keys) * val_frac))
    val_scenes = set(scene_keys[:n_val])

    stats = {
        "scenes_total": len(scene_keys),
        "scenes_train": len(scene_keys) - n_val,
        "scenes_val": n_val,
        "images_train": 0,
        "images_val": 0,
        "boxes_kept": 0,
        "boxes_dropped": 0,
        "empty_frames": 0,
    }

    for scene, items in scenes.items():
        split = "val" if scene in val_scenes else "train"
        for frame_dir, fi in items:
            stem = f"{scene}_f{fi:06d}"
            lines, kept, dropped = _convert_boxes(
                frame_dir / "bboxes.json", min_box_px, min_area
            )
            stats["boxes_kept"] += kept
            stats["boxes_dropped"] += dropped
            if not lines:
                stats["empty_frames"] += 1
                if drop_empty:
                    continue

            img_dst = out_dir / "images" / split / f"{stem}.png"
            lbl_dst = out_dir / "labels" / split / f"{stem}.txt"
            _place_image(frame_dir / "rgb.png", img_dst, downscale, symlink)
            lbl_dst.parent.mkdir(parents=True, exist_ok=True)
            lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""))
            stats[f"images_{split}"] += 1

    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: [{class_name}]\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        nargs="+",
        default=[str(Path.home() / "ue_renders")],
        help="Run dir(s) or a parent containing run_* folders (default: ~/ue_renders).",
    )
    parser.add_argument(
        "--out",
        default=str(Path.home() / "yolo_dataset"),
        help="Output dataset directory (default: ~/yolo_dataset).",
    )
    parser.add_argument("--val-frac", type=float, default=0.2, help="Fraction of SCENES for val (default: 0.2).")
    parser.add_argument(
        "--min-box-px",
        type=int,
        default=10,
        help="Drop boxes whose width OR height (native px) is below this (default: 10).",
    )
    parser.add_argument("--min-area", type=int, default=0, help="Drop boxes with pixel area below this (default: 0).")
    parser.add_argument(
        "--drop-empty",
        action="store_true",
        help="Exclude frames with no boxes. Default keeps them as background negatives.",
    )
    parser.add_argument(
        "--downscale",
        type=int,
        default=0,
        help="If >0, resize each image's long side down to this many px (e.g. 1280). 0 = keep native.",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink images instead of copying (faster/no disk; not portable to another machine).",
    )
    parser.add_argument("--class-name", default="person", help="Class name for the single class (default: person).")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for the scene split (default: 0).")
    args = parser.parse_args()

    stats = export_dataset(
        [Path(s).expanduser() for s in args.src],
        Path(args.out).expanduser(),
        val_frac=args.val_frac,
        min_box_px=args.min_box_px,
        min_area=args.min_area,
        drop_empty=args.drop_empty,
        downscale=args.downscale,
        symlink=args.symlink,
        class_name=args.class_name,
        seed=args.seed,
    )
    print(f"dataset written to {Path(args.out).expanduser().resolve()}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
