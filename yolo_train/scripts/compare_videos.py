#!/usr/bin/env python
"""Side-by-side comparison of a baseline YOLO vs our trained person model.

For each video in a folder, grab N random frames, run both models on each frame
(person class only), and write a side-by-side image: LEFT = baseline, RIGHT = ours.
Each panel is labeled in the top-left corner.

    python scripts/compare_videos.py \
        --videos real_videos \
        --frames 10 \
        --baseline yolo11m.pt \
        --ours runs/person_1280-2/weights/best.pt \
        --out runs/compare

Notes:
- Baseline is a COCO model, so we keep only the "person" class for a fair compare.
- Our model is single-class (person), so all its detections are persons.
- Incomplete/corrupt videos (e.g. still downloading) are skipped with a warning.
"""
import argparse
import random
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def parse_args():
    p = argparse.ArgumentParser(description="Compare baseline vs trained model on video frames.")
    p.add_argument("--videos", default=str(ROOT / "real_videos"), help="Folder of videos.")
    p.add_argument("--frames", type=int, default=10, help="Random frames per video.")
    p.add_argument("--baseline", default=str(ROOT / "yolo11m.pt"),
                   help="Baseline COCO weights.")
    p.add_argument("--ours", default=str(ROOT / "runs" / "person_1280-2" / "weights" / "best.pt"),
                   help="Our trained person weights.")
    p.add_argument("--out", default=str(ROOT / "runs" / "compare"), help="Output folder.")
    p.add_argument("--imgsz", type=int, default=1280, help="Inference image size for both models.")
    p.add_argument("--conf", type=float, default=0.25, help="Baseline confidence threshold.")
    p.add_argument("--conf-ours", type=float, default=None, dest="conf_ours",
                   help="Confidence threshold for our model (defaults to --conf if unset).")
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def label_panel(img, text):
    """Draw a label with a filled background in the top-left corner."""
    scale = max(0.8, img.shape[1] / 1600.0)
    thickness = max(2, int(round(scale * 2)))
    pad = int(10 * scale)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return img


def annotate(model, frame, person_classes, imgsz, conf, device, count_label):
    res = model.predict(frame, imgsz=imgsz, conf=conf, device=device,
                        classes=person_classes, verbose=False)[0]
    img = res.plot()  # BGR with boxes drawn
    n = len(res.boxes)
    label_panel(img, f"{count_label}: {n} person(s)")
    return img


def list_videos(folder):
    folder = Path(folder)
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in VIDEO_EXTS)


def sample_frame_indices(total, n, rng):
    if total <= 0:
        return []
    if total <= n:
        return list(range(total))
    return sorted(rng.sample(range(total), n))


def main():
    args = parse_args()
    conf_ours = args.conf_ours if args.conf_ours is not None else args.conf
    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models...")
    baseline = YOLO(args.baseline)
    ours = YOLO(args.ours)

    # Find the "person" class id in the baseline COCO model (usually 0).
    base_person = [i for i, n in baseline.names.items() if str(n).lower() == "person"]
    if not base_person:
        base_person = [0]
    print(f"Baseline person class id(s): {base_person}")
    # Our model is single-class; keep all its detections.
    ours_classes = None

    videos = list_videos(args.videos)
    if not videos:
        print(f"No videos found in {args.videos}")
        return
    print(f"Found {len(videos)} video(s).")

    total_written = 0
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            print(f"  SKIP (cannot open, maybe still downloading): {vid.name}")
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = sample_frame_indices(total, args.frames, rng)
        if not idxs:
            print(f"  SKIP (no readable frames): {vid.name}")
            cap.release()
            continue
        print(f"  {vid.name}: {total} frames -> sampling {len(idxs)} -> {idxs}")

        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"    frame {fi}: read failed, skipping")
                continue

            left = annotate(baseline, frame, base_person, args.imgsz, args.conf,
                            args.device, f"BASELINE (conf {args.conf:g})")
            right = annotate(ours, frame, ours_classes, args.imgsz, conf_ours,
                             args.device, f"OURS (conf {conf_ours:g})")

            # Match heights, then concat horizontally.
            h = min(left.shape[0], right.shape[0])
            if left.shape[0] != h:
                left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
            if right.shape[0] != h:
                right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
            combined = cv2.hconcat([left, right])

            out_path = out_dir / f"{vid.stem}_frame{fi:06d}.jpg"
            cv2.imwrite(str(out_path), combined)
            total_written += 1
        cap.release()

    print(f"\nDone. Wrote {total_written} comparison image(s) to {out_dir}")


if __name__ == "__main__":
    main()
