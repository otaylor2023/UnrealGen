#!/usr/bin/env python
"""Run inference with a trained YOLO model on images, a folder, or a video.

    python scripts/predict.py --weights runs/detect/train/weights/best.pt --source path/to/imgs
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Run YOLO inference.")
    p.add_argument("--weights", required=True, help="Path to trained weights (best.pt).")
    p.add_argument("--source", required=True, help="Image, folder, video, glob, or URL.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    p.add_argument("--device", default="0")
    p.add_argument("--save", action="store_true", help="Save annotated outputs.")
    p.add_argument("--project", default=str(ROOT / "runs"))
    p.add_argument("--name", default="predict")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=args.save,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
