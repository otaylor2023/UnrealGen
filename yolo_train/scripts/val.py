#!/usr/bin/env python
"""Evaluate a trained YOLO model on the val (or test) split.

    python scripts/val.py --weights runs/detect/train/weights/best.pt --split val
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Validate a trained YOLO model.")
    p.add_argument("--weights", required=True, help="Path to trained weights (best.pt).")
    p.add_argument("--data", default=str(ROOT / "configs" / "data.yaml"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
    )
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")


if __name__ == "__main__":
    main()
