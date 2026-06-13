#!/usr/bin/env python
"""Train a YOLO model with Ultralytics.

Defaults are tuned for a single NVIDIA A10G (23 GB). Override anything from the
command line, e.g.:

    python scripts/train.py --model yolo11s.pt --epochs 200 --imgsz 640 --batch 32

Run `python scripts/train.py --help` for the full list.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Train a YOLO model.")
    p.add_argument("--model", default="yolo11n.pt",
                   help="Pretrained weights or a model .yaml (e.g. yolo11n.pt, yolo11s.pt).")
    p.add_argument("--data", default=str(ROOT / "configs" / "data.yaml"),
                   help="Path to the dataset YAML.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=-1,
                   help="Batch size. -1 lets Ultralytics auto-pick ~60%% VRAM.")
    p.add_argument("--device", default="0", help="CUDA device id, 'cpu', or '0,1' for multi-GPU.")
    p.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    p.add_argument("--name", default="train", help="Run name under runs/detect/.")
    p.add_argument("--project", default=str(ROOT / "runs"), help="Output project dir.")
    p.add_argument("--resume", action="store_true", help="Resume the last interrupted run.")
    p.add_argument("--patience", type=int, default=50, help="Early-stopping patience (epochs).")
    p.add_argument("--cache", default="False",
                   help="Cache images: 'ram', 'disk', or 'False'.")
    return p.parse_args()


def main():
    args = parse_args()
    cache = args.cache if args.cache.lower() != "false" else False

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        name=args.name,
        project=args.project,
        resume=args.resume,
        patience=args.patience,
        cache=cache,
    )


if __name__ == "__main__":
    main()
