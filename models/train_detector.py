#!/usr/bin/env python3
"""
Stage 1: Train a real-time CS2 enemy body + head detector (YOLO11n or YOLO11s)
on the exported CounterStrike-1K dataset.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage 1 CS2 enemy detector")
    p.add_argument("--data", default="datasets/cs2_combat/yolo/data.yaml")
    p.add_argument("--model", default="yolo11s.pt", help="yolo11n.pt (fastest) or yolo11s.pt (more accurate)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--cache", default="False", help="ram, disk, or False")
    p.add_argument("--resume", action="store_true", help="Resume from model checkpoint")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="detector")
    args = p.parse_args()

    cache_val = False if str(args.cache).lower() in ("false", "none", "0", "") else args.cache

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        cache=cache_val,
        resume=args.resume,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        # Strong color/scale augmentation to generalize across aim_botz and other maps
        hsv_h=0.03,
        hsv_s=0.5,
        hsv_v=0.4,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
    )


if __name__ == "__main__":
    main()
