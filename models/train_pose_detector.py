#!/usr/bin/env python3
"""
Train YOLO11s-pose (1 class: player, 1 keypoint: exact head center) on the
CounterStrike-Dataset + aim_botz mask copy-paste dataset.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/cs2_pose/data.yaml")
    p.add_argument("--model", default="yolo11s-pose.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="pose_detector")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=False,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.05,
        hsv_h=0.025,
        hsv_s=0.45,
        hsv_v=0.35,
        scale=0.5,
        translate=0.1,
        fliplr=0.5,
        mosaic=0.8,
        close_mosaic=5,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
