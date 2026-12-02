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
    p.add_argument("--data", default="datasets/cs2_pose_v2/data.yaml")
    p.add_argument("--model", default="yolo11s-pose.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pose-gain", type=float, default=24.0, help="2x default pose loss gain for sub-pixel head precision")
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="pose_detector_v2")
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
        lr0=0.0012,
        lrf=0.02,
        pose=args.pose_gain,
        hsv_h=0.025,
        hsv_s=0.45,
        hsv_v=0.40,
        scale=0.55,
        translate=0.1,
        fliplr=0.5,
        mosaic=0.8,
        close_mosaic=8,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
