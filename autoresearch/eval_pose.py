#!/usr/bin/env python3
"""
Evaluate a trained YOLO-Pose (.pt) checkpoint on a YOLO-Pose validation set
using the exact live FP16/GPU letterbox inference resolution (--imgsz 640 or 800).

Computes the metrics that directly govern CS2 headshot performance:
  - Detection Recall & Precision (@ --conf, default 0.32, GT match IoU >= 0.50)
  - Head Keypoint Euclidean Error in 1280x720 pixels: MAE_px, Median_px, P90_px
  - Skull Hitbox Hit Rate: % of matched detections with head error <= 0.065 * gt_box_height
  - Stratified breakdown by bot height (in 720p pixels):
      Far   (bh < 60 px)
      Mid   (60 <= bh < 110 px)
      Close (bh >= 110 px)

Outputs a formatted console table and optionally appends a JSON line to --out-json.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision
import yaml
from ultralytics import YOLO

REF_W = 1280.0
REF_H = 720.0
SKULL_RADIUS_RATIO = 0.065

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_val_pairs(data_yaml_path: Path) -> list[tuple[Path, Path]]:
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = Path(cfg.get("path", data_yaml_path.parent))
    if not base_dir.is_absolute():
        base_dir = (data_yaml_path.parent / base_dir).resolve()

    val_rel = cfg.get("val", "images/val")
    val_img_dir = Path(val_rel)
    if not val_img_dir.is_absolute():
        val_img_dir = (base_dir / val_img_dir).resolve()

    if not val_img_dir.exists():
        raise FileNotFoundError(f"Validation image directory not found: {val_img_dir}")

    # Resolve labels/val from images/val (standard YOLO convention)
    parts = list(val_img_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        val_lbl_dir = Path(*parts)
    else:
        val_lbl_dir = base_dir / "labels" / "val"

    images = sorted(p for p in val_img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    pairs: list[tuple[Path, Path]] = []
    for img_path in images:
        rel = img_path.relative_to(val_img_dir)
        lbl_path = (val_lbl_dir / rel).with_suffix(".txt")
        pairs.append((img_path, lbl_path))
    return pairs


def parse_yolo_pose_labels(lbl_path: Path) -> list[dict[str, float]]:
    """Parse YOLO-Pose label lines: cls cx cy w h hx hy [vis]."""
    gts: list[dict[str, float]] = []
    if not lbl_path.exists():
        return gts
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if len(toks) < 7:
                continue
            cx = float(toks[1])
            cy = float(toks[2])
            bw = float(toks[3])
            bh = float(toks[4])
            hx = float(toks[5])
            hy = float(toks[6])
            vis = float(toks[7]) if len(toks) >= 8 else 2.0
            gts.append(
                {
                    "x1": cx - bw * 0.5,
                    "y1": cy - bh * 0.5,
                    "x2": cx + bw * 0.5,
                    "y2": cy + bh * 0.5,
                    "bw": bw,
                    "bh": bh,
                    "hx": hx,
                    "hy": hy,
                    "vis": vis,
                }
            )
    return gts


def box_iou_matrix(preds: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """Compute [M, N] IoU matrix for xyxy boxes."""
    if len(preds) == 0 or len(gts) == 0:
        return np.zeros((len(preds), len(gts)), dtype=np.float32)
    ix1 = np.maximum(preds[:, None, 0], gts[None, :, 0])
    iy1 = np.maximum(preds[:, None, 1], gts[None, :, 1])
    ix2 = np.minimum(preds[:, None, 2], gts[None, :, 2])
    iy2 = np.minimum(preds[:, None, 3], gts[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_p = np.maximum(0.0, preds[:, 2] - preds[:, 0]) * np.maximum(0.0, preds[:, 3] - preds[:, 1])
    area_g = np.maximum(0.0, gts[:, 2] - gts[:, 0]) * np.maximum(0.0, gts[:, 3] - gts[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 1e-9, inter / union, 0.0)


class LiveMatchedPoseEvaluator:
    """
    Mirrors live/play_cs2.py CUDAGraphPoseDetector preprocessing & FP16 inference:
      - Resize width to net_w (--imgsz), preserving aspect ratio
      - Pad top/bottom to multiple of 32 with 114/255
      - Fused FP16 forward pass on CUDA (FP32 fallback on CPU)
      - NMS @ iou=0.45
    """

    def __init__(self, weights_path: str, imgsz: int = 640, device: str = "auto", use_fp16: bool = True):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.net_w = int(imgsz)

        yolo = YOLO(weights_path)
        self.net = yolo.model.to(self.device).eval()
        if hasattr(self.net, "fuse"):
            self.net.fuse()
        if self.fp16:
            self.net = self.net.half()

        self._buffers: dict[tuple[int, int], tuple[int, int, int, torch.Tensor]] = {}

    def _get_buffer(self, img_h: int, img_w: int) -> tuple[int, int, int, torch.Tensor]:
        key = (img_h, img_w)
        if key not in self._buffers:
            scaled_h = int(round(img_h * (self.net_w / float(img_w))))
            pad_total = (32 - (scaled_h % 32)) % 32
            pad_top = pad_total // 2
            net_h = scaled_h + pad_total
            dtype = torch.half if self.fp16 else torch.float32
            buf = torch.full((1, 3, net_h, self.net_w), 114.0 / 255.0, device=self.device, dtype=dtype)
            self._buffers[key] = (scaled_h, pad_top, net_h, buf)
        return self._buffers[key]

    @torch.inference_mode()
    def predict(
        self, frame_bgr: np.ndarray, conf_thresh: float = 0.32, nms_iou: float = 0.45
    ) -> tuple[list[tuple[float, float, float, float, float, float, float]], float]:
        img_h, img_w = frame_bgr.shape[:2]
        scaled_h, pad_top, _, buf = self._get_buffer(img_h, img_w)

        resized = cv2.resize(frame_bgr, (self.net_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(resized).to(self.device, non_blocking=True).permute(2, 0, 1).flip(0)
        t = (t.half() if self.fp16 else t.float()).unsqueeze(0) / 255.0
        buf[:, :, pad_top : pad_top + scaled_h, :].copy_(t)

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_out = self.net(buf)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        out = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
        pred = out[0]  # [C, N] where rows are cx, cy, w, h, score, kx, ky, (kvis)
        scores = pred[4]
        mask = scores >= conf_thresh
        if not mask.any():
            return [], infer_ms

        cand = pred[:, mask]
        cx, cy, w, h, sc, kx, ky = cand[0], cand[1], cand[2], cand[3], cand[4], cand[5], cand[6]
        boxes = torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=1)
        keep = torchvision.ops.nms(boxes.float(), sc.float(), nms_iou)

        b_np = boxes[keep].cpu().numpy()
        s_np = sc[keep].cpu().numpy()
        kx_np = kx[keep].cpu().numpy()
        ky_np = ky[keep].cpu().numpy()

        inv_w = 1.0 / float(self.net_w)
        inv_h = 1.0 / float(scaled_h)
        pt = float(pad_top)

        dets = []
        for (x1, y1, x2, y2), s_val, px, py in zip(b_np, s_np, kx_np, ky_np):
            nx1 = float(x1 * inv_w)
            ny1 = float((y1 - pt) * inv_h)
            nx2 = float(x2 * inv_w)
            ny2 = float((y2 - pt) * inv_h)
            kxn = float(px * inv_w)
            kyn = float((py - pt) * inv_h)
            dets.append((nx1, ny1, nx2, ny2, float(s_val), kxn, kyn))
        return dets, infer_ms


def bucket_name(bh_px: float) -> str:
    if bh_px < 60.0:
        return "far"
    if bh_px < 110.0:
        return "mid"
    return "close"


def summarize_bucket(gt_count: int, tp_count: int, errs_px: list[float], skull_hits: list[bool]) -> dict[str, Any]:
    recall = (tp_count / gt_count) if gt_count > 0 else 0.0
    if errs_px:
        arr = np.asarray(errs_px, dtype=np.float64)
        mae = float(np.mean(arr))
        med = float(np.median(arr))
        p90 = float(np.percentile(arr, 90))
        skull_rate = float(np.mean(skull_hits)) if skull_hits else 0.0
    else:
        mae = med = p90 = float("nan")
        skull_rate = 0.0
    eff_hs = recall * skull_rate
    return {
        "gt": gt_count,
        "tp": tp_count,
        "recall": round(recall, 4),
        "mae_px": None if np.isnan(mae) else round(mae, 3),
        "median_px": None if np.isnan(med) else round(med, 3),
        "p90_px": None if np.isnan(p90) else round(p90, 3),
        "skull_hit_rate": round(skull_rate, 4),
        "effective_hs_rate": round(eff_hs, 4),
    }


def fmt_pct(v: float) -> str:
    return f"{v * 100.0:6.2f}%"


def fmt_px(v: float | None) -> str:
    return "    N/A" if v is None else f"{v:7.2f}"


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate YOLO-Pose .pt on CS2 head-keypoint validation set")
    p.add_argument("--weights", required=True, help="Path to YOLO-Pose .pt checkpoint")
    p.add_argument("--data", required=True, help="Path to YOLO-Pose data.yaml")
    p.add_argument("--imgsz", type=int, default=640, help="Inference width (e.g. 640 or 800)")
    p.add_argument("--conf", type=float, default=0.32, help="Detection confidence threshold (default: 0.32)")
    p.add_argument("--nms-iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    p.add_argument("--match-iou", type=float, default=0.50, help="GT matching IoU threshold (default: 0.50)")
    p.add_argument("--device", default="auto", help="Torch device: auto, cuda, cuda:0, cpu")
    p.add_argument("--no-fp16", action="store_true", help="Disable FP16 even on CUDA")
    p.add_argument("--max-images", type=int, default=0, help="Optional cap on number of val images (0 = all)")
    p.add_argument("--tag", default="", help="Optional experiment tag stored in --out-json")
    p.add_argument("--out-json", default="", help="Optional JSONL file path to append evaluation record")
    args = p.parse_args()

    weights_path = Path(args.weights).resolve()
    data_yaml_path = Path(args.data).resolve()
    pairs = load_val_pairs(data_yaml_path)
    if args.max_images > 0:
        pairs = pairs[: args.max_images]
    if not pairs:
        raise RuntimeError(f"No validation images found from {data_yaml_path}")

    evaluator = LiveMatchedPoseEvaluator(
        weights_path=str(weights_path),
        imgsz=args.imgsz,
        device=args.device,
        use_fp16=not args.no_fp16,
    )

    # Warmup (3 passes on first image) so latency stats reflect steady-state GPU speed
    first_img = cv2.imread(str(pairs[0][0]))
    if first_img is not None:
        for _ in range(3):
            evaluator.predict(first_img, conf_thresh=args.conf, nms_iou=args.nms_iou)

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    all_errs: list[float] = []
    all_skull_hits: list[bool] = []
    infer_times_ms: list[float] = []

    buckets: dict[str, dict[str, Any]] = {
        "far": {"gt": 0, "tp": 0, "errs": [], "hits": []},
        "mid": {"gt": 0, "tp": 0, "errs": [], "hits": []},
        "close": {"gt": 0, "tp": 0, "errs": [], "hits": []},
    }

    images_eval = 0
    for img_path, lbl_path in pairs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        images_eval += 1

        gts = parse_yolo_pose_labels(lbl_path)
        dets, infer_ms = evaluator.predict(frame, conf_thresh=args.conf, nms_iou=args.nms_iou)
        infer_times_ms.append(infer_ms)

        # Sort predictions by confidence descending for greedy 1-to-1 matching
        dets.sort(key=lambda d: d[4], reverse=True)

        total_gt += len(gts)
        for gt in gts:
            bname = bucket_name(gt["bh"] * REF_H)
            buckets[bname]["gt"] += 1

        if not dets:
            total_fn += len(gts)
            continue
        if not gts:
            total_fp += len(dets)
            continue

        pred_boxes = np.array([[d[0], d[1], d[2], d[3]] for d in dets], dtype=np.float32)
        gt_boxes = np.array([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in gts], dtype=np.float32)
        ious = box_iou_matrix(pred_boxes, gt_boxes)

        matched_gt: set[int] = set()
        for pi, det in enumerate(dets):
            best_gi = -1
            best_iou = args.match_iou
            for gi in range(len(gts)):
                if gi in matched_gt:
                    continue
                iou_val = float(ious[pi, gi])
                if iou_val >= best_iou:
                    best_iou = iou_val
                    best_gi = gi

            if best_gi < 0:
                total_fp += 1
                continue

            matched_gt.add(best_gi)
            total_tp += 1

            gt = gts[best_gi]
            bh_px = gt["bh"] * REF_H
            bname = bucket_name(bh_px)
            buckets[bname]["tp"] += 1

            if gt["vis"] > 0:
                dx_px = (det[5] - gt["hx"]) * REF_W
                dy_px = (det[6] - gt["hy"]) * REF_H
                err_px = float(np.hypot(dx_px, dy_px))
                skull_r = SKULL_RADIUS_RATIO * bh_px
                is_hit = err_px <= skull_r

                all_errs.append(err_px)
                all_skull_hits.append(is_hit)
                buckets[bname]["errs"].append(err_px)
                buckets[bname]["hits"].append(is_hit)

        total_fn += len(gts) - len(matched_gt)

    precision = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    recall = (total_tp / total_gt) if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    overall = summarize_bucket(total_gt, total_tp, all_errs, all_skull_hits)
    overall["fp"] = total_fp
    overall["fn"] = total_fn
    overall["precision"] = round(precision, 4)
    overall["f1"] = round(f1, 4)

    strata_summary = {
        k: summarize_bucket(v["gt"], v["tp"], v["errs"], v["hits"]) for k, v in buckets.items()
    }
    mean_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0

    # Print clean console report
    print("=" * 88)
    print(f"YOLO-Pose CS2 Evaluation | weights={weights_path.name} | imgsz={args.imgsz} | conf={args.conf:.2f}")
    print(
        f"Data={data_yaml_path} | images={images_eval} | device={evaluator.device} "
        f"| fp16={evaluator.fp16} | mean_infer={mean_ms:.2f} ms"
    )
    print("=" * 88)
    print(
        f"Overall Detection:  Recall={fmt_pct(recall)}  Precision={fmt_pct(precision)}  "
        f"F1={fmt_pct(f1)}  (TP={total_tp}, FP={total_fp}, FN={total_fn}, GT={total_gt})"
    )
    print(
        f"Overall Head Kpt:   MAE={fmt_px(overall['mae_px'])} px  Median={fmt_px(overall['median_px'])} px  "
        f"P90={fmt_px(overall['p90_px'])} px  SkullHit={fmt_pct(overall['skull_hit_rate'])}  "
        f"EffHS={fmt_pct(overall['effective_hs_rate'])}"
    )
    print("-" * 88)
    print(
        f"{'Stratum':<22} {'GT':>6} {'TP':>6} {'Recall':>8} "
        f"{'MAE_px':>8} {'Med_px':>8} {'P90_px':>8} {'Skull%':>8} {'EffHS%':>8}"
    )
    print("-" * 88)
    labels = [
        ("Far (bh < 60 px)", "far"),
        ("Mid (60 <= bh < 110)", "mid"),
        ("Close (bh >= 110 px)", "close"),
    ]
    for title, key in labels:
        s = strata_summary[key]
        print(
            f"{title:<22} {s['gt']:>6d} {s['tp']:>6d} {fmt_pct(s['recall']):>8} "
            f"{fmt_px(s['mae_px']):>8} {fmt_px(s['median_px']):>8} {fmt_px(s['p90_px']):>8} "
            f"{fmt_pct(s['skull_hit_rate']):>8} {fmt_pct(s['effective_hs_rate']):>8}"
        )
    print("-" * 88)
    print(
        f"{'ALL':<22} {overall['gt']:>6d} {overall['tp']:>6d} {fmt_pct(overall['recall']):>8} "
        f"{fmt_px(overall['mae_px']):>8} {fmt_px(overall['median_px']):>8} {fmt_px(overall['p90_px']):>8} "
        f"{fmt_pct(overall['skull_hit_rate']):>8} {fmt_pct(overall['effective_hs_rate']):>8}"
    )
    print("=" * 88)

    if args.out_json:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tag": args.tag or weights_path.stem,
            "weights": str(weights_path),
            "data": str(data_yaml_path),
            "imgsz": args.imgsz,
            "conf": args.conf,
            "nms_iou": args.nms_iou,
            "match_iou": args.match_iou,
            "device": evaluator.device,
            "fp16": evaluator.fp16,
            "images": images_eval,
            "mean_infer_ms": round(mean_ms, 3),
            "overall": overall,
            "strata": strata_summary,
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"Appended JSON record -> {out_path}")


if __name__ == "__main__":
    main()
