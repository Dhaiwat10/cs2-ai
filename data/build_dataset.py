#!/usr/bin/env python3
"""
Download diverse map shards from ArnieRamesh/CounterStrike-Dataset and export:
  1) YOLO detection dataset: <out>/yolo/{images,labels}/{train,val} + data.yaml
     Classes: 0 = enemy_body, 1 = enemy_head
     Uses exact enemy-only, visible, non-smoked bounding boxes from visibility.parquet.
  2) Stage 2 aim/fire sequence dataset: <out>/aim_sequences.npz
     Features [T=8, F=10]: [dx, dy, bw, bh, vx, vy, has_target, prev_dyaw, prev_dpitch, prev_fire]
     Targets: y_delta=[delta_yaw, delta_pitch], y_fire=fire (0/1)
"""

import argparse
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO = "ArnieRamesh/CounterStrike-Dataset"


def pick_primary_head(boxes: list[tuple[int, float, float, float, float]]):
    heads = [b for b in boxes if b[0] == 1]
    if not heads:
        return None
    return min(heads, key=lambda b: (b[1] - 0.5) ** 2 + (b[2] - 0.5) ** 2)


def extract_video_frames_at_indices(mp4_bytes: bytes, needed: set[int]) -> dict[int, np.ndarray]:
    if not needed:
        return {}
    sorted_needed = sorted(needed)
    out = {}
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(mp4_bytes)
        tmp_path = f.name
    try:
        cap = cv2.VideoCapture(tmp_path)
        cur = 0
        for target in sorted_needed:
            if target - cur > 45:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                cur = target
            while cur < target:
                if not cap.grab():
                    return out
                cur += 1
            ok, frame = cap.read()
            if not ok:
                break
            out[target] = frame
            cur += 1
        cap.release()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return out


def parse_enemy_boxes(players_list, img_w: int = 1280, img_h: int = 720):
    boxes = []
    if players_list is None:
        return boxes
    for pl in players_list:
        if pl.get("relation") != "enemy":
            continue
        if not pl.get("visible", False) or pl.get("smoke_possible", False):
            continue
        bbox = pl.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        x1 = max(0.0, min(float(img_w), x1))
        x2 = max(0.0, min(float(img_w), x2))
        y1 = max(0.0, min(float(img_h), y1))
        y2 = max(0.0, min(float(img_h), y2))
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        if bw < 0.008 or bh < 0.016:
            continue
        cx = (x1 + x2) * 0.5 / img_w
        cy = (y1 + y2) * 0.5 / img_h
        boxes.append((0, cx, cy, bw, bh))
        # Enemy head box: top 22% of body box
        head_h = bh * 0.22
        head_w = min(bw * 0.65, head_h * 1.15)
        head_cy = (y1 / img_h) + head_h * 0.5
        boxes.append((1, cx, head_cy, head_w, head_h))
    return boxes


def main() -> None:
    p = argparse.ArgumentParser(description="Build YOLO + AimFirePolicy datasets from CounterStrike-Dataset")
    p.add_argument("--out", default="datasets/cs2_combat")
    p.add_argument("--max-shards", type=int, default=6, help="Number of ~1.2GB shards across diverse maps")
    p.add_argument("--max-frames", type=int, default=18000, help="Max YOLO images to export")
    p.add_argument("--frame-stride", type=int, default=3, help="Sample every Nth enemy-visible frame for diversity")
    p.add_argument("--neg-ratio", type=float, default=0.12, help="Fraction of empty/no-enemy frames")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--keep-cache", action="store_true", help="Do not delete downloaded .tar shards after processing")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    yolo_dir = out_dir / "yolo"
    for split in ("train", "val"):
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    token = os.getenv("HF_TOKEN") or None
    print("Downloading indexes/shards.parquet...")
    idx_path = hf_hub_download(REPO, "indexes/shards.parquet", repo_type="dataset", token=token)
    shards_df = pd.read_parquet(idx_path)

    # Pick diverse maps first (1 shard per map, round-robin)
    preferred_maps = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_anubis", "de_nuke", "de_overpass"]
    selected = []
    seen_files = set()
    for m in preferred_maps:
        sub = shards_df[shards_df["map"] == m]
        if len(sub) > 0:
            row = sub.iloc[0]
            selected.append(row)
            seen_files.add(row["file"])
            if len(selected) >= args.max_shards:
                break
    if len(selected) < args.max_shards:
        for _, row in shards_df.iterrows():
            if row["file"] not in seen_files:
                selected.append(row)
                seen_files.add(row["file"])
                if len(selected) >= args.max_shards:
                    break

    print(f"Selected {len(selected)} shards across maps: {[r['map'] for r in selected]}")

    saved_images = 0
    seq_X, seq_ydelta, seq_yfire = [], [], []
    pbar = tqdm(total=args.max_frames, desc="Exporting YOLO frames")

    for shard_row in selected:
        if saved_images >= args.max_frames:
            break
        map_name = shard_row["map"]
        match_id = shard_row["match_id"]
        tar_rel = shard_row["file"]
        vis_rel = f"annotations/map={map_name}/match={match_id}/visibility.parquet"
        act_rel = f"labels/map={map_name}/match={match_id}/actions.parquet"

        print(f"\n==> Processing {map_name} / {match_id} ({tar_rel})")
        vis_path = hf_hub_download(REPO, vis_rel, repo_type="dataset", token=token)
        act_path = hf_hub_download(REPO, act_rel, repo_type="dataset", token=token)
        tar_path = hf_hub_download(REPO, tar_rel, repo_type="dataset", token=token)

        vis_df = pd.read_parquet(vis_path)
        act_df = pd.read_parquet(act_path, columns=["round_idx", "player_id", "tick", "fire"])

        # Index visibility by (round_idx, pov_idx) -> {frame_idx: players}
        vis_groups = {}
        for (r_idx, p_idx), grp in vis_df.groupby(["round_idx", "pov_idx"]):
            vis_groups[(int(r_idx), int(p_idx))] = dict(zip(grp["frame_idx"].astype(int), grp["players"]))

        # Index fire ticks by (round_idx, player_id) -> set of ticks where fire=True
        fire_ticks = {}
        for (r_idx, pl_id), grp in act_df[act_df["fire"]].groupby(["round_idx", "player_id"]):
            fire_ticks[(int(r_idx), int(pl_id))] = set(grp["tick"].astype(int).tolist())

        with tarfile.open(tar_path, "r") as tf:
            members = {m.name: m for m in tf.getmembers()}
            meta_names = sorted(n for n in members if n.endswith(".metadata.json"))

            for meta_name in meta_names:
                if saved_images >= args.max_frames:
                    break
                prefix = meta_name[: -len(".metadata.json")]
                mp4_name = f"{prefix}.rgb.mp4"
                act_name = f"{prefix}.actions.npy"
                if mp4_name not in members or act_name not in members:
                    continue

                meta = json.loads(tf.extractfile(members[meta_name]).read())
                r_idx = int(meta["round_idx"])
                pov_idx = int(meta["pov_idx"])
                pl_id = int(meta["player_id"])
                n_frames = int(meta["frames"])

                vis_map = vis_groups.get((r_idx, pov_idx), {})
                fire_set = fire_ticks.get((r_idx, pl_id), set())
                actions = np.load(io.BytesIO(tf.extractfile(members[act_name]).read()))
                n_frames = min(n_frames, len(actions))

                # 1) Parse enemy boxes & build Stage 2 features across the whole clip
                boxes_per_frame = {}
                needed_frames = set()
                feats = np.zeros((n_frames, 10), dtype=np.float32)
                dyaw_arr = actions["delta_yaw"].astype(np.float32)
                dpitch_arr = actions["delta_pitch"].astype(np.float32)
                ticks = actions["tick"].astype(np.int64)
                fire_arr = np.array(
                    [1.0 if (int(tk) in fire_set or int(tk) - 1 in fire_set) else 0.0 for tk in ticks[:n_frames]],
                    dtype=np.float32,
                )

                prev_dx, prev_dy = 0.0, 0.0
                pos_count = 0
                for t in range(n_frames):
                    boxes = parse_enemy_boxes(vis_map.get(t))
                    boxes_per_frame[t] = boxes
                    tgt = pick_primary_head(boxes)
                    if tgt is not None:
                        _, cx, cy, bw, bh = tgt
                        dx, dy = cx - 0.5, cy - 0.5
                        vx, vy = dx - prev_dx, dy - prev_dy
                        has_t = 1.0
                        prev_dx, prev_dy = dx, dy
                        if t % args.frame_stride == 0:
                            needed_frames.add(t)
                            pos_count += 1
                    else:
                        dx = dy = bw = bh = vx = vy = has_t = 0.0
                        prev_dx = prev_dy = 0.0

                    p_dyaw = dyaw_arr[t - 1] if t > 0 else 0.0
                    p_dpitch = dpitch_arr[t - 1] if t > 0 else 0.0
                    p_fire = fire_arr[t - 1] if t > 0 else 0.0
                    feats[t] = [dx, dy, bw, bh, vx, vy, has_t, p_dyaw, p_dpitch, p_fire]

                    if t >= args.seq_len - 1 and (has_t > 0.5 or fire_arr[t] > 0.5 or rng.random() < 0.02):
                        seq_X.append(feats[t - args.seq_len + 1 : t + 1])
                        seq_ydelta.append([dyaw_arr[t], dpitch_arr[t]])
                        seq_yfire.append(fire_arr[t])

                # Add negative (no-enemy) frames proportional to positives in this clip
                n_neg = max(1, int(pos_count * args.neg_ratio))
                empty_candidates = [t for t in range(0, n_frames, 10) if not boxes_per_frame[t]]
                if empty_candidates:
                    chosen_neg = rng.choice(empty_candidates, size=min(n_neg, len(empty_candidates)), replace=False)
                    needed_frames.update(int(x) for x in chosen_neg)

                if not needed_frames:
                    continue

                # Decode only the needed frames from the MP4
                mp4_bytes = tf.extractfile(members[mp4_name]).read()
                decoded = extract_video_frames_at_indices(mp4_bytes, needed_frames)
                split_name = "val" if rng.random() < args.val_ratio else "train"

                for t, frame in decoded.items():
                    if saved_images >= args.max_frames:
                        break
                    stem = f"{map_name}_{prefix}_f{t:04d}"
                    img_path = yolo_dir / "images" / split_name / f"{stem}.jpg"
                    lbl_path = yolo_dir / "labels" / split_name / f"{stem}.txt"
                    cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    with open(lbl_path, "w") as lf:
                        for cls_id, cx, cy, bw, bh in boxes_per_frame[t]:
                            lf.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                    saved_images += 1
                    pbar.update(1)

        if not args.keep_cache:
            try:
                real = os.path.realpath(tar_path)
                os.remove(real)
            except OSError:
                pass

    pbar.close()

    data_yaml = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "enemy_body", 1: "enemy_head"},
    }
    with open(yolo_dir / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    if seq_X:
        np.savez_compressed(
            out_dir / "aim_sequences.npz",
            X=np.asarray(seq_X, dtype=np.float32),
            y_delta=np.asarray(seq_ydelta, dtype=np.float32),
            y_fire=np.asarray(seq_yfire, dtype=np.float32),
        )
        print(f"Saved {len(seq_X)} aim sequences to {out_dir / 'aim_sequences.npz'}")
    print(f"Done! Exported {saved_images} YOLO frames to {yolo_dir}")


if __name__ == "__main__":
    main()
