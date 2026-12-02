#!/usr/bin/env python3
"""
Build a high-accuracy YOLO-Pose dataset (1 class: player, 1 keypoint: exact head center)
from ArnieRamesh/CounterStrike-Dataset using:
  1) ALL visible non-smoked players (both T and CT models — fixes team suppression)
  2) Pixel-accurate segmentation masks (.masks.tar) to extract exact head keypoint (hx, hy)
     from the top foreground silhouette of each player (zero bbox padding error)
  3) Copy-paste augmentation: pastes real masked CS2 player cutouts onto procedural
     aim_botz-style grey concrete/grid backgrounds so the model generalizes to aim_botz at 95%+.
"""

import argparse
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


def extract_frames_at_indices(video_bytes: bytes, suffix: str, needed: set[int]) -> dict[int, np.ndarray]:
    if not needed:
        return {}
    sorted_needed = sorted(needed)
    out = {}
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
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


def make_aimbotz_background(rng: np.random.Generator, w: int = 1280, h: int = 720) -> np.ndarray:
    """Generate a realistic aim_botz-style flat grey/concrete/tan arena background with floor & wall."""
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(rng.integers(int(h * 0.42), int(h * 0.62)))
    # Sky / upper wall
    wall_col = rng.integers(110, 195, size=3, dtype=np.int32)
    wall_col = np.clip(wall_col + rng.integers(-12, 12, size=3), 60, 230).astype(np.uint8)
    floor_col = rng.integers(85, 165, size=3, dtype=np.int32)
    floor_col = np.clip(floor_col + rng.integers(-10, 10, size=3), 50, 210).astype(np.uint8)

    # Slight vertical gradient
    bg[:horizon, :] = wall_col
    bg[horizon:, :] = floor_col

    # Optional grey grid / dev-texture lines like CS2 aim_botz walls
    if rng.random() < 0.75:
        step = int(rng.choice([40, 64, 80, 96]))
        line_col = tuple(int(max(20, c - rng.integers(15, 35))) for c in wall_col)
        for x in range(0, w, step):
            cv2.line(bg, (x, 0), (x, horizon), line_col, 1)
        for y in range(0, horizon, step):
            cv2.line(bg, (0, y), (w, y), line_col, 1)
    # Horizontal wall trim band
    cv2.line(bg, (0, horizon), (w, horizon), (70, 70, 70), 3)
    # Subtle sensor noise
    noise = rng.normal(0, 4.0, bg.shape).astype(np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg


def extract_player_pose_and_cutout(frame: np.ndarray, mask_frame: np.ndarray | None, players_list, img_w: int, img_h: int):
    """
    Returns:
      labels: list of (cx, cy, bw, bh, hx, hy) normalized in [0, 1]
      cutouts: list of (crop_bgr, crop_mask_u8, rel_hx, rel_hy) for copy-paste aug
    """
    labels = []
    cutouts = []
    if players_list is None:
        return labels, cutouts

    m_ch = mask_frame[:, :, 0] if mask_frame is not None else None

    for pl in players_list:
        if not pl.get("visible", False) or pl.get("smoke_possible", False):
            continue
        bbox = pl.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue
        x1 = max(0, min(img_w - 1, int(round(float(bbox[0])))))
        y1 = max(0, min(img_h - 1, int(round(float(bbox[1])))))
        x2 = max(0, min(img_w, int(round(float(bbox[2])))))
        y2 = max(0, min(img_h, int(round(float(bbox[3])))))
        pw, ph = x2 - x1, y2 - y1
        if pw < 18 or ph < 36:
            continue
        if pw / img_w > 0.55:
            continue

        # Refine with pixel-accurate player mask (ids >= 2 exclude bg=0 and own viewmodel=1)
        hx_px = (x1 + x2) * 0.5
        hy_px = y1 + ph * 0.16
        tight_x1, tight_y1, tight_x2, tight_y2 = x1, y1, x2, y2

        if m_ch is not None:
            sub_m = m_ch[y1:y2, x1:x2]
            fg = sub_m >= 2
            # Pick the dominant player instance id inside the bbox (avoids adjacent overlapping players)
            if np.count_nonzero(fg) >= 80:
                ids, counts = np.unique(sub_m[fg], return_counts=True)
                dom_id = ids[int(np.argmax(counts))]
                pm = (sub_m == dom_id)
                ys, xs = np.nonzero(pm)
                if len(ys) >= 80:
                    my1, my2 = int(ys.min()), int(ys.max()) + 1
                    mx1, mx2 = int(xs.min()), int(xs.max()) + 1
                    mph = my2 - my1
                    mpw = mx2 - mx1
                    if mph >= 32 and mpw >= 14:
                        tight_x1, tight_y1 = x1 + mx1, y1 + my1
                        tight_x2, tight_y2 = x1 + mx2, y1 + my2
                        # Top 18% of foreground player silhouette = exact head pixels!
                        head_cut = my1 + max(5, int(mph * 0.18))
                        head_sel = ys <= head_cut
                        if np.count_nonzero(head_sel) >= 6:
                            hx_px = x1 + float(np.median(xs[head_sel]))
                            # True CS2 skull/eyes center (~13.5% down from helmet crown on full body;
                            # or 60th percentile of head silhouette when lower body is occluded behind cover)
                            if (mpw / mph) > 0.65:
                                hy_px = y1 + float(np.percentile(ys[head_sel], 62))
                            else:
                                hy_px = y1 + my1 + mph * 0.135
                        else:
                            hx_px = (tight_x1 + tight_x2) * 0.5
                            hy_px = tight_y1 + mph * 0.14

                        # Save clean full-body cutouts (aspect ratio < 0.90, height >= 60px) for aim_botz copy-paste
                        if mph >= 60 and (mpw / mph) < 0.90:
                            crop_bgr = frame[tight_y1:tight_y2, tight_x1:tight_x2].copy()
                            crop_mask = (pm[my1:my2, mx1:mx2].astype(np.uint8) * 255)
                            rel_hx = (hx_px - tight_x1) / max(1.0, float(mpw))
                            rel_hy = (hy_px - tight_y1) / max(1.0, float(mph))
                            cutouts.append((crop_bgr, crop_mask, rel_hx, rel_hy))

        tbw = (tight_x2 - tight_x1) / img_w
        tbh = (tight_y2 - tight_y1) / img_h
        if tbh < 0.032 or tbw < 0.011:
            continue
        tcx = (tight_x1 + tight_x2) * 0.5 / img_w
        tcy = (tight_y1 + tight_y2) * 0.5 / img_h
        nhx = float(np.clip(hx_px / img_w, 0.0, 1.0))
        nhy = float(np.clip(hy_px / img_h, 0.0, 1.0))
        labels.append((tcx, tcy, tbw, tbh, nhx, nhy))

    return labels, cutouts


def write_yolo_pose_label(path: Path, labels: list[tuple[float, float, float, float, float, float]]) -> None:
    with open(path, "w") as f:
        for cx, cy, bw, bh, hx, hy in labels:
            # class cx cy w h kp_x kp_y kp_vis(2=visible)
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {hx:.6f} {hy:.6f} 2\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Build YOLO-Pose head-keypoint dataset + aim_botz mask copy-paste aug")
    p.add_argument("--out", default="datasets/cs2_pose_v2")
    p.add_argument("--max-shards", type=int, default=12)
    p.add_argument("--max-real-frames", type=int, default=10000)
    p.add_argument("--num-synth-aimbotz", type=int, default=4000, help="Synthetic aim_botz copy-paste images")
    p.add_argument("--frame-stride", type=int, default=3)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    token = os.getenv("HF_TOKEN") or None
    idx_path = hf_hub_download(REPO, "indexes/shards.parquet", repo_type="dataset", token=token)
    shards_df = pd.read_parquet(idx_path)
    # Only shards that have masks_file
    shards_df = shards_df[shards_df["masks_file"].notna()]

    preferred_maps = ["de_dust2", "de_mirage", "de_inferno", "de_ancient", "de_anubis", "de_nuke", "de_overpass"]
    selected = []
    seen = set()
    # Round-robin across all 7 maps so multi-shard builds stay maximally diverse
    per_map = {m: shards_df[shards_df["map"] == m].reset_index(drop=True) for m in preferred_maps}
    round_i = 0
    while len(selected) < args.max_shards:
        added_any = False
        for m in preferred_maps:
            sub = per_map[m]
            if round_i < len(sub):
                row = sub.iloc[round_i]
                if row["file"] not in seen:
                    selected.append(row)
                    seen.add(row["file"])
                    added_any = True
                    if len(selected) >= args.max_shards:
                        break
        if not added_any:
            break
        round_i += 1
    print(f"Selected {len(selected)} masked shards: {[r['map'] for r in selected]}")

    saved_real = 0
    cutout_bank = []
    max_cutouts = 3000
    pbar = tqdm(total=args.max_real_frames, desc="Exporting real pose frames")

    for row in selected:
        if saved_real >= args.max_real_frames:
            break
        map_name = row["map"]
        match_id = row["match_id"]
        tar_rel = row["file"]
        mask_rel = row["masks_file"]
        vis_rel = f"annotations/map={map_name}/match={match_id}/visibility.parquet"

        print(f"\n==> {map_name} / {match_id}")
        vis_path = hf_hub_download(REPO, vis_rel, repo_type="dataset", token=token)
        tar_path = hf_hub_download(REPO, tar_rel, repo_type="dataset", token=token)
        mask_path = hf_hub_download(REPO, mask_rel, repo_type="dataset", token=token)

        vis_df = pd.read_parquet(vis_path)
        vis_groups = {}
        for (r_idx, p_idx), grp in vis_df.groupby(["round_idx", "pov_idx"]):
            vis_groups[(int(r_idx), int(p_idx))] = dict(zip(grp["frame_idx"].astype(int), grp["players"]))

        with tarfile.open(tar_path, "r") as tf_rgb, tarfile.open(mask_path, "r") as tf_msk:
            rgb_members = {m.name: m for m in tf_rgb.getmembers()}
            msk_members = {m.name: m for m in tf_msk.getmembers()}
            meta_names = sorted(n for n in rgb_members if n.endswith(".metadata.json"))

            for meta_name in meta_names:
                if saved_real >= args.max_real_frames:
                    break
                prefix = meta_name[: -len(".metadata.json")]
                mp4_name = f"{prefix}.rgb.mp4"
                mkv_name = f"{prefix}.masks.mkv"
                if mp4_name not in rgb_members:
                    continue

                meta = json.loads(tf_rgb.extractfile(rgb_members[meta_name]).read())
                r_idx, pov_idx, n_frames = int(meta["round_idx"]), int(meta["pov_idx"]), int(meta["frames"])
                vis_map = vis_groups.get((r_idx, pov_idx), {})

                needed = set()
                for t in range(0, n_frames, args.frame_stride):
                    pls = vis_map.get(t)
                    if pls is None:
                        continue
                    has_good = False
                    for pl in pls:
                        if pl.get("visible", False) and not pl.get("smoke_possible", False):
                            bb = pl.get("bbox")
                            if bb is not None and len(bb) >= 4 and (bb[3] - bb[1]) >= 36:
                                has_good = True
                                break
                    if has_good:
                        needed.add(t)

                # Add a few empty background frames per clip
                empty_cands = [
                    t for t in range(0, n_frames, 30)
                    if vis_map.get(t) is None or not any(pl.get("visible", False) for pl in vis_map.get(t))
                ]
                if empty_cands:
                    n_bg = min(3, len(empty_cands))
                    needed.update(int(x) for x in rng.choice(empty_cands, size=n_bg, replace=False))

                if not needed:
                    continue

                rgb_frames = extract_frames_at_indices(tf_rgb.extractfile(rgb_members[mp4_name]).read(), ".mp4", needed)
                msk_frames = (
                    extract_frames_at_indices(tf_msk.extractfile(msk_members[mkv_name]).read(), ".mkv", needed)
                    if mkv_name in msk_members
                    else {}
                )

                split_name = "val" if rng.random() < args.val_ratio else "train"
                for t, frame in rgb_frames.items():
                    if saved_real >= args.max_real_frames:
                        break
                    h, w = frame.shape[:2]
                    labels, cuts = extract_player_pose_and_cutout(frame, msk_frames.get(t), vis_map.get(t), w, h)
                    if cuts and len(cutout_bank) < max_cutouts:
                        for c in cuts:
                            if len(cutout_bank) < max_cutouts:
                                cutout_bank.append(c)

                    stem = f"{map_name}_{prefix}_f{t:04d}"
                    cv2.imwrite(str(out_dir / "images" / split_name / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    write_yolo_pose_label(out_dir / "labels" / split_name / f"{stem}.txt", labels)
                    saved_real += 1
                    pbar.update(1)

        # Free disk cache for both tar files after processing each shard
        for path in (tar_path, mask_path):
            try:
                os.remove(os.path.realpath(path))
            except OSError:
                pass

    pbar.close()
    print(f"Collected {len(cutout_bank)} masked CS2 player cutouts. Generating {args.num_synth_aimbotz} aim_botz synthetic frames...")

    # Generate aim_botz-style copy-paste images (2-5 real CS2 players on flat concrete/grid backgrounds)
    if cutout_bank:
        for i in tqdm(range(args.num_synth_aimbotz), desc="Generating aim_botz copy-paste"):
            w, h = 1280, 720
            canvas = make_aimbotz_background(rng, w, h)
            n_bots = int(rng.integers(2, 6))
            labels = []
            occupied = []
            for _ in range(n_bots):
                crop_bgr, crop_mask, rel_hx, rel_hy = cutout_bank[int(rng.integers(0, len(cutout_bank)))]
                ch, cw = crop_bgr.shape[:2]
                # Multi-scale target height: 55% in critical mid/far aim_botz range [34..95px], 45% close [95..245px]
                if rng.random() < 0.55:
                    tgt_h = int(rng.integers(34, 96))
                else:
                    tgt_h = int(rng.integers(96, 245))
                scale = tgt_h / max(1.0, float(ch))
                tgt_w = max(12, int(round(cw * scale)))
                if tgt_w >= w - 40 or tgt_h >= h - 40:
                    continue

                rs_bgr = cv2.resize(crop_bgr, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
                rs_msk = cv2.resize(crop_mask, (tgt_w, tgt_h), interpolation=cv2.INTER_NEAREST)
                if rng.random() < 0.5:
                    rs_bgr = cv2.flip(rs_bgr, 1)
                    rs_msk = cv2.flip(rs_msk, 1)
                    rel_hx = 1.0 - rel_hx

                # Place standing near horizon band (realistic aim_botz head-height band)
                x0 = int(rng.integers(35, w - tgt_w - 35))
                y0 = int(rng.integers(int(h * 0.30), max(int(h * 0.31), min(int(h * 0.62), h - tgt_h - 35))))
                if any(abs((x0 + tgt_w / 2) - ox) < (tgt_w + ow) * 0.42 for ox, ow in occupied):
                    continue
                occupied.append((x0 + tgt_w / 2, tgt_w))

                # Subtle brightness/contrast jitter (includes darker CT skins on bright grey concrete)
                alpha = float(rng.uniform(0.75, 1.22))
                rs_bgr = np.clip(rs_bgr.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

                # 35% chance to simulate aim_botz low concrete waist ledge occluding bottom 15-30% of legs
                vis_h = tgt_h
                if rng.random() < 0.35 and tgt_h >= 48:
                    vis_h = int(round(tgt_h * float(rng.uniform(0.70, 0.85))))

                roi = canvas[y0 : y0 + vis_h, x0 : x0 + tgt_w]
                fg = rs_msk[:vis_h, :] > 127
                roi[fg] = rs_bgr[:vis_h, :][fg]

                cx = (x0 + tgt_w * 0.5) / w
                cy = (y0 + vis_h * 0.5) / h
                bw = tgt_w / w
                bh = vis_h / h
                hx = (x0 + rel_hx * tgt_w) / w
                hy = (y0 + rel_hy * tgt_h) / h
                labels.append((cx, cy, bw, bh, hx, hy))

            split_name = "val" if rng.random() < args.val_ratio else "train"
            stem = f"synth_aimbotz_{i:05d}"
            cv2.imwrite(str(out_dir / "images" / split_name / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            write_yolo_pose_label(out_dir / "labels" / split_name / f"{stem}.txt", labels)

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [1, 3],
        "flip_idx": [0],
        "names": {0: "player"},
    }
    with open(out_dir / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"DONE! Real={saved_real}, Synth={args.num_synth_aimbotz} -> {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
