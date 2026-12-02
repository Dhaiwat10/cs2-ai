#!/usr/bin/env python3
"""
Build Stage 2 AimFirePolicy v2 dataset (30k-60k+ engaged pro flick, moving-target tracking,
and firing sequences) directly from tiny per-match parquet files in ArnieRamesh/CounterStrike-Dataset
WITHOUT downloading any 1.2 GB video .tar shards!

Per match (~10 MB total vs ~6 GB of video tars):
  - metadata/clips.parquet (0.66 MB once): exact (match_id, round_idx, pov_idx) -> player_id mapping
  - annotations/map=<map>/match=<id>/visibility.parquet (~7 MB): 32 FPS enemy visibility & bboxes
  - labels/map=<map>/match=<id>/actions.parquet (~3.6 MB): 64 Hz delta_yaw, delta_pitch, fire

Output .npz format (100% compatible with AimFirePolicy and live/play_cs2.py):
  - X: (N, 8, 10) float32 -> [dx, dy, bw, bh, vx, vy, has_target, prev_dyaw, prev_dpitch, prev_fire]
      * True skull-center head point: cy = ny1 + body_bh * 0.135 (matches v2 YOLO11-pose detector)
      * Head-scaled box dims: bw = body_bw * 0.55, bh = body_bh * 0.22 (exact match to play_cs2.py)
      * Causal action alignment: prev_* = ticks [tk-1, tk], target y_* = ticks [tk+1, tk+2]
  - y_delta: (N, 2) float32 -> [delta_yaw, delta_pitch] in degrees over next 32 FPS frame interval
  - y_fire:  (N,)   float32 -> 1.0 if fire in next 32 FPS frame interval else 0.0
  - seq_type: (N,)  uint8   -> bitmask: 0=neg, 1=snap, 2=moving_track, 4=fire
  - clip_id:  (N,)  int32   -> unique clip identifier for leak-free clip-level train/val splitting
  - prefiltered: bool       -> True (already filtered & balanced for train_aim_policy.py)
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO = "ArnieRamesh/CounterStrike-Dataset"
PREFERRED_MAPS = [
    "de_dust2",
    "de_mirage",
    "de_inferno",
    "de_ancient",
    "de_anubis",
    "de_nuke",
    "de_overpass",
]

SEQ_NEG = 0
SEQ_SNAP = 1
SEQ_TRACK = 2
SEQ_FIRE = 4


def load_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if token:
        return token.strip() or None
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip("\"'")
                if val:
                    return val
    return None


def select_diverse_matches(shards_df: pd.DataFrame, max_matches: int) -> list[tuple[str, str]]:
    """Select unique (map, match_id) pairs round-robin across all 7 maps."""
    unique_df = shards_df[["map", "match_id"]].drop_duplicates().reset_index(drop=True)
    per_map = {
        m: unique_df[unique_df["map"] == m]["match_id"].tolist()
        for m in PREFERRED_MAPS
    }
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    round_i = 0
    while len(selected) < max_matches:
        added = False
        for m in PREFERRED_MAPS:
            mids = per_map[m]
            if round_i < len(mids):
                pair = (m, str(mids[round_i]))
                if pair not in seen:
                    selected.append(pair)
                    seen.add(pair)
                    added = True
                    if len(selected) >= max_matches:
                        break
        if not added:
            break
        round_i += 1

    # Fill any remaining budget from other maps (e.g. de_cache) if requested > available on 7 maps
    if len(selected) < max_matches:
        for row in unique_df.itertuples(index=False):
            pair = (str(row.map), str(row.match_id))
            if pair not in seen:
                selected.append(pair)
                seen.add(pair)
                if len(selected) >= max_matches:
                    break

    return selected


def pick_primary_enemy_head(
    players_list,
    img_w: float = 1280.0,
    img_h: float = 720.0,
) -> tuple[float, float, float, float, int] | None:
    """
    Find closest visible, non-smoked enemy to screen center (0.5, 0.5).
    Returns (dx, dy, head_bw, head_bh, enemy_player_id) or None.
    Uses true skull-center head point: cy = ny1 + body_bh * 0.135.
    """
    if players_list is None or len(players_list) == 0:
        return None

    best = None
    best_d2 = float("inf")
    for pl in players_list:
        if pl.get("relation") != "enemy":
            continue
        if not pl.get("visible", False) or pl.get("smoke_possible", False):
            continue
        bbox = pl.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue

        x1 = max(0.0, min(img_w, float(bbox[0])))
        y1 = max(0.0, min(img_h, float(bbox[1])))
        x2 = max(0.0, min(img_w, float(bbox[2])))
        y2 = max(0.0, min(img_h, float(bbox[3])))
        body_bw = (x2 - x1) / img_w
        body_bh = (y2 - y1) / img_h
        if body_bw < 0.008 or body_bh < 0.016 or body_bw > 0.55:
            continue

        cx = (x1 + x2) * 0.5 / img_w
        ny1 = y1 / img_h
        cy = ny1 + body_bh * 0.135
        dx = cx - 0.5
        dy = cy - 0.5
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            # Scale body dims to match live/play_cs2.py feature layout (bw * 0.55, bh * 0.22)
            head_bw = body_bw * 0.55
            head_bh = body_bh * 0.22
            eid = int(pl.get("player_id", -1))
            best = (dx, dy, head_bw, head_bh, eid)

    return best


class ActionTrack:
    """Fast tick-indexed lookup for a single (round_idx, player_id) 64 Hz action stream."""

    __slots__ = ("t0", "ticks", "contiguous", "dyaw", "dpitch", "fire")

    def __init__(self, ticks: np.ndarray, dyaw: np.ndarray, dpitch: np.ndarray, fire: np.ndarray):
        if len(ticks) > 1 and np.any(ticks[1:] < ticks[:-1]):
            order = np.argsort(ticks, kind="mergesort")
            ticks = ticks[order]
            dyaw = dyaw[order]
            dpitch = dpitch[order]
            fire = fire[order]
        self.ticks = ticks
        self.t0 = int(ticks[0]) if len(ticks) else 0
        self.contiguous = bool(len(ticks) > 0 and len(ticks) == (int(ticks[-1]) - self.t0 + 1))
        self.dyaw = np.nan_to_num(dyaw, nan=0.0, posinf=0.0, neginf=0.0)
        self.dpitch = np.nan_to_num(dpitch, nan=0.0, posinf=0.0, neginf=0.0)
        self.fire = fire

    def get_interval_action(self, tk_start: int, tk_end: int) -> tuple[float, float, float] | None:
        """
        Sum (delta_yaw, delta_pitch) and OR fire over inclusive ticks [tk_start, tk_end].
        For 32 FPS (stride=2):
          - prev action into frame at tick tk: [tk - 1, tk]
          - target action from frame at tick tk to tk + 2: [tk + 1, tk + 2]
        """
        n = len(self.ticks)
        if n == 0:
            return None
        if self.contiguous:
            i0 = tk_start - self.t0
            i1 = tk_end - self.t0
            if i0 < 0 or i1 >= n or i1 < i0:
                return None
            dy = float(self.dyaw[i0 : i1 + 1].sum())
            dp = float(self.dpitch[i0 : i1 + 1].sum())
            fi = 1.0 if bool(self.fire[i0 : i1 + 1].any()) else 0.0
            return dy, dp, fi

        i0 = int(np.searchsorted(self.ticks, tk_start))
        i1 = int(np.searchsorted(self.ticks, tk_end))
        if i0 >= n or i1 >= n or self.ticks[i0] != tk_start or self.ticks[i1] != tk_end:
            return None
        dy = float(self.dyaw[i0 : i1 + 1].sum())
        dp = float(self.dpitch[i0 : i1 + 1].sum())
        fi = 1.0 if bool(self.fire[i0 : i1 + 1].any()) else 0.0
        return dy, dp, fi


def process_match(
    vis_df: pd.DataFrame,
    act_df: pd.DataFrame,
    pov_to_player: dict[tuple[int, int], int],
    seq_len: int,
    clip_id_start: int,
    neg_keep_prob: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[list[float]], list[float], list[int], list[int], int]:
    """Extract engaged (snap + moving-target tracking + firing) and negative sequences from one match."""
    act_tracks: dict[tuple[int, int], ActionTrack] = {}
    for (r_idx, pl_id), grp in act_df.groupby(["round_idx", "player_id"], sort=False):
        tks = grp["tick"].to_numpy(np.int64)
        if len(tks) == 0:
            continue
        dy = grp["delta_yaw"].to_numpy(np.float32, na_value=0.0)
        dp = grp["delta_pitch"].to_numpy(np.float32, na_value=0.0)
        fi = grp["fire"].to_numpy(np.bool_, na_value=False)
        act_tracks[(int(r_idx), int(pl_id))] = ActionTrack(tks, dy, dp, fi)

    seq_X: list[np.ndarray] = []
    seq_ydelta: list[list[float]] = []
    seq_yfire: list[float] = []
    seq_type: list[int] = []
    seq_clip: list[int] = []

    next_clip_id = clip_id_start
    has_cam_col = "camera_known" in vis_df.columns

    for (r_idx, pov_idx), grp in vis_df.groupby(["round_idx", "pov_idx"], sort=False):
        r_i, p_i = int(r_idx), int(pov_idx)
        pl_id = pov_to_player.get((r_i, p_i), p_i)
        track = act_tracks.get((r_i, pl_id))
        if track is None:
            continue

        if len(grp) < seq_len:
            continue
        grp = grp.sort_values("frame_idx")
        frame_idxs = grp["frame_idx"].to_numpy(np.int64)
        ticks = grp["tick"].to_numpy(np.int64)
        players_col = grp["players"].tolist()
        cam_known = (
            grp["camera_known"].to_numpy(np.bool_, na_value=False)
            if has_cam_col
            else np.ones(len(grp), dtype=np.bool_)
        )

        clip_id = next_clip_id
        next_clip_id += 1

        # Maintain rolling feature buffer over strictly contiguous valid frames
        feat_buf = np.zeros((seq_len, 10), dtype=np.float32)
        valid_run = 0
        prev_frame_idx = -999
        prev_dx, prev_dy, prev_eid = 0.0, 0.0, -1

        for idx in range(len(frame_idxs)):
            f_idx = int(frame_idxs[idx])
            tk = int(ticks[idx])
            if not cam_known[idx] or (valid_run > 0 and f_idx != prev_frame_idx + 1):
                valid_run = 0
                prev_dx, prev_dy, prev_eid = 0.0, 0.0, -1
                if not cam_known[idx]:
                    prev_frame_idx = f_idx
                    continue

            prev_frame_idx = f_idx

            # Causal previous action (executed during ticks [tk-1, tk] into frame f_idx)
            if valid_run > 0:
                prev_act = track.get_interval_action(tk - 1, tk)
                if prev_act is not None:
                    p_dyaw = float(np.clip(prev_act[0], -30.0, 30.0))
                    p_dpitch = float(np.clip(prev_act[1], -20.0, 20.0))
                    p_fire = prev_act[2]
                else:
                    p_dyaw = p_dpitch = p_fire = 0.0
            else:
                p_dyaw = p_dpitch = p_fire = 0.0

            tgt = pick_primary_enemy_head(players_col[idx])
            if tgt is not None:
                dx, dy, head_bw, head_bh, eid = tgt
                if prev_eid != -1 and eid == prev_eid:
                    vx = dx - prev_dx
                    vy = dy - prev_dy
                else:
                    vx = 0.0
                    vy = 0.0
                has_t = 1.0
                prev_dx, prev_dy, prev_eid = dx, dy, eid
            else:
                dx = dy = head_bw = head_bh = vx = vy = has_t = 0.0
                prev_dx, prev_dy, prev_eid = 0.0, 0.0, -1

            feat = np.array(
                [dx, dy, head_bw, head_bh, vx, vy, has_t, p_dyaw, p_dpitch, p_fire],
                dtype=np.float32,
            )
            if valid_run < seq_len:
                feat_buf[valid_run] = feat
                valid_run += 1
            else:
                feat_buf[:-1] = feat_buf[1:]
                feat_buf[-1] = feat

            if valid_run < seq_len:
                continue

            # Causal target action (executed during ticks [tk+1, tk+2] right after observing frame f_idx)
            next_act = track.get_interval_action(tk + 1, tk + 2)
            if next_act is None:
                continue
            y_dyaw, y_dpitch, y_fire = next_act

            # Reject teleports / spectator angle snaps
            if abs(y_dyaw) > 35.0 or abs(y_dpitch) > 25.0:
                continue
            y_dyaw = float(np.clip(y_dyaw, -30.0, 30.0))
            y_dpitch = float(np.clip(y_dpitch, -25.0, 25.0))

            if has_t > 0.5:
                dist = math.hypot(dx, dy)
                is_fire = (y_fire > 0.5) and (dist < 0.22 or (dx * y_dyaw < 0.0))
                is_snap = (
                    ((dx * y_dyaw < -0.002) and (abs(y_dyaw) > 0.15))
                    or ((abs(dx) < 0.12) and (dy * y_dpitch > 0.001) and (abs(y_dpitch) > 0.15))
                )
                # Moving/strafing target tracking (abs(vx) > 0.002 while actively engaging or holding on target)
                is_track = (abs(vx) > 0.002) and (
                    (dx * y_dyaw < -0.0005)
                    or (abs(dx) < 0.07 and abs(dy) < 0.09 and (abs(y_dyaw) > 0.08 or abs(y_dpitch) > 0.08))
                    or is_fire
                )

                flags = (
                    (SEQ_SNAP if is_snap else 0)
                    | (SEQ_TRACK if is_track else 0)
                    | (SEQ_FIRE if is_fire else 0)
                )
                if flags != 0:
                    seq_X.append(feat_buf.copy())
                    seq_ydelta.append([y_dyaw, y_dpitch])
                    seq_yfire.append(y_fire)
                    seq_type.append(flags)
                    seq_clip.append(clip_id)
            else:
                # Clean negative (no visible enemy, not firing)
                if y_fire < 0.5 and rng.random() < neg_keep_prob:
                    seq_X.append(feat_buf.copy())
                    seq_ydelta.append([0.0, 0.0])
                    seq_yfire.append(0.0)
                    seq_type.append(SEQ_NEG)
                    seq_clip.append(clip_id)

    return seq_X, seq_ydelta, seq_yfire, seq_type, seq_clip, next_clip_id


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build large-scale Stage 2 AimFirePolicy v2 dataset from CounterStrike-Dataset parquets (zero video tars)"
    )
    p.add_argument("--out", default="datasets/cs2_combat/aim_sequences_v2.npz", help="Output .npz path")
    p.add_argument("--max-matches", type=int, default=25, help="Max unique matches round-robin across all 7 maps")
    p.add_argument("--max-sequences", type=int, default=60000, help="Target total sequences (positives + negatives)")
    p.add_argument("--seq-len", type=int, default=8, help="Temporal sequence length (default 8)")
    p.add_argument("--neg-ratio", type=float, default=0.16, help="Negative no-target sequences as fraction of positives")
    p.add_argument("--delete-cache", action="store_true", help="Delete downloaded match parquets after each match")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    token = load_hf_token()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading indexes/shards.parquet and metadata/clips.parquet...")
    idx_path = hf_hub_download(REPO, "indexes/shards.parquet", repo_type="dataset", token=token)
    clips_path = hf_hub_download(REPO, "metadata/clips.parquet", repo_type="dataset", token=token)

    shards_df = pd.read_parquet(idx_path, columns=["map", "match_id"])
    clips_df = pd.read_parquet(clips_path, columns=["match_id", "round_idx", "pov_idx", "player_id"])

    selected_matches = select_diverse_matches(shards_df, args.max_matches)
    map_counts: dict[str, int] = {}
    for m, _ in selected_matches:
        map_counts[m] = map_counts.get(m, 0) + 1
    print(f"Selected {len(selected_matches)} matches across {len(map_counts)} maps: {map_counts}")

    # Budget positives & negatives so all matches/maps contribute fairly up to max_sequences
    target_pos = int(round(args.max_sequences / (1.0 + args.neg_ratio)))
    target_neg = max(100, args.max_sequences - target_pos)
    per_match_pos_cap = max(500, int(math.ceil(target_pos / max(1, len(selected_matches)) * 1.35)))
    per_match_neg_cap = max(100, int(math.ceil(target_neg / max(1, len(selected_matches)) * 1.50)))

    # Group clips lookup by match_id once
    clips_by_match: dict[str, dict[tuple[int, int], int]] = {}
    for mid, grp in clips_df.groupby("match_id", sort=False):
        clips_by_match[str(mid)] = {
            (int(r), int(pov)): int(pl)
            for r, pov, pl in zip(grp["round_idx"], grp["pov_idx"], grp["player_id"])
        }

    all_X: list[np.ndarray] = []
    all_ydelta: list[np.ndarray] = []
    all_yfire: list[np.ndarray] = []
    all_type: list[np.ndarray] = []
    all_clip: list[np.ndarray] = []

    total_pos = 0
    total_neg = 0
    clip_id_cursor = 0

    pbar = tqdm(selected_matches, desc="Processing matches (parquet-only)")
    for map_name, match_id in pbar:
        vis_rel = f"annotations/map={map_name}/match={match_id}/visibility.parquet"
        act_rel = f"labels/map={map_name}/match={match_id}/actions.parquet"
        try:
            vis_path = hf_hub_download(REPO, vis_rel, repo_type="dataset", token=token)
            act_path = hf_hub_download(REPO, act_rel, repo_type="dataset", token=token)
        except Exception as e:
            print(f"\n[WARN] Skipping {map_name}/{match_id}: download failed ({e})")
            continue

        try:
            vis_df = pd.read_parquet(
                vis_path,
                columns=["round_idx", "pov_idx", "frame_idx", "tick", "camera_known", "players"],
            )
            act_df = pd.read_parquet(
                act_path,
                columns=["round_idx", "player_id", "tick", "delta_yaw", "delta_pitch", "fire"],
            )
        except Exception as e:
            print(f"\n[WARN] Skipping {map_name}/{match_id}: parquet read failed ({e})")
            continue

        pov_to_pl = clips_by_match.get(match_id, {})
        m_X, m_yd, m_yf, m_tp, m_cl, clip_id_cursor = process_match(
            vis_df=vis_df,
            act_df=act_df,
            pov_to_player=pov_to_pl,
            seq_len=args.seq_len,
            clip_id_start=clip_id_cursor,
            neg_keep_prob=0.004,
            rng=rng,
        )

        if args.delete_cache:
            for fp in (vis_path, act_path):
                try:
                    os.remove(os.path.realpath(fp))
                except OSError:
                    pass

        if not m_X:
            continue

        m_X_arr = np.asarray(m_X, dtype=np.float32)
        m_yd_arr = np.asarray(m_yd, dtype=np.float32)
        m_yf_arr = np.asarray(m_yf, dtype=np.float32)
        m_tp_arr = np.asarray(m_tp, dtype=np.uint8)
        m_cl_arr = np.asarray(m_cl, dtype=np.int32)

        pos_idx = np.where(m_tp_arr != SEQ_NEG)[0]
        neg_idx = np.where(m_tp_arr == SEQ_NEG)[0]

        if len(pos_idx) > per_match_pos_cap:
            # Preferentially keep moving-target tracking & firing sequences when capping a huge match
            track_mask = (m_tp_arr[pos_idx] & SEQ_TRACK) != 0
            track_i = pos_idx[track_mask]
            other_i = pos_idx[~track_mask]
            n_keep_track = min(len(track_i), max(per_match_pos_cap // 2, len(track_i) * per_match_pos_cap // len(pos_idx)))
            n_keep_other = min(len(other_i), per_match_pos_cap - n_keep_track)
            chosen_t = rng.choice(track_i, size=n_keep_track, replace=False) if n_keep_track > 0 else np.empty(0, dtype=np.int64)
            chosen_o = rng.choice(other_i, size=n_keep_other, replace=False) if n_keep_other > 0 else np.empty(0, dtype=np.int64)
            pos_idx = np.concatenate([chosen_t, chosen_o])

        if len(neg_idx) > per_match_neg_cap:
            neg_idx = rng.choice(neg_idx, size=per_match_neg_cap, replace=False)

        keep = np.concatenate([pos_idx, neg_idx])
        keep.sort()

        all_X.append(m_X_arr[keep])
        all_ydelta.append(m_yd_arr[keep])
        all_yfire.append(m_yf_arr[keep])
        all_type.append(m_tp_arr[keep])
        all_clip.append(m_cl_arr[keep])

        total_pos += len(pos_idx)
        total_neg += len(neg_idx)
        pbar.set_postfix(pos=total_pos, neg=total_neg, map=map_name)

        if total_pos >= int(target_pos * 1.15) and total_neg >= target_neg:
            break

    pbar.close()

    if not all_X:
        raise RuntimeError("No sequences extracted! Check network access / HF_TOKEN.")

    X = np.concatenate(all_X, axis=0)
    y_delta = np.concatenate(all_ydelta, axis=0)
    y_fire = np.concatenate(all_yfire, axis=0)
    seq_type = np.concatenate(all_type, axis=0)
    clip_id = np.concatenate(all_clip, axis=0)

    # Final exact balancing & capping to --max-sequences
    pos_idx = np.where(seq_type != SEQ_NEG)[0]
    neg_idx = np.where(seq_type == SEQ_NEG)[0]

    final_pos_n = min(len(pos_idx), target_pos)
    final_neg_n = min(len(neg_idx), max(100, int(round(final_pos_n * args.neg_ratio))), args.max_sequences - final_pos_n)

    if len(pos_idx) > final_pos_n:
        pos_idx = rng.choice(pos_idx, size=final_pos_n, replace=False)
    if len(neg_idx) > final_neg_n:
        neg_idx = rng.choice(neg_idx, size=final_neg_n, replace=False)

    final_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(final_idx)

    X = X[final_idx]
    y_delta = y_delta[final_idx]
    y_fire = y_fire[final_idx]
    seq_type = seq_type[final_idx]
    clip_id = clip_id[final_idx]

    n_snap = int(np.count_nonzero((seq_type & SEQ_SNAP) != 0))
    n_track = int(np.count_nonzero((seq_type & SEQ_TRACK) != 0))
    n_fire = int(np.count_nonzero((seq_type & SEQ_FIRE) != 0))
    n_neg = int(np.count_nonzero(seq_type == SEQ_NEG))
    n_pos = len(X) - n_neg

    np.savez_compressed(
        out_path,
        X=X,
        y_delta=y_delta,
        y_fire=y_fire,
        seq_type=seq_type,
        clip_id=clip_id,
        prefiltered=np.array(True),
    )

    print(
        f"\nSaved {len(X):,} sequences to {out_path}\n"
        f"  X shape:       {X.shape} (dtype={X.dtype})\n"
        f"  Engaged pos:   {n_pos:,} (snap={n_snap:,}, moving_track={n_track:,}, fire={n_fire:,})\n"
        f"  Clean neg:     {n_neg:,} ({100.0 * n_neg / max(1, len(X)):.1f}%)\n"
        f"  Unique clips:  {len(np.unique(clip_id)):,}\n"
        f"  y_fire=1 rate: {100.0 * float(y_fire.mean()):.1f}%"
    )


if __name__ == "__main__":
    main()
