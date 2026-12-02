#!/usr/bin/env python3
"""
Train Stage 2 AimFirePolicy on engaged pro combat sequences extracted from CounterStrike-Dataset.
Supports both v2 prefiltered datasets (build_aim_v2.py, with clip-level leak-free validation split)
and legacy datasets (build_dataset.py).

Uses Huber (SmoothL1) aim regression loss + class-weighted BCE firing loss, saves full metadata
(in_features, hidden_dim, seq_len, metrics) for seamless auto-loading in live/play_cs2.py,
and reports validation metrics: yaw_MAE_deg, pitch_MAE_deg, dir_acc%, fire_F1.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aim_policy import AimFirePolicy


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    huber: nn.Module,
    bce: nn.Module,
    fire_loss_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Compute validation loss + yaw_MAE_deg, pitch_MAE_deg, dir_acc%, fire_F1."""
    model.eval()
    total_loss = 0.0
    n_total = 0

    all_pred_d = []
    all_true_d = []
    all_pred_f = []
    all_true_f = []
    all_has_t = []
    all_vx = []

    with torch.no_grad():
        for bx, bd, bf in loader:
            bx, bd, bf = bx.to(device), bd.to(device), bf.to(device)
            pred_d, pred_f = model(bx)
            loss = huber(pred_d, bd) + fire_loss_weight * bce(pred_f, bf)
            total_loss += loss.item() * len(bx)
            n_total += len(bx)

            all_pred_d.append(pred_d.cpu().numpy())
            all_true_d.append(bd.cpu().numpy())
            all_pred_f.append(torch.sigmoid(pred_f).cpu().numpy())
            all_true_f.append(bf.cpu().numpy())
            all_has_t.append(bx[:, -1, 6].cpu().numpy())
            all_vx.append(bx[:, -1, 4].cpu().numpy())

    pred_d = np.concatenate(all_pred_d, axis=0)
    true_d = np.concatenate(all_true_d, axis=0)
    pred_p = np.concatenate(all_pred_f, axis=0)
    true_f = np.concatenate(all_true_f, axis=0)
    has_t = np.concatenate(all_has_t, axis=0) > 0.5
    moving = has_t & (np.abs(np.concatenate(all_vx, axis=0)) > 0.002)

    abs_err = np.abs(pred_d - true_d)
    yaw_mae_all = float(abs_err[:, 0].mean())
    pitch_mae_all = float(abs_err[:, 1].mean())
    if np.any(has_t):
        yaw_mae_vis = float(abs_err[has_t, 0].mean())
        pitch_mae_vis = float(abs_err[has_t, 1].mean())
    else:
        yaw_mae_vis = yaw_mae_all
        pitch_mae_vis = pitch_mae_all

    moving_yaw_mae = float(abs_err[moving, 0].mean()) if np.any(moving) else yaw_mae_vis

    # Directional accuracy on active horizontal aim turns (visible target & |true_dyaw| > 0.25 deg)
    turn_mask = has_t & (np.abs(true_d[:, 0]) > 0.25)
    if np.any(turn_mask):
        dir_acc_pct = float(100.0 * np.mean((pred_d[turn_mask, 0] * true_d[turn_mask, 0]) > 0.0))
    else:
        dir_acc_pct = 0.0

    pred_fire = pred_p >= 0.5
    true_fire = true_f >= 0.5
    tp = int(np.sum(pred_fire & true_fire))
    fp = int(np.sum(pred_fire & (~true_fire)))
    fn = int(np.sum((~pred_fire) & true_fire))
    fire_prec = tp / max(1, tp + fp)
    fire_rec = tp / max(1, tp + fn)
    fire_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    return {
        "val_loss": total_loss / max(1, n_total),
        "yaw_MAE_deg": yaw_mae_all,
        "pitch_MAE_deg": pitch_mae_all,
        "vis_yaw_MAE_deg": yaw_mae_vis,
        "vis_pitch_MAE_deg": pitch_mae_vis,
        "moving_yaw_MAE_deg": moving_yaw_mae,
        "dir_acc_pct": dir_acc_pct,
        "fire_F1": float(fire_f1),
        "fire_prec": float(fire_prec),
        "fire_rec": float(fire_rec),
    }


def make_train_val_indices(
    n: int,
    val_ratio: float,
    rng: np.random.Generator,
    clip_id: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free clip-level split when clip_id is available; otherwise shuffled index split."""
    if clip_id is not None:
        uniq = np.unique(clip_id)
        if len(uniq) >= 10:
            rng.shuffle(uniq)
            n_val_clips = max(1, int(round(len(uniq) * val_ratio)))
            val_clips = set(uniq[:n_val_clips].tolist())
            val_mask = np.isin(clip_id, list(val_clips))
            tr_idx = np.where(~val_mask)[0]
            va_idx = np.where(val_mask)[0]
            if len(tr_idx) > 0 and len(va_idx) > 0:
                rng.shuffle(tr_idx)
                return tr_idx, va_idx

    perm = rng.permutation(n)
    split = max(1, int(n * (1.0 - val_ratio)))
    return perm[:split], perm[split:]


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage 2 Aim & Fire GRU policy")
    p.add_argument("--data", default="datasets/cs2_combat/aim_sequences_v2.npz")
    p.add_argument("--out", default="runs/aim_policy")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--huber-beta", type=float, default=1.5)
    p.add_argument("--fire-loss-weight", type=float, default=1.0)
    p.add_argument("--fire-pos-weight", type=float, default=0.0, help="BCE pos_weight (<=0 = auto from train split)")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(args.data)
    X_all = raw["X"].astype(np.float32)
    y_delta_all = np.clip(raw["y_delta"].astype(np.float32), -30.0, 30.0)
    y_fire_all = raw["y_fire"].astype(np.float32)
    clip_id_all = raw["clip_id"].astype(np.int32) if "clip_id" in raw else None
    prefiltered = bool(raw["prefiltered"].item()) if "prefiltered" in raw else False

    if prefiltered:
        X = X_all
        y_delta = y_delta_all
        y_fire = y_fire_all
        clip_id = clip_id_all
        no_tgt = X[:, -1, 6] < 0.5
        y_delta[no_tgt] = 0.0
        y_fire[no_tgt] = 0.0
        n_neg = int(np.sum(no_tgt))
        n_pos = len(X) - n_neg
        print(f"Loaded prefiltered v2 dataset: {n_pos:,} engaged + {n_neg:,} negative = {len(X):,} total")
    else:
        # Legacy aim_sequences.npz filter: keep engaged snap, moving-target tracking, and firing frames
        vis = X_all[:, -1, 6] > 0.5
        dx = X_all[:, -1, 0]
        vx = X_all[:, -1, 4]
        dyaw = y_delta_all[:, 0]
        toward = (dx * dyaw < -0.003) & (np.abs(dyaw) > 0.15)
        track = (np.abs(vx) > 0.002) & ((dx * dyaw < -0.0005) | (np.abs(dx) < 0.07))
        engaged_idx = np.where(vis & (toward | track | (y_fire_all > 0.5)))[0]

        neg_pool = np.where((~vis) & (y_fire_all < 0.5))[0]
        n_neg = min(len(neg_pool), max(100, len(engaged_idx) // 4))
        neg_idx = rng.choice(neg_pool, size=n_neg, replace=False) if n_neg > 0 else np.empty(0, dtype=np.int64)

        keep = np.concatenate([engaged_idx, neg_idx])
        rng.shuffle(keep)
        X = X_all[keep]
        y_delta = y_delta_all[keep]
        y_fire = y_fire_all[keep]
        clip_id = clip_id_all[keep] if clip_id_all is not None else None
        no_tgt = X[:, -1, 6] < 0.5
        y_delta[no_tgt] = 0.0
        y_fire[no_tgt] = 0.0
        print(f"Filtered legacy dataset: {len(engaged_idx):,} engaged + {n_neg:,} negative = {len(X):,} total")

    tr_idx, va_idx = make_train_val_indices(len(X), args.val_ratio, rng, clip_id=clip_id)
    split_kind = "clip-level (leak-free)" if clip_id is not None else "random"
    print(f"Split ({split_kind}): train={len(tr_idx):,}, val={len(va_idx):,} | device={device} | hidden_dim={args.hidden_dim}")

    train_ds = TensorDataset(
        torch.from_numpy(X[tr_idx]),
        torch.from_numpy(y_delta[tr_idx]),
        torch.from_numpy(y_fire[tr_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X[va_idx]),
        torch.from_numpy(y_delta[va_idx]),
        torch.from_numpy(y_fire[va_idx]),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = AimFirePolicy(in_features=int(X.shape[-1]), hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    if args.fire_pos_weight > 0.0:
        pos_w = float(args.fire_pos_weight)
    else:
        tr_fire = y_fire[tr_idx]
        n_fpos = float(np.sum(tr_fire >= 0.5))
        n_fneg = float(len(tr_fire) - n_fpos)
        pos_w = float(np.clip(n_fneg / max(1.0, n_fpos), 0.5, 4.0))
    print(f"Loss: Huber(beta={args.huber_beta}) + {args.fire_loss_weight} * WeightedBCE(pos_weight={pos_w:.2f})")

    huber = nn.SmoothL1Loss(beta=args.huber_beta)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_val = float("inf")
    best_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, bd, bf in train_loader:
            bx, bd, bf = bx.to(device), bd.to(device), bf.to(device)
            opt.zero_grad()
            pred_d, pred_f = model(bx)
            loss = huber(pred_d, bd) + args.fire_loss_weight * bce(pred_f, bf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(bx)
        sched.step()
        tr_loss /= max(1, len(train_ds))

        metrics = evaluate(model, val_loader, huber, bce, args.fire_loss_weight, device)
        va_loss = metrics["val_loss"]

        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train={tr_loss:.4f} | val={va_loss:.4f} | "
                f"yaw_MAE={metrics['yaw_MAE_deg']:.3f}deg | pitch_MAE={metrics['pitch_MAE_deg']:.3f}deg | "
                f"dir_acc={metrics['dir_acc_pct']:.1f}% | fire_F1={metrics['fire_F1']:.3f}"
            )
        if va_loss < best_val:
            best_val = va_loss
            best_metrics = metrics
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "in_features": int(X.shape[-1]),
                    "hidden_dim": int(args.hidden_dim),
                    "seq_len": int(X.shape[1]),
                    "val_loss": float(va_loss),
                    "yaw_MAE_deg": float(metrics["yaw_MAE_deg"]),
                    "pitch_MAE_deg": float(metrics["pitch_MAE_deg"]),
                    "dir_acc_pct": float(metrics["dir_acc_pct"]),
                    "fire_F1": float(metrics["fire_F1"]),
                },
                best_path,
            )

    print(
        f"\nBest checkpoint saved to {best_path} (val_loss={best_val:.4f}):\n"
        f"  yaw_MAE_deg        = {best_metrics['yaw_MAE_deg']:.3f} deg "
        f"(visible={best_metrics['vis_yaw_MAE_deg']:.3f} deg, moving_target={best_metrics['moving_yaw_MAE_deg']:.3f} deg)\n"
        f"  pitch_MAE_deg      = {best_metrics['pitch_MAE_deg']:.3f} deg "
        f"(visible={best_metrics['vis_pitch_MAE_deg']:.3f} deg)\n"
        f"  dir_acc%           = {best_metrics['dir_acc_pct']:.2f}%\n"
        f"  fire_F1            = {best_metrics['fire_F1']:.4f} "
        f"(prec={best_metrics['fire_prec']:.3f}, rec={best_metrics['fire_rec']:.3f})"
    )


if __name__ == "__main__":
    main()
