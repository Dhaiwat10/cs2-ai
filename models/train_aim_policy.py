#!/usr/bin/env python3
"""
Train Stage 2 AimFirePolicy on engaged pro combat sequences extracted from CounterStrike-1K.
Filters to frames where a pro player is actively aiming toward a visible enemy or firing
(plus a small balanced set of no-enemy negative frames so the policy stays still and doesn't fire when clear).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from aim_policy import AimFirePolicy


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage 2 Aim & Fire GRU policy")
    p.add_argument("--data", default="datasets/cs2_combat/aim_sequences.npz")
    p.add_argument("--out", default="runs/aim_policy")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--val-ratio", type=float, default=0.1)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(args.data)
    X_all = raw["X"].astype(np.float32)
    y_delta_all = np.clip(raw["y_delta"].astype(np.float32), -30.0, 30.0)
    y_fire_all = raw["y_fire"].astype(np.float32)

    # Filter to engaged pro combat frames (actively turning toward visible enemy or firing)
    vis = X_all[:, -1, 6] > 0.5
    dx = X_all[:, -1, 0]
    dyaw = y_delta_all[:, 0]
    toward = (dx * dyaw < -0.003) & (np.abs(dyaw) > 0.15)
    engaged_idx = np.where(vis & (toward | (y_fire_all > 0.5)))[0]

    # Add 20% clean negative (no-enemy) frames with zero delta and fire=0
    rng = np.random.default_rng(42)
    neg_pool = np.where((~vis) & (y_fire_all < 0.5))[0]
    n_neg = min(len(neg_pool), max(100, len(engaged_idx) // 4))
    neg_idx = rng.choice(neg_pool, size=n_neg, replace=False)

    keep = np.concatenate([engaged_idx, neg_idx])
    rng.shuffle(keep)
    X = X_all[keep]
    y_delta = y_delta_all[keep]
    y_fire = y_fire_all[keep]
    # Zero out tiny camera noise on negative no-enemy frames
    no_tgt = X[:, -1, 6] < 0.5
    y_delta[no_tgt] = 0.0
    y_fire[no_tgt] = 0.0

    print(f"Training on {len(engaged_idx)} engaged combat frames + {n_neg} negative frames = {len(X)} total")

    split = int(len(X) * (1.0 - args.val_ratio))
    train_ds = TensorDataset(
        torch.from_numpy(X[:split]),
        torch.from_numpy(y_delta[:split]),
        torch.from_numpy(y_fire[:split]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X[split:]),
        torch.from_numpy(y_delta[split:]),
        torch.from_numpy(y_fire[split:]),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = AimFirePolicy(in_features=X.shape[-1], hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    huber = nn.SmoothL1Loss(beta=1.5)
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, bd, bf in train_loader:
            bx, bd, bf = bx.to(device), bd.to(device), bf.to(device)
            opt.zero_grad()
            pred_d, pred_f = model(bx)
            loss = huber(pred_d, bd) + 1.0 * bce(pred_f, bf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * len(bx)
        sched.step()
        tr_loss /= max(1, len(train_ds))

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, bd, bf in val_loader:
                bx, bd, bf = bx.to(device), bd.to(device), bf.to(device)
                pred_d, pred_f = model(bx)
                loss = huber(pred_d, bd) + 1.0 * bce(pred_f, bf)
                va_loss += loss.item() * len(bx)
        va_loss /= max(1, len(val_ds))

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs} | train={tr_loss:.4f} | val={va_loss:.4f}")
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "in_features": X.shape[-1],
                    "hidden_dim": args.hidden_dim,
                    "seq_len": X.shape[1],
                },
                out_dir / "best.pt",
            )

    print(f"Best val loss: {best_val:.4f} -> saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
