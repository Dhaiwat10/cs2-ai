#!/usr/bin/env python3
"""
Stream a single sample from ArnieRamesh/CounterStrike-1K-720-wds on Hugging Face
and print its keys, types, and shapes so we can verify the exact schema.
"""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def summarize_value(v):
    if isinstance(v, np.ndarray):
        return f"ndarray(shape={v.shape}, dtype={v.dtype})"
    if isinstance(v, bytes):
        return f"bytes(len={len(v)})"
    if isinstance(v, dict):
        return f"dict(keys={list(v.keys())[:12]})"
    if isinstance(v, list):
        return f"list(len={len(v)})"
    return f"{type(v).__name__}: {repr(v)[:120]}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="ArnieRamesh/CounterStrike-1K-720-wds")
    p.add_argument("--split", default="train")
    p.add_argument("--num-samples", type=int, default=1)
    args = p.parse_args()

    token = os.getenv("HF_TOKEN") or None
    print(f"Streaming from {args.repo} (split={args.split})...")
    ds = load_dataset(args.repo, split=args.split, streaming=True, token=token)

    for idx, sample in enumerate(ds):
        print(f"\n=== Sample {idx} ===")
        for k, v in sample.items():
            print(f"  {k:20s} -> {summarize_value(v)}")
            if isinstance(v, bytes) and k.endswith("npy"):
                arr = np.load(io.BytesIO(v), allow_pickle=True)
                print(f"      decoded npy: shape={arr.shape}, dtype={arr.dtype}")
                if arr.dtype.names:
                    print(f"      fields: {arr.dtype.names}")
            elif isinstance(v, bytes) and k.endswith("json"):
                obj = json.loads(v.decode("utf-8"))
                print(f"      decoded json keys: {list(obj.keys())[:15] if isinstance(obj, dict) else type(obj)}")
        if idx + 1 >= args.num_samples:
            break


if __name__ == "__main__":
    main()
