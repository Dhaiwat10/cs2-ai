#!/usr/bin/env python3
"""
Quick mouse calibration test for CS2.
Computes counts-per-degree from CS2's m_yaw (default 0.022) and your in-game sensitivity,
then performs a clean 90-degree horizontal turn so you can visually verify calibration.
"""

import argparse
import time

from win_input import move_relative


def degrees_to_counts(deg: float, sens: float, m_yaw: float = 0.022) -> int:
    return int(round(deg / (m_yaw * sens)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sens", type=float, default=2.0, help="CS2 in-game sensitivity")
    p.add_argument("--m-yaw", type=float, default=0.022, help="CS2 m_yaw (default 0.022)")
    p.add_argument("--degrees", type=float, default=90.0)
    args = p.parse_args()

    total_counts = degrees_to_counts(args.degrees, args.sens, args.m_yaw)
    print(f"sens={args.sens}, m_yaw={args.m_yaw} -> {args.degrees} deg = {total_counts} mouse counts")
    print("Focus the CS2 window! Turning in 3 seconds...")
    time.sleep(3.0)

    steps = 30
    per_step = total_counts // steps
    rem = total_counts - per_step * steps
    for i in range(steps):
        move_relative(per_step + (1 if i < rem else 0), 0)
        time.sleep(0.01)
    print("Done. If you turned exactly 90 degrees, your --sens matches CS2.")


if __name__ == "__main__":
    main()
