#!/usr/bin/env python3
"""
Pure-stdlib + ffmpeg CS2 aim_botz video scorer.
Works on both macOS and Windows with zero Python third-party dependencies.

Detects CS2 bottom-center kill-card flashes (x=615..665, y=625..670 on 1280x720)
sampled at 20 fps, reports exact kill timestamps, duration, FPS, and kills_per_minute,
and optionally cuts a tight kills-only highlight reel (--cut-highlights <out.mp4>).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROI_X = 615
ROI_Y = 625
ROI_W = 50
ROI_H = 45
SAMPLE_FPS = 20


def probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)

    streams = info.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise RuntimeError(f"No video stream found in {video_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(vstream["width"])
    height = int(vstream["height"])

    def _parse_rate(rate_str: str | None) -> float:
        if not rate_str or rate_str == "0/0":
            return 0.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            d = float(den)
            return float(num) / d if d != 0.0 else 0.0
        return float(rate_str)

    fps = _parse_rate(vstream.get("avg_frame_rate")) or _parse_rate(vstream.get("r_frame_rate"))

    dur_str = info.get("format", {}).get("duration") or vstream.get("duration")
    duration = float(dur_str) if dur_str is not None else 0.0

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration,
        "has_audio": has_audio,
    }


def detect_kill_flashes(
    video_path: Path,
    width: int,
    height: int,
    sample_fps: int = SAMPLE_FPS,
    on_thresh: int = 150,
    off_thresh: int = 80,
    retrigger_jump: int = 200,
    min_gap_sec: float = 0.50,
) -> list[dict[str, float]]:
    """
    Stream the 50x45 bottom-center kill-card ROI at 20 fps via ffmpeg rawvideo rgb24
    and detect kill-card flash onset timestamps.
    """
    vf_parts = [f"fps={sample_fps}"]
    if width != 1280 or height != 720:
        vf_parts.append("scale=1280:720")
    vf_parts.append(f"crop={ROI_W}:{ROI_H}:{ROI_X}:{ROI_Y}")
    vf = ",".join(vf_parts)

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    frame_bytes = ROI_W * ROI_H * 3
    counts: list[int] = []

    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        # Count bright white/cyan flash pixels (R>200, G>200, B>200)
        white = 0
        for i in range(0, frame_bytes, 3):
            if buf[i] > 200 and buf[i + 1] > 200 and buf[i + 2] > 200:
                white += 1
        counts.append(white)

    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (code {ret}): {stderr_out.strip()}")

    kills: list[dict[str, float]] = []
    in_flash = False
    last_kill_t = -1e9
    prev_c = 0

    for idx, c in enumerate(counts):
        t = idx / float(sample_fps)
        if not in_flash:
            if c >= on_thresh and (t - last_kill_t) >= min_gap_sec:
                kills.append({"t": round(t, 3), "onset_px": c, "peak_px": c})
                in_flash = True
                last_kill_t = t
        else:
            if kills and c > kills[-1]["peak_px"]:
                kills[-1]["peak_px"] = c
            # Handle rapid consecutive kills while previous card is still fading
            if c >= on_thresh and (c - prev_c) >= retrigger_jump and (t - last_kill_t) >= min_gap_sec:
                kills.append({"t": round(t, 3), "onset_px": c, "peak_px": c})
                last_kill_t = t
            elif c < off_thresh:
                in_flash = False
        prev_c = c

    return kills


def merge_intervals(intervals: list[tuple[float, float]], gap_merge: float = 0.25) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        p_start, p_end = merged[-1]
        if start <= p_end + gap_merge:
            merged[-1] = (p_start, max(p_end, end))
        else:
            merged.append((start, end))
    return merged


def cut_highlights(
    video_path: Path,
    out_path: Path,
    kill_times: list[float],
    duration_s: float,
    has_audio: bool,
    pre_sec: float = 1.5,
    post_sec: float = 1.0,
) -> list[tuple[float, float]]:
    if not kill_times:
        raise RuntimeError("No kills detected; nothing to cut for highlights.")

    raw_clips = [(max(0.0, t - pre_sec), min(duration_s, t + post_sec)) for t in kill_times]
    clips = merge_intervals(raw_clips)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for i, (s, e) in enumerate(clips):
        filter_parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]")
        concat_inputs.append(f"[v{i}]")
        if has_audio:
            filter_parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]")
            concat_inputs.append(f"[a{i}]")

    n = len(clips)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[outv][outa]")
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[outv]")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[outv]",
    ]
    if has_audio:
        cmd += ["-map", "[outa]", "-c:a", "aac", "-b:a", "128k"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return clips


def main() -> None:
    p = argparse.ArgumentParser(description="Score CS2 aim_botz MP4 by counting kill-card flashes (stdlib + ffmpeg)")
    p.add_argument("video", help="Path to recorded CS2 aim_botz .mp4")
    p.add_argument("--on-thresh", type=int, default=150, help="White pixel count threshold to trigger kill flash")
    p.add_argument("--off-thresh", type=int, default=80, help="White pixel count threshold to reset flash state")
    p.add_argument("--min-gap", type=float, default=0.50, help="Minimum seconds between consecutive kills")
    p.add_argument("--cut-highlights", default="", help="Optional output .mp4 path for tight kills-only highlights")
    p.add_argument("--pre", type=float, default=1.5, help="Seconds before each kill in highlight reel")
    p.add_argument("--post", type=float, default=1.0, help="Seconds after each kill in highlight reel")
    p.add_argument("--out-json", default="", help="Optional JSONL file path to append score record")
    args = p.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    meta = probe_video(video_path)
    kills = detect_kill_flashes(
        video_path=video_path,
        width=meta["width"],
        height=meta["height"],
        sample_fps=SAMPLE_FPS,
        on_thresh=args.on_thresh,
        off_thresh=args.off_thresh,
        min_gap_sec=args.min_gap,
    )

    duration_s = meta["duration_s"]
    kill_times = [k["t"] for k in kills]
    kpm = (len(kills) / duration_s * 60.0) if duration_s > 0.0 else 0.0

    print("=" * 72)
    print(f"CS2 Video Score: {video_path.name}")
    print(
        f"Resolution: {meta['width']}x{meta['height']} | FPS: {meta['fps']:.2f} | "
        f"Duration: {duration_s:.2f}s"
    )
    print(f"Kills: {len(kills)} | Kills/min: {kpm:.2f}")
    if kill_times:
        ts_str = ", ".join(f"{t:.2f}s" for t in kill_times)
        print(f"Timestamps: {ts_str}")
    else:
        print("Timestamps: (none)")
    print("=" * 72)

    clips_written: list[list[float]] = []
    if args.cut_highlights:
        out_mp4 = Path(args.cut_highlights).resolve()
        if kill_times:
            clips = cut_highlights(
                video_path=video_path,
                out_path=out_mp4,
                kill_times=kill_times,
                duration_s=duration_s,
                has_audio=meta["has_audio"],
                pre_sec=args.pre,
                post_sec=args.post,
            )
            clips_written = [[round(s, 3), round(e, 3)] for s, e in clips]
            total_hl = sum(e - s for s, e in clips)
            print(f"Highlights written -> {out_mp4} ({len(clips)} segments, {total_hl:.2f}s total)")
        else:
            print("Skipping --cut-highlights: 0 kills detected.")

    if args.out_json:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "video": str(video_path),
            "width": meta["width"],
            "height": meta["height"],
            "fps": round(meta["fps"], 3),
            "duration_s": round(duration_s, 3),
            "kills": len(kills),
            "kills_per_minute": round(kpm, 3),
            "kill_timestamps_s": kill_times,
            "highlights_clips_s": clips_written,
        }
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"Appended JSON record -> {out_json}")


if __name__ == "__main__":
    main()
