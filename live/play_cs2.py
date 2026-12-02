#!/usr/bin/env python3
"""
True 60.0 FPS closed-loop CS2 neural player + realtime 60 FPS H.264 MP4 recorder (Windows L4 GPU VM).
Pipeline:
  - Capture + Recording thread: locked 60.00 Hz DXGI capture -> background ffmpeg libx264 ultrafast
  - Stage 1 (Inference loop): YOLO11s-pose (Fused FP16 PyTorch CUDA Graph, 640x384)
             Trained on ArnieRamesh/CounterStrike-Dataset (+ mask copy-paste aug)
             Outputs player bounding box + exact pixel head keypoint (hx, hy)
  - Stage 2: AimFirePolicy GRU trained on ArnieRamesh/CounterStrike-Dataset
  - Control: Exact 16:9 pinhole projection + 2-phase Smooth-Flick -> Settle -> Micro-Lock 1-Tap
             Eliminates DXGI capture-lag oscillation & recoil fighting -> crisp AK-47 1-tap headshots
"""

import argparse
import ctypes
import math
import queue
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from aim_policy import AimFirePolicy
from win_input import move_relative, set_left_button

# Exact CS2 16:9 pinhole projection (default 4:3 fov 90 -> tan(hfov/2) = 4/3, tan(vfov/2) = 3/4)
TAN_HFOV_HALF = 4.0 / 3.0  # HFOV = 2 * atan(4/3) = 106.2602 deg
TAN_VFOV_HALF = 3.0 / 4.0  # VFOV = 2 * atan(3/4) = 73.7398 deg
CS2_HFOV_16_9 = 106.2602
CS2_VFOV_16_9 = 73.7398


def send_netcon(port: int, commands: list[str], wait_s: float = 0.2) -> str:
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        s.settimeout(0.5)
        for c in commands:
            s.sendall((c + "\n").encode("utf-8"))
            time.sleep(0.05)
        if wait_s > 0:
            time.sleep(wait_s)
        try:
            out = s.recv(8192).decode("utf-8", "ignore")
        except Exception:
            out = ""
        s.close()
        return out
    except Exception as e:
        return f"netcon error: {e}"


def focus_cs2_and_get_region():
    import win32con
    import win32gui

    cs2_hwnd = None

    def cb(h, _):
        nonlocal cs2_hwnd
        if win32gui.IsWindowVisible(h):
            t = win32gui.GetWindowText(h)
            if t in ("Steam", "Server Manager"):
                win32gui.ShowWindow(h, win32con.SW_MINIMIZE)
            elif "Counter-Strike" in t:
                cs2_hwnd = h

    win32gui.EnumWindows(cb, None)
    if not cs2_hwnd:
        return (0, 40, 1280, 760)

    win32gui.ShowWindow(cs2_hwnd, win32con.SW_RESTORE)
    ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
    try:
        win32gui.SetForegroundWindow(cs2_hwnd)
    except Exception:
        pass
    ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
    time.sleep(0.25)

    l, t, r, b = win32gui.GetClientRect(cs2_hwnd)
    sx, sy = win32gui.ClientToScreen(cs2_hwnd, (l, t))
    ex, ey = win32gui.ClientToScreen(cs2_hwnd, (r, b))
    sx, sy = max(0, sx), max(0, sy)
    ex, ey = min(1280, ex), min(800, ey)
    ctypes.windll.user32.SetCursorPos((sx + ex) // 2, (sy + ey) // 2)
    ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
    ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
    return (sx, sy, ex, ey)


def build_ffmpeg_cmd(
    out_path: str,
    width: int,
    height: int,
    fps: int,
    audio_device: str = "",
) -> list[str]:
    """Build ffmpeg command for locked-FPS rawvideo (+ optional Windows dshow audio)."""
    audio_dev = audio_device.strip()
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_dev:
        cmd.extend(
            [
                "-f",
                "dshow",
                "-rtbufsize",
                "100M",
                "-i",
                f"audio={audio_dev}",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]
        )
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-crf",
            "19",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if audio_dev:
        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
            ]
        )
    cmd.extend(
        [
            "-movflags",
            "+faststart",
            out_path,
        ]
    )
    return cmd


class AsyncVideoRecorder:
    """Fast background-thread ffmpeg libx264 ultrafast recorder (+ optional synced dshow audio)."""

    def __init__(self, out_path: str, width: int, height: int, fps: int, audio_device: str = ""):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.out_path = out_path
        self.audio_device = audio_device.strip()
        self.err_log_path = str(Path(out_path).with_suffix(".ffmpeg.log"))
        self.err_file = open(self.err_log_path, "wb")
        self.cmd = build_ffmpeg_cmd(out_path, width, height, fps, audio_device=self.audio_device)
        header = f"[AsyncVideoRecorder] audio_device={self.audio_device!r}\n[AsyncVideoRecorder] cmd={self.cmd}\n"
        self.err_file.write(header.encode("utf-8", errors="replace"))
        self.err_file.flush()
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self.err_file,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.q: queue.Queue = queue.Queue(maxsize=360)
        self.written = 0
        self.dropped = 0
        self.pipe_error: str | None = None
        self.returncode: int | None = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while True:
            frame = self.q.get()
            if frame is None:
                break
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(frame.tobytes())
                    self.written += 1
            except Exception as e:
                self.pipe_error = f"{type(e).__name__}: {e}"
                break

    def push(self, frame: np.ndarray):
        try:
            self.q.put_nowait(frame.copy())
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=20)
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.returncode = self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.returncode = self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.returncode = self.proc.wait(timeout=5)
        try:
            if self.returncode not in (0, None) or self.pipe_error:
                msg = (
                    f"\n[AsyncVideoRecorder] ERROR: ffmpeg exited with code={self.returncode} "
                    f"pipe_error={self.pipe_error!r} audio_device={self.audio_device!r} "
                    f"(if audio_device failed to open, verify exact Windows dshow device name).\n"
                )
                self.err_file.write(msg.encode("utf-8", errors="replace"))
                self.err_file.flush()
            self.err_file.close()
        except Exception:
            pass


class LockedFPSCapture:
    """
    Runs DXGI capture on a precision-paced 60.00 Hz thread:
      - Pushes every frame to the video recorder at locked 60.00 FPS (true 1.00x real-time)
      - Exposes the latest frame + timestamp to the neural inference loop without stalling
    """

    def __init__(self, cam, fps: int, recorder: AsyncVideoRecorder | None):
        self.cam = cam
        self.fps = fps
        self.recorder = recorder
        self.latest_frame: np.ndarray | None = None
        self.latest_ts: float = 0.0
        self.frame_seq: int = 0
        self.captured: int = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        period = 1.0 / float(self.fps)
        next_t = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.004, next_t - now))
                continue
            frame = self.cam.get_latest_frame()
            if frame is not None:
                self.latest_frame = frame
                self.latest_ts = time.perf_counter()
                self.frame_seq += 1
                self.captured += 1
                if self.recorder is not None:
                    self.recorder.push(frame)
            next_t += period
            if time.perf_counter() - next_t > period * 2.0:
                next_t = time.perf_counter()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)


class CUDAGraphPoseDetector:
    """
    Fused FP16 YOLO11s-pose captured inside a single PyTorch CUDA Graph.
    Eliminates Windows WDDM per-layer launch overhead.
    """

    def __init__(self, weights_path: str, img_w: int = 1280, img_h: int = 720, net_w: int = 640):
        if net_w <= 0 or (net_w % 32) != 0:
            raise ValueError(f"net_w must be a positive multiple of 32 (e.g. 640 or 800), got {net_w}")
        self.img_w = img_w
        self.img_h = img_h
        self.net_w = net_w
        self.scaled_h = int(round(img_h * (net_w / img_w)))
        pad_total = (32 - (self.scaled_h % 32)) % 32
        self.pad_top = pad_total // 2
        self.net_h = self.scaled_h + pad_total

        yolo = YOLO(weights_path)
        self.net = yolo.model.to("cuda").half().eval()
        self.net.fuse()

        self.static_in = torch.full((1, 3, self.net_h, self.net_w), 114.0 / 255.0, device="cuda", dtype=torch.half)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                _ = self.net(self.static_in)
        torch.cuda.current_stream().wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = self.net(self.static_in)[0]
        torch.cuda.synchronize()

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.35):
        resized = cv2.resize(frame_bgr, (self.net_w, self.scaled_h), interpolation=cv2.INTER_LINEAR)
        t = (
            torch.from_numpy(resized)
            .to("cuda", non_blocking=True)
            .permute(2, 0, 1)
            .flip(0)
            .half()
            .unsqueeze(0)
            / 255.0
        )
        self.static_in[:, :, self.pad_top : self.pad_top + self.scaled_h, :].copy_(t)
        self.graph.replay()

        out = self.static_out[0]
        scores = out[4]
        mask = scores >= conf_thresh
        if not mask.any():
            return []

        cand = out[:, mask]
        cx, cy, w, h, sc, kx, ky = cand[0], cand[1], cand[2], cand[3], cand[4], cand[5], cand[6]
        boxes = torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=1)
        keep = torchvision.ops.nms(boxes.float(), sc.float(), 0.45)

        b_np = boxes[keep].cpu().numpy()
        s_np = sc[keep].cpu().numpy()
        kx_np = kx[keep].cpu().numpy()
        ky_np = ky[keep].cpu().numpy()

        inv_w = 1.0 / float(self.net_w)
        inv_h = 1.0 / float(self.scaled_h)
        pt = float(self.pad_top)

        dets = []
        for (x1, y1, x2, y2), s_val, px, py in zip(b_np, s_np, kx_np, ky_np):
            nx1 = float(x1 * inv_w)
            ny1 = float((y1 - pt) * inv_h)
            nx2 = float(x2 * inv_w)
            ny2 = float((y2 - pt) * inv_h)
            kxn = float(px * inv_w)
            kyn = float((py - pt) * inv_h)
            dets.append((nx1, ny1, nx2, ny2, float(s_val), kxn, kyn))
        return dets


def clamp_yaw_delta(yaw_offset_deg: float, dyaw_deg: float, max_yaw_deg: float | None) -> float:
    """Clamp requested yaw delta so yaw_offset_deg stays inside [-max_yaw_deg, +max_yaw_deg]."""
    if max_yaw_deg is None or max_yaw_deg <= 0.0:
        return dyaw_deg
    target_yaw = float(np.clip(yaw_offset_deg + dyaw_deg, -max_yaw_deg, max_yaw_deg))
    return target_yaw - yaw_offset_deg


class TargetVelocityTracker:
    """Tracks target world-angle angular velocity (deg/s) across consecutive detections via EMA."""

    def __init__(
        self,
        alpha: float = 0.5,
        max_vel_deg_s: float = 45.0,
        match_yaw_deg: float = 6.0,
        match_pitch_deg: float = 4.0,
        min_dt: float = 0.015,
        max_dt: float = 0.35,
    ):
        self.alpha = alpha
        self.max_vel_deg_s = max_vel_deg_s
        self.match_yaw_deg = match_yaw_deg
        self.match_pitch_deg = match_pitch_deg
        self.min_dt = min_dt
        self.max_dt = max_dt
        self.last_world_yaw: float | None = None
        self.last_world_pitch: float | None = None
        self.last_ts: float | None = None
        self.vel_yaw_deg_s: float = 0.0
        self.vel_pitch_deg_s: float = 0.0

    def reset(self) -> None:
        self.last_world_yaw = None
        self.last_world_pitch = None
        self.last_ts = None
        self.vel_yaw_deg_s = 0.0
        self.vel_pitch_deg_s = 0.0

    def expire_if_stale(self, now_ts: float) -> None:
        if self.last_ts is not None and (now_ts - self.last_ts) >= self.max_dt:
            self.reset()

    def update(self, world_yaw: float, world_pitch: float, ts: float) -> tuple[float, float]:
        if self.last_ts is None or self.last_world_yaw is None or self.last_world_pitch is None:
            self.last_world_yaw = world_yaw
            self.last_world_pitch = world_pitch
            self.last_ts = ts
            self.vel_yaw_deg_s = 0.0
            self.vel_pitch_deg_s = 0.0
            return self.vel_yaw_deg_s, self.vel_pitch_deg_s

        dt = ts - self.last_ts
        dy = world_yaw - self.last_world_yaw
        dp = world_pitch - self.last_world_pitch
        same_target = abs(dy) <= self.match_yaw_deg and abs(dp) <= self.match_pitch_deg

        if same_target and dt <= self.min_dt:
            return self.vel_yaw_deg_s, self.vel_pitch_deg_s

        if same_target and self.min_dt < dt < self.max_dt:
            inst_vy = float(np.clip(dy / dt, -self.max_vel_deg_s, self.max_vel_deg_s))
            inst_vp = float(np.clip(dp / dt, -self.max_vel_deg_s, self.max_vel_deg_s))
            self.vel_yaw_deg_s = float(
                np.clip(
                    self.alpha * inst_vy + (1.0 - self.alpha) * self.vel_yaw_deg_s,
                    -self.max_vel_deg_s,
                    self.max_vel_deg_s,
                )
            )
            self.vel_pitch_deg_s = float(
                np.clip(
                    self.alpha * inst_vp + (1.0 - self.alpha) * self.vel_pitch_deg_s,
                    -self.max_vel_deg_s,
                    self.max_vel_deg_s,
                )
            )
        else:
            self.vel_yaw_deg_s = 0.0
            self.vel_pitch_deg_s = 0.0

        self.last_world_yaw = world_yaw
        self.last_world_pitch = world_pitch
        self.last_ts = ts
        return self.vel_yaw_deg_s, self.vel_pitch_deg_s


def compute_aim_step(
    err_yaw: float,
    err_pitch: float,
    nn_dyaw: float,
    nn_dpitch: float,
    vel_yaw_deg_s: float = 0.0,
    moving_bots: bool = False,
    lead_ms: float = 95.0,
) -> tuple[bool, float, float, float]:
    """
    Compute (is_phase2_snap, cmd_yaw_deg, cmd_pitch_deg, lead_yaw_deg).
    - Stationary mode: 4.5/3.5 deg Phase 2 window, exact pinhole snap, 0.98/0.02 Phase 1 blend.
    - Moving-bots mode: 5.5/4.0 deg Phase 2 window, predictive velocity lead_yaw,
      and higher Stage 2 AimFirePolicy GRU blend (0.20 * nn_dyaw).
    """
    if moving_bots:
        lead_yaw = vel_yaw_deg_s * (lead_ms / 1000.0)
        if abs(err_yaw) <= 5.5 and abs(err_pitch) <= 4.0:
            snap_yaw = float(np.clip(err_yaw + lead_yaw, -12.0, 12.0))
            return True, snap_yaw, err_pitch, lead_yaw
        total_yaw = float(np.clip(0.98 * (err_yaw + lead_yaw) + 0.20 * nn_dyaw, -55.0, 55.0))
        total_pitch = float(np.clip(0.98 * err_pitch + 0.02 * nn_dpitch, -20.0, 20.0))
        return False, total_yaw, total_pitch, lead_yaw

    if abs(err_yaw) <= 4.5 and abs(err_pitch) <= 3.5:
        return True, err_yaw, err_pitch, 0.0
    total_yaw = float(np.clip(0.98 * err_yaw + 0.02 * nn_dyaw, -55.0, 55.0))
    total_pitch = float(np.clip(0.98 * err_pitch + 0.01 * nn_dpitch, -20.0, 20.0))
    return False, total_yaw, total_pitch, 0.0


def pick_best_pose_target(
    dets: list,
    img_w: int,
    img_h: int,
    blacklist: list[tuple[float, float, float]],
    now: float,
    yaw_offset_deg: float = 0.0,
    pitch_offset_deg: float = 0.0,
    head_y_bias: float = 0.0,
    min_ny1: float = 0.16,
    max_world_yaw_deg: float | None = None,
):
    """
    Pick visible player closest to crosshair (excluding temporarily blacklisted world-angle targets
    and any candidate outside [-max_world_yaw_deg, +max_world_yaw_deg] when corridor lock is active).
    Uses exact YOLO-Pose head keypoint (hx, hy) if valid; falls back to ny1 + 0.17 * bh.
    When head_y_bias == 0.0, uses the exact raw predicted head keypoint with no floor.
    """
    candidates = []
    for nx1, ny1, nx2, ny2, s, kx, ky in dets:
        bw, bh = nx2 - nx1, ny2 - ny1
        if ny1 < min_ny1 or ny2 > 0.92 or bw > 0.55 or bh < 0.022:
            continue
        aspect = bw / max(bh, 1e-4)
        if aspect < 0.15 or aspect > 1.30:
            continue

        cx = (nx1 + nx2) * 0.5
        hx, hy = cx, ny1 + bh * 0.17
        if (nx1 - 0.02) <= kx <= (nx2 + 0.02) and (ny1 - 0.02) <= ky <= (ny1 + bh * 0.50):
            if head_y_bias > 0.0:
                hx, hy = kx, ky + max(bh * head_y_bias, 0.0035)
            else:
                hx, hy = kx, ky + bh * head_y_bias

        cand_dx = hx - 0.5
        cand_dy = hy - 0.5
        cand_err_yaw = -math.degrees(math.atan(2.0 * cand_dx * TAN_HFOV_HALF))
        cand_err_pitch = math.degrees(math.atan(2.0 * cand_dy * TAN_VFOV_HALF))
        cand_world_yaw = yaw_offset_deg + cand_err_yaw
        cand_world_pitch = pitch_offset_deg + cand_err_pitch

        if max_world_yaw_deg is not None and abs(cand_world_yaw) > max_world_yaw_deg:
            continue

        if any(
            now < exp and abs(cand_world_yaw - byaw) < 3.5 and abs(cand_world_pitch - bpitch) < 3.0
            for byaw, bpitch, exp in blacklist
        ):
            continue

        raw_box = (nx1 * img_w, ny1 * img_h, nx2 * img_w, ny2 * img_h)
        candidates.append((hx, hy, bw, bh, raw_box, s))

    if not candidates:
        return None
    return min(candidates, key=lambda b: (b[0] - 0.5) ** 2 + (b[1] - 0.5) ** 2)


def format_run_scorecard(
    duration_s: float,
    rec_frames: int,
    steps: int,
    avg_det_ms: float,
    flicks: int,
    taps: int,
    blacklists: int,
    avg_err_before_tap_deg: float,
    unique_targets: int,
) -> str:
    """Format a machine-parseable end-of-run kill/shot & aim precision scorecard line."""
    rec_fps = rec_frames / max(duration_s, 1e-3)
    taps_per_target = taps / max(unique_targets, 1) if taps > 0 else 0.0
    taps_per_min = taps * 60.0 / max(duration_s, 1e-3)
    return (
        f"SCORECARD: rec_fps={rec_fps:.2f} avg_det_ms={avg_det_ms:.2f} "
        f"steps={steps} flicks={flicks} taps={taps} blacklists={blacklists} "
        f"avg_err_before_tap_deg={avg_err_before_tap_deg:.3f} "
        f"unique_targets={unique_targets} taps_per_target={taps_per_target:.2f} "
        f"taps_per_min={taps_per_min:.1f}"
    )


def parse_scorecard(log_path: str | Path) -> dict[str, float]:
    """Parse the final SCORECARD line from a demo.log file into a metrics dict."""
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    for line in reversed(text.splitlines()):
        if "SCORECARD:" in line:
            payload = line.split("SCORECARD:", 1)[1].strip()
            metrics: dict[str, float] = {}
            for tok in payload.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        metrics[k] = float(v)
                    except ValueError:
                        pass
            return metrics
    return {}


def main() -> None:
    p = argparse.ArgumentParser(description="True 60 FPS live closed-loop CS2 neural player")
    p.add_argument("--detector", required=True, help="Path to YOLO11s-pose best.pt")
    p.add_argument("--policy", default=None, help="Path to AimFirePolicy best.pt")
    p.add_argument("--sens", type=float, default=2.0)
    p.add_argument("--m-yaw", type=float, default=0.022)
    p.add_argument("--conf", type=float, default=0.32)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--net-w", type=int, default=640, help="Detector input width (e.g. 640 or 800; any positive multiple of 32)")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--record", default=None)
    p.add_argument(
        "--audio-device",
        default="",
        help='Optional Windows dshow audio device name (e.g. "CABLE Output (VB-Audio Virtual Cable)")',
    )
    p.add_argument("--log", default="C:/cs2-gemini/recordings/demo.log")
    p.add_argument("--debug-dir", default="C:/cs2-gemini/recordings")
    p.add_argument("--netcon-port", type=int, default=2121)
    p.add_argument("--sector-deg", type=float, default=42.0, help="Horizontal ping-pong sweep half-angle (0 = 360 sweep)")
    p.add_argument(
        "--clamp-sector",
        action="store_true",
        help="Hard-clamp yaw inside +/-(sector_deg+8) and ignore targets outside +/-(sector_deg+10)",
    )
    p.add_argument("--sweep-360", action="store_true", help="Enable sweeping when no bots are in current FOV")
    p.add_argument("--moving-bots", action="store_true", help="Enable predictive velocity lead & moving-bot tracking mode")
    p.add_argument("--lead-ms", type=float, default=95.0, help="Predictive horizontal velocity lead time in ms (--moving-bots)")
    p.add_argument("--max-taps-per-target", type=int, default=2, help="Blacklist target briefly if still alive after N taps")
    p.add_argument("--head-y-bias", type=float, default=0.0, help="Vertical head offset fraction of bbox height (0.0 = exact raw head keypoint)")
    p.add_argument(
        "--settle-flick-ms",
        type=float,
        default=None,
        help="Post-flick DXGI settle time in ms (default: 125.0 stationary, 95.0 with --moving-bots)",
    )
    p.add_argument("--settle-shot-ms", type=float, default=185.0, help="Post-shot recoil/kill settle time in ms")
    p.add_argument("--warmup", type=float, default=0.6)
    args = p.parse_args()
    if args.settle_flick_ms is None:
        args.settle_flick_ms = 95.0 if args.moving_bots else 125.0

    import dxcam

    log_lines = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        log_lines.append(line)
        print(line, flush=True)

    region = focus_cs2_and_get_region()
    log(f"CS2 capture region: {region}")

    if args.netcon_port > 0:
        send_netcon(
            args.netcon_port,
            [
                f"sensitivity {args.sens}",
                f"m_yaw {args.m_yaw}",
                f"m_pitch {args.m_yaw}",
                "fps_max 100",
                "sv_infinite_ammo 1",
                "give weapon_ak47",
                "slot1",
            ],
            wait_s=0.15,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cam = dxcam.create(output_color="BGR")
    cam.start(target_fps=args.fps, region=region, video_mode=True)

    frame = cam.get_latest_frame()
    while frame is None:
        time.sleep(0.004)
        frame = cam.get_latest_frame()
    img_h, img_w = frame.shape[:2]

    detector = CUDAGraphPoseDetector(args.detector, img_w=img_w, img_h=img_h, net_w=args.net_w)
    log(
        f"Loaded CUDAGraphPoseDetector (FP16 fused, net={detector.net_w}x{detector.net_h}, "
        f"head_y_bias={args.head_y_bias:.3f}, settle={args.settle_flick_ms:.0f}/{args.settle_shot_ms:.0f}ms, "
        f"{args.detector})"
    )

    policy = None
    seq_len = 8
    if args.policy:
        ckpt = torch.load(args.policy, map_location=device, weights_only=True)
        seq_len = int(ckpt.get("seq_len", 8))
        policy = AimFirePolicy(
            in_features=int(ckpt.get("in_features", 10)),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
        ).to(device)
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()
        log(f"Loaded AimFirePolicy ({args.policy}, seq_len={seq_len})")

    for _ in range(3):
        _ = detector.detect(frame, args.conf)
    time.sleep(args.warmup)

    recorder = (
        AsyncVideoRecorder(args.record, img_w, img_h, args.fps, audio_device=args.audio_device)
        if args.record
        else None
    )
    capture = LockedFPSCapture(cam, args.fps, recorder)
    capture.start()
    while capture.latest_frame is None:
        time.sleep(0.002)

    max_yaw_clamp_deg = (args.sector_deg + 8.0) if (args.clamp_sector and args.sector_deg > 0) else None
    max_world_yaw_deg = (args.sector_deg + 10.0) if (args.clamp_sector and args.sector_deg > 0) else None

    log(
        f"Starting live run {img_w}x{img_h} @ locked {args.fps} FPS video + CUDAGraph FP16 "
        f"(Flick->Settle->1Tap, sector=+/-{args.sector_deg:.0f}deg, clamp_sector={args.clamp_sector}, "
        f"moving_bots={args.moving_bots}, lead_ms={args.lead_ms:.0f}, "
        f"audio={args.audio_device or 'off'}) for {args.duration}s"
    )

    history = deque([np.zeros(10, dtype=np.float32) for _ in range(seq_len)], maxlen=seq_len)

    deg_to_counts = 1.0 / (args.m_yaw * args.sens)
    dt_scale = float(args.fps) / 32.0
    prev_dx, prev_dy = 0.0, 0.0
    prev_dyaw, prev_dpitch, prev_fire = 0.0, 0.0, 0.0
    firing = False
    tap_until = 0.0
    settle_until = 0.0
    idle_frames = 0
    det_frames = 0
    fire_taps = 0
    flick_count = 0
    debug_saved = 0

    blacklist: list[tuple[float, float, float]] = []
    blacklist_count = 0
    tap_err_deg_sum = 0.0
    unique_targets_engaged = 0
    streak_taps = 0
    last_tap_world = (0.0, 0.0)
    last_tap_t = -10.0
    vel_tracker = TargetVelocityTracker(
        alpha=0.5,
        max_vel_deg_s=45.0,
        match_yaw_deg=6.0,
        match_pitch_deg=4.0,
        min_dt=0.015,
        max_dt=0.35,
    )

    # Track camera offset from initial aim_botz center direction (exact to 6 decimals!)
    yaw_offset_deg = 0.0
    pitch_offset_deg = 0.0
    sweep_dir = 1.0  # +1 = pan right, -1 = pan left

    def apply_move_deg(dyaw_deg: float, dpitch_deg: float) -> tuple[float, float]:
        nonlocal yaw_offset_deg, pitch_offset_deg
        # Hard corridor yaw clamp when --clamp-sector is active
        dyaw_clamped = clamp_yaw_delta(yaw_offset_deg, dyaw_deg, max_yaw_clamp_deg)
        # Safety pitch clamp: never look up at wall weapon signs (-5.5 deg) or down at floor (+7.0 deg)
        target_pitch = float(np.clip(pitch_offset_deg + dpitch_deg, -5.5, 7.0))
        dpitch_clamped = target_pitch - pitch_offset_deg
        mx = int(round(-dyaw_clamped * deg_to_counts))
        my = int(round(dpitch_clamped * deg_to_counts))
        if mx != 0 or my != 0:
            move_relative(mx, my)
            actual_dyaw = -mx / deg_to_counts
            actual_dpitch = my / deg_to_counts
            yaw_offset_deg += actual_dyaw
            pitch_offset_deg += actual_dpitch
            return actual_dyaw, actual_dpitch
        return 0.0, 0.0

    t0 = time.perf_counter()
    last_log = t0
    last_seq = -1
    n_infer = 0
    det_ms_acc = 0.0

    try:
        while True:
            now = time.perf_counter()
            elapsed = now - t0
            if args.duration > 0 and elapsed >= args.duration:
                break

            # Always release left-click promptly after 1-tap pulse
            should_fire = now < tap_until
            if should_fire != firing:
                set_left_button(should_fire)
                firing = should_fire

            seq = capture.frame_seq
            if seq == last_seq or capture.latest_frame is None:
                time.sleep(0.001)
                continue
            last_seq = seq
            frame = capture.latest_frame
            frame_ts = capture.latest_ts

            # Wait for DXGI pipeline / AK recoil to settle before acting on a new frame
            if now < settle_until:
                continue

            td0 = time.perf_counter()
            dets = detector.detect(frame, args.conf)
            det_ms_acc += (time.perf_counter() - td0) * 1000.0
            now = time.perf_counter()

            if blacklist:
                blacklist = [b for b in blacklist if b[2] > now]
            tgt = pick_best_pose_target(
                dets,
                img_w,
                img_h,
                blacklist,
                now,
                yaw_offset_deg=yaw_offset_deg,
                pitch_offset_deg=pitch_offset_deg,
                head_y_bias=args.head_y_bias,
                max_world_yaw_deg=max_world_yaw_deg,
            )

            if tgt is not None:
                hx, hy, bw, bh, raw_box, conf_s = tgt
                dx, dy = hx - 0.5, hy - 0.5
                vx, vy = (dx - prev_dx) * dt_scale, (dy - prev_dy) * dt_scale
                has_t = 1.0
                prev_dx, prev_dy = dx, dy
                idle_frames = 0
                det_frames += 1

                if debug_saved < 6 and (det_frames % 25 == 1):
                    vis = frame.copy()
                    x1, y1, x2, y2 = [int(v) for v in raw_box]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(vis, (int(hx * img_w), int(hy * img_h)), 4, (0, 0, 255), -1)
                    cv2.putText(vis, f"{conf_s:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imwrite(str(Path(args.debug_dir) / f"debug_det_{debug_saved}.jpg"), vis)
                    debug_saved += 1
            else:
                dx = dy = bw = bh = vx = vy = has_t = 0.0
                prev_dx = prev_dy = 0.0
                vel_tracker.expire_if_stale(frame_ts)
                idle_frames += 1

            feat = np.array([dx, dy, bw * 0.55, bh * 0.22, vx, vy, has_t, prev_dyaw, prev_dpitch, prev_fire], dtype=np.float32)
            history.append(feat)

            if has_t > 0.5:
                # Exact 16:9 pinhole angles from screen center to predicted head keypoint
                err_yaw = -math.degrees(math.atan(2.0 * dx * TAN_HFOV_HALF))
                err_pitch = math.degrees(math.atan(2.0 * dy * TAN_VFOV_HALF))
                target_world_yaw = yaw_offset_deg + err_yaw
                target_world_pitch = pitch_offset_deg + err_pitch
                vel_yaw_deg_s, _vel_pitch_deg_s = vel_tracker.update(target_world_yaw, target_world_pitch, frame_ts)

                if policy is not None:
                    x = torch.from_numpy(np.stack(history, axis=0)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred_delta, _ = policy(x)
                    nn_dyaw = float(pred_delta[0, 0].item()) / dt_scale
                    nn_dpitch = float(pred_delta[0, 1].item()) / dt_scale
                else:
                    nn_dyaw = nn_dpitch = 0.0

                is_phase2, cmd_yaw, cmd_pitch, _lead_yaw = compute_aim_step(
                    err_yaw=err_yaw,
                    err_pitch=err_pitch,
                    nn_dyaw=nn_dyaw,
                    nn_dpitch=nn_dpitch,
                    vel_yaw_deg_s=vel_yaw_deg_s,
                    moving_bots=args.moving_bots,
                    lead_ms=args.lead_ms,
                )

                # PHASE 2: Target is within snap-and-fire window -> exact micro-lock (+ lead if moving) + 1-frame settle + instant AK-47 1-tap!
                if is_phase2:
                    tap_err_deg_sum += math.hypot(err_yaw, err_pitch)

                    dyaw, dpitch = apply_move_deg(cmd_yaw, cmd_pitch)
                    if abs(dyaw) > 0.15 or abs(dpitch) > 0.15:
                        time.sleep(0.016)  # 1 full CS2 frame so camera lands dead-center on head before firing!
                    set_left_button(True)
                    firing = True
                    tap_until = time.perf_counter() + 0.024
                    # Wait settle_shot_ms: bot dies & vanishes from DXGI + AK-47 viewpunch recoil fully resets to 0
                    settle_until = time.perf_counter() + (args.settle_shot_ms / 1000.0)
                    fire_taps += 1

                    if (
                        (now - last_tap_t) < 1.5
                        and abs(target_world_yaw - last_tap_world[0]) < 3.5
                        and abs(target_world_pitch - last_tap_world[1]) < 3.0
                    ):
                        streak_taps += 1
                    else:
                        streak_taps = 1
                        unique_targets_engaged += 1
                    last_tap_world = (target_world_yaw, target_world_pitch)
                    last_tap_t = now
                    if streak_taps >= args.max_taps_per_target:
                        blacklist.append((target_world_yaw, target_world_pitch, now + 2.5))
                        blacklist_count += 1
                        streak_taps = 0
                else:
                    # PHASE 1: Smooth 3-step pro flick (~32ms across 2 video frames) onto head, then settle
                    dyaw = dpitch = 0.0
                    for w_frac in (0.38, 0.40, 0.22):
                        sy, sp = apply_move_deg(cmd_yaw * w_frac, cmd_pitch * w_frac)
                        dyaw += sy
                        dpitch += sp
                        time.sleep(0.011)
                    flick_count += 1
                    # Wait settle_flick_ms (>DXGI pipeline lag) so next frame is 100% fresh (zero double-flick!)
                    settle_until = time.perf_counter() + (args.settle_flick_ms / 1000.0)
            else:
                dyaw = dpitch = 0.0
                if args.sweep_360 and idle_frames >= 8:
                    # Smoothly re-level pitch to 0 and pan crisply across the open bot sector
                    level_dp = float(np.clip(-pitch_offset_deg * 0.30, -2.0, 2.0))
                    if args.sector_deg > 0:
                        if yaw_offset_deg <= -args.sector_deg:
                            sweep_dir = -1.0  # pan left (+yaw)
                        elif yaw_offset_deg >= args.sector_deg:
                            sweep_dir = 1.0   # pan right (-yaw)
                        pan_dyaw = -sweep_dir * 14.0
                    else:
                        pan_dyaw = -14.0
                    for w_frac in (0.5, 0.5):
                        sy, sp = apply_move_deg(pan_dyaw * w_frac, level_dp * w_frac)
                        dyaw += sy
                        dpitch += sp
                        time.sleep(0.012)
                    settle_until = time.perf_counter() + 0.110

            prev_dyaw = dyaw * dt_scale
            prev_dpitch = dpitch * dt_scale
            prev_fire = 1.0 if firing else 0.0
            n_infer += 1

            if now - last_log >= 5.0:
                avg_det = det_ms_acc / max(n_infer, 1)
                vel_str = f" vyaw={vel_tracker.vel_yaw_deg_s:+.1f}d/s" if args.moving_bots else ""
                log(
                    f"t={elapsed:.1f}s rec_fps={capture.captured/max(elapsed,1e-3):.1f} "
                    f"det_ms={avg_det:.1f} flicks={flick_count} taps={fire_taps} "
                    f"bl={blacklist_count} yaw={yaw_offset_deg:+.1f} pitch={pitch_offset_deg:+.1f}{vel_str}"
                )
                last_log = now
    except KeyboardInterrupt:
        pass
    finally:
        if firing:
            set_left_button(False)
        capture.stop()
        cam.stop()
        if recorder is not None:
            recorder.close()
        dt = max(1e-3, time.perf_counter() - t0)
        rec_fps = capture.captured / dt
        avg_det_ms = det_ms_acc / max(n_infer, 1)
        avg_err_before_tap_deg = tap_err_deg_sum / fire_taps if fire_taps > 0 else 0.0
        log(
            f"DONE: rec={capture.captured} (rec_fps={rec_fps:.1f}), "
            f"steps={n_infer}, avg_det_ms={avg_det_ms:.1f}, "
            f"flicks={flick_count}, taps={fire_taps}, blacklists={blacklist_count}, "
            f"avg_err_before_tap_deg={avg_err_before_tap_deg:.2f}, debug_saved={debug_saved}"
        )
        log(
            format_run_scorecard(
                duration_s=dt,
                rec_frames=capture.captured,
                steps=n_infer,
                avg_det_ms=avg_det_ms,
                flicks=flick_count,
                taps=fire_taps,
                blacklists=blacklist_count,
                avg_err_before_tap_deg=avg_err_before_tap_deg,
                unique_targets=unique_targets_engaged,
            )
        )
        if recorder is not None:
            log(
                f"Recorder written={recorder.written}, dropped={recorder.dropped}, "
                f"rc={recorder.returncode}, audio={recorder.audio_device or 'off'} -> {args.record}"
            )
            if recorder.returncode not in (0, None) or recorder.pipe_error:
                log(
                    f"WARNING: ffmpeg recorder error (rc={recorder.returncode}, pipe_error={recorder.pipe_error!r}); "
                    f"see {recorder.err_log_path}"
                )
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
