#!/usr/bin/env python3
"""
High-FPS (60 Hz) closed-loop CS2 neural agent + async MP4 recorder (Windows GPU VM).
Uses:
  - Stage 1: YOLO11s fine-tuned on ArnieRamesh/CounterStrike-Dataset
  - Stage 2: AimFirePolicy GRU trained on ArnieRamesh/CounterStrike-Dataset
  - Async background ffmpeg thread so video encoding never adds aiming latency
  - Critically damped 16:9 FOV aim scaling + crisp AK-47 headshot tap cadence
"""

import argparse
import ctypes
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
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from aim_policy import AimFirePolicy
from win_input import move_relative, set_left_button

# True CS2 16:9 horizontal and vertical FOV (at default 4:3 fov 90 -> 16:9 hfov 106.26, vfov 73.74)
CS2_HFOV_16_9 = 106.26
CS2_VFOV_16_9 = 73.74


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
            if "Steam" in t:
                win32gui.ShowWindow(h, win32con.SW_MINIMIZE)
            elif "Counter-Strike" in t:
                cs2_hwnd = h

    win32gui.EnumWindows(cb, None)
    if not cs2_hwnd:
        return (0, 1, 1280, 721)

    win32gui.ShowWindow(cs2_hwnd, win32con.SW_RESTORE)
    ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)
    try:
        win32gui.SetForegroundWindow(cs2_hwnd)
    except Exception:
        pass
    ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
    time.sleep(0.3)

    l, t, r, b = win32gui.GetClientRect(cs2_hwnd)
    sx, sy = win32gui.ClientToScreen(cs2_hwnd, (l, t))
    ex, ey = win32gui.ClientToScreen(cs2_hwnd, (r, b))
    sx, sy = max(0, sx), max(0, sy)
    ex, ey = min(1280, ex), min(800, ey)
    ctypes.windll.user32.SetCursorPos((sx + ex) // 2, (sy + ey) // 2)
    ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
    ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
    return (sx, sy, ex, ey)


class AsyncVideoRecorder:
    """Writes frames to ffmpeg on a background thread so inference/aiming has zero I/O stall."""

    def __init__(self, out_path: str, width: int, height: int, fps: int):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.out_path = out_path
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
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.q: queue.Queue = queue.Queue(maxsize=180)
        self.written = 0
        self.dropped = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write(item)
                    self.written += 1
            except Exception:
                break

    def push(self, frame: np.ndarray):
        try:
            self.q.put_nowait(frame.tobytes())
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=15)
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        self.proc.wait(timeout=15)


def pick_best_target(results, img_w: int, img_h: int, conf_thresh: float):
    """
    Pick enemy closest to crosshair (0.5, 0.5) and target exact head height (ny1 + 0.14 * bh).
    Returns (cx, head_y, bw, bh, raw_xyxy, conf) or None.
    """
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None

    candidates = []
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()

    for box, c, s in zip(xyxy, cls, conf):
        if s < conf_thresh:
            continue
        x1, y1, x2, y2 = box
        nx1, ny1, nx2, ny2 = x1 / img_w, y1 / img_h, x2 / img_w, y2 / img_h
        bw, bh = nx2 - nx1, ny2 - ny1
        if ny1 < 0.07 or ny2 > 0.96 or bw > 0.70 or bh < 0.045:
            continue
        aspect = bw / max(bh, 1e-4)
        if aspect < 0.15 or aspect > 1.35:
            continue
        cx = (nx1 + nx2) * 0.5
        # Top 14% of standing/crouching CS2 player bounding box is exact head center
        head_y = ny1 + bh * 0.14
        candidates.append((cx, head_y, bw, bh, box, float(s)))

    if not candidates:
        return None
    return min(candidates, key=lambda b: (b[0] - 0.5) ** 2 + (b[1] - 0.5) ** 2)


def main() -> None:
    p = argparse.ArgumentParser(description="High-FPS live closed-loop CS2 neural player")
    p.add_argument("--detector", required=True)
    p.add_argument("--policy", default=None)
    p.add_argument("--sens", type=float, default=2.0)
    p.add_argument("--m-yaw", type=float, default=0.022)
    p.add_argument("--conf", type=float, default=0.22)
    p.add_argument("--fire-thresh", type=float, default=0.06)
    p.add_argument("--fps", type=int, default=60, help="Target control & recording FPS")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--record", default=None)
    p.add_argument("--log", default="C:/cs2-gemini/recordings/demo.log")
    p.add_argument("--debug-dir", default="C:/cs2-gemini/recordings")
    p.add_argument("--netcon-port", type=int, default=2121)
    p.add_argument("--setpos", default="-220 2160 -120")
    p.add_argument("--setang", default="0 18 0")
    p.add_argument("--stationary-waves", action="store_true", help="Freeze bots cleanly in waves (zero red X's)")
    p.add_argument("--warmup", type=float, default=1.0)
    args = p.parse_args()

    import dxcam

    log_lines = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        log_lines.append(line)
        print(line, flush=True)

    region = focus_cs2_and_get_region()
    log(f"CS2 capture region: {region}")

    if args.netcon_port > 0:
        cmds = [
            "sv_cheats 1",
            "mp_ignore_round_win_conditions 1",
            "buddha 0",
            "bot_dont_shoot 1",
            "bot_all_weapons",
            "bot_stop 0",
            "mp_respawn_on_death_ct 1",
            "mp_respawn_on_death_t 1",
            "mp_respawn_immunitytime 0",
            "sv_infinite_ammo 2",
            f"sensitivity {args.sens}",
            f"m_yaw {args.m_yaw}",
            f"m_pitch {args.m_yaw}",
            "give weapon_ak47",
            "slot1",
        ]
        if args.setpos and args.setang:
            cmds.append(f"setpos {args.setpos}; setang {args.setang}")
        send_netcon(args.netcon_port, cmds, wait_s=0.3)
        if args.stationary_waves:
            # Let freshly spawned bots spread out cleanly for 2.2s, then freeze them (no bot_place red X's!)
            time.sleep(2.2)
            send_netcon(args.netcon_port, ["bot_stop 1"], wait_s=0.1)
            log("Stationary wave 1 frozen (bot_stop 1)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(args.detector)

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

    cam = dxcam.create(output_color="BGR")
    cam.start(target_fps=args.fps, region=region, video_mode=True)

    frame = cam.get_latest_frame()
    while frame is None:
        time.sleep(0.005)
        frame = cam.get_latest_frame()
    img_h, img_w = frame.shape[:2]
    _ = detector.predict(frame, imgsz=640, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
    time.sleep(args.warmup)
    log(f"Starting high-FPS live run {img_w}x{img_h} @ {args.fps} FPS for {args.duration}s")

    recorder = AsyncVideoRecorder(args.record, img_w, img_h, args.fps) if args.record else None
    history = deque([np.zeros(10, dtype=np.float32) for _ in range(seq_len)], maxlen=seq_len)

    deg_to_counts = 1.0 / (args.m_yaw * args.sens)
    prev_dx, prev_dy = 0.0, 0.0
    prev_dyaw, prev_dpitch, prev_fire = 0.0, 0.0, 0.0
    firing = False
    tap_until = 0.0
    cooldown_until = 0.0
    idle_frames = 0
    det_frames = 0
    fire_taps = 0
    debug_saved = 0
    cum_mx, cum_my = 0.0, 0.0
    last_wave_t = time.time()
    wave_unfreezing_until = 0.0

    t0 = time.time()
    last_log = t0
    n_frames = 0
    frame_period = 1.0 / float(args.fps)

    try:
        while True:
            loop_t = time.time()
            elapsed = loop_t - t0
            if args.duration > 0 and elapsed >= args.duration:
                break

            frame = cam.get_latest_frame()
            if frame is None:
                continue

            if recorder is not None:
                recorder.push(frame)

            res = detector.predict(frame, imgsz=640, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
            tgt = pick_best_target(res, img_w, img_h, args.conf)

            if tgt is not None:
                cx, cy, bw, bh, raw_box, conf_s = tgt
                dx, dy = cx - 0.5, cy - 0.5
                vx, vy = dx - prev_dx, dy - prev_dy
                has_t = 1.0
                prev_dx, prev_dy = dx, dy
                idle_frames = 0
                det_frames += 1

                if debug_saved < 6 and (det_frames % 25 == 1):
                    vis = frame.copy()
                    x1, y1, x2, y2 = [int(v) for v in raw_box]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(vis, (int(cx * img_w), int(cy * img_h)), 5, (0, 0, 255), -1)
                    cv2.putText(vis, f"{conf_s:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.imwrite(str(Path(args.debug_dir) / f"debug_det_{debug_saved}.jpg"), vis)
                    debug_saved += 1
            else:
                dx = dy = bw = bh = vx = vy = has_t = 0.0
                prev_dx = prev_dy = 0.0
                idle_frames += 1

            # Feed normalized features (bw*0.55, bh*0.22 matches head-box scale used in AimFirePolicy training)
            feat = np.array([dx, dy, bw * 0.55, bh * 0.22, vx, vy, has_t, prev_dyaw, prev_dpitch, prev_fire], dtype=np.float32)
            history.append(feat)

            if has_t > 0.5:
                # Exact 16:9 angular error to target head
                err_yaw = -dx * CS2_HFOV_16_9   # negative = target is right -> turn right
                err_pitch = dy * CS2_VFOV_16_9  # positive = target is below -> look down

                if policy is not None:
                    x = torch.from_numpy(np.stack(history, axis=0)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred_delta, pred_fire_logit = policy(x)
                    nn_dyaw = float(pred_delta[0, 0].item())
                    nn_dpitch = float(pred_delta[0, 1].item())
                    fire_p = float(torch.sigmoid(pred_fire_logit[0]).item())
                else:
                    nn_dyaw = nn_dpitch = 0.0
                    fire_p = 1.0

                # Critically damped snap: 42% of exact angular error + neural policy velocity shaping
                dyaw = 0.0 if abs(err_yaw) < 0.35 else float(np.clip(0.42 * err_yaw + 0.35 * nn_dyaw, -12.0, 12.0))
                dpitch = 0.0 if abs(err_pitch) < 0.35 else float(np.clip(0.42 * err_pitch + 0.25 * nn_dpitch, -8.0, 8.0))

                mx = int(round(-dyaw * deg_to_counts))
                my = int(round(dpitch * deg_to_counts))
                if mx != 0 or my != 0:
                    move_relative(mx, my)
                    cum_mx += mx
                    cum_my += my

                # Laser-accurate AK-47 2-tap headshot firing once crosshair is dead on the head
                head_locked = (abs(dx) < max(0.015, bw * 0.40)) and (abs(dy) < max(0.025, bh * 0.28))
                if head_locked and loop_t >= cooldown_until and (fire_p >= args.fire_thresh or abs(err_yaw) < 1.2):
                    tap_until = loop_t + 0.055       # crisp 1-2 bullet tap
                    cooldown_until = loop_t + 0.210  # full AK-47 recoil reset between taps
                    fire_taps += 1
            else:
                dyaw = dpitch = 0.0
                # Smoothly recenter view toward CT Spawn if idle
                if idle_frames > int(args.fps * 0.4):
                    rx = int(round(-cum_mx * 0.14))
                    ry = int(round(-cum_my * 0.18))
                    if rx != 0 or ry != 0:
                        move_relative(rx, ry)
                        cum_mx += rx
                        cum_my += ry
                # If stationary waves enabled and all visible bots cleared for >1.8s, let next respawned wave step out
                if args.stationary_waves and args.netcon_port > 0:
                    if wave_unfreezing_until == 0.0 and idle_frames > int(args.fps * 1.8) and (loop_t - last_wave_t) > 5.0:
                        send_netcon(args.netcon_port, ["bot_stop 0"], wait_s=0.0)
                        wave_unfreezing_until = loop_t + 1.8
                        last_wave_t = loop_t
                        log("Wave cleared -> unfreezing bots 1.8s for next wave")

            if wave_unfreezing_until > 0.0 and loop_t >= wave_unfreezing_until:
                send_netcon(args.netcon_port, ["bot_stop 1"], wait_s=0.0)
                wave_unfreezing_until = 0.0
                log("Next stationary wave frozen (bot_stop 1)")

            should_fire = loop_t < tap_until
            if should_fire != firing:
                set_left_button(should_fire)
                firing = should_fire

            prev_dyaw, prev_dpitch, prev_fire = dyaw, dpitch, 1.0 if should_fire else 0.0
            n_frames += 1

            if loop_t - last_log >= 5.0:
                log(f"t={elapsed:.1f}s frames={n_frames} fps={n_frames/max(elapsed,1e-3):.1f} det_frames={det_frames} taps={fire_taps}")
                last_log = loop_t

            spent = time.time() - loop_t
            if spent < frame_period:
                time.sleep(frame_period - spent)
    except KeyboardInterrupt:
        pass
    finally:
        if firing:
            set_left_button(False)
        cam.stop()
        if recorder is not None:
            recorder.close()
        dt = max(1e-3, time.time() - t0)
        actual_fps = n_frames / dt
        log(f"DONE: {n_frames} frames ({actual_fps:.1f} FPS), det_frames={det_frames}, taps={fire_taps}, debug_saved={debug_saved}")
        if recorder is not None:
            log(f"Recorder written={recorder.written}, dropped={recorder.dropped} -> {args.record}")
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
