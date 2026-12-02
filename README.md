# cs2-gemini

Closed-loop neural network Counter-Strike 2 player trained on [`ArnieRamesh/CounterStrike-Dataset`](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) (`CounterStrike-1K`) that runs live in CS2 (`-insecure` offline mode on `aim_botz`) at **60 FPS** on a **GCP Windows GPU VM (NVIDIA L4)** and records synced 720p60 video + in-game audio.

## Architecture (Two-Stage Neural Pipeline)
1. **Stage 1 — Head-Keypoint Pose Detector (`data/build_pose_dataset.py`, `models/train_pose_detector.py`)**:
   - `YOLO11s-pose` (1 class: `player`, 1 keypoint: true CS2 skull/eyes center) trained for **30 epochs** (`pose=24.0`) on **14,000 images** (10,000 real pro frames from 12 masked shards across all 7 maps + 4,000 multi-scale `34–245 px` copy-paste `aim_botz` frames with simulated waist-ledge occlusion).
   - **Offline validation (`1,271` bots):** **98.01%** skull-hitbox hit rate (**97.03%** on far bots `<60 px`, **1.08 px** median head error), `Box mAP50-95 = 0.930`, `Pose mAP50-95 = 0.995`.
2. **Stage 2 — Temporal Aim & Fire Policy (`data/build_aim_v2.py`, `models/aim_policy.py`, `models/train_aim_policy.py`)**:
   - Lightweight 2-layer GRU (`hidden_dim=256`) trained on **60,000 pro combat sequences** (51,724 engaged: 28k snap, 30k moving-target tracking, 26.6k firing + 8.3k negatives across 21 pro matches / 4,394 clips via zero-tar parquet streaming).
   - **Validation (leak-free clip split):** `yaw_MAE = 0.542°` (`moving_target = 0.799°`), `pitch_MAE = 0.189°`, **`91.04%` directional accuracy**, **`0.897` fire F1**.
3. **Live Closed-Loop 60 FPS Runner (`live/play_cs2.py`)**:
   - Fused FP16 PyTorch **CUDA Graph** detector (`~10–12 ms` live on L4), locked 60.0 Hz `dxcam` capture + background `ffmpeg` H.264/AAC recorder with VB-Cable DirectShow in-game audio, exact 16:9 pinhole projection, world-angle blacklist, corridor clamping (`--clamp-sector`), and EMA velocity lead (`--moving-bots`).

## Results Summary (see [`autoresearch/RESULTS.md`](autoresearch/RESULTS.md))
| Run (30s, 1280×720 @ 60 FPS, AK-47 only) | Kills (30s) | Kills/Min | Audio |
|---|---:|---:|---|
| v1 Baseline (`5ep` detector, screen blacklist) | 4 | 8.0 | Silent |
| v2 (`30ep` skull-center detector, world blacklist) | 10 | 20.0 | Silent |
| **v3 Stationary + Audio** (`v2` pose + 60k Stage 2 v2 + `--clamp-sector`) | **12** | **24.0** | **48 kHz AAC (`-20.2 dB`)** |
| **v3 Moving Bots + Audio** (`bot_stop 0` + `--moving-bots --lead-ms 95`) | **10** (18 taps) | **20.0** | **48 kHz AAC (`-23.3 dB`)** |

## Quickstart

### 1. GCP Windows GPU VM (`cloud/vm.py`)
Copy `.env.example` to `.env` and set `GCP_PROJECT`, `GCP_ZONE`, and `GCP_INSTANCE`.
```bash
python3 cloud/vm.py status
python3 cloud/vm.py start
python3 cloud/vm.py stop            # halts 100% of GPU/compute billing
python3 cloud/vm.py sync            # uploads code to C:\cs2-gemini
python3 cloud/vm.py exec "nvidia-smi"
```

### 2. Build Datasets & Train
```bash
# Stage 1: 14k multi-scale skull-center YOLO11s-pose dataset & training
python data/build_pose_dataset.py --out datasets/cs2_pose_v2 --max-shards 12 --max-real-frames 10000 --num-synth-aimbotz 4000
python models/train_pose_detector.py --data datasets/cs2_pose_v2/data.yaml --epochs 30 --pose-gain 24.0 --name pose_detector_v2

# Stage 2: 60k zero-tar parquet pro combat sequences & GRU training
python data/build_aim_v2.py --out datasets/cs2_combat/aim_sequences_v2.npz --max-matches 25 --max-sequences 60000
python models/train_aim_policy.py --data datasets/cs2_combat/aim_sequences_v2.npz --out runs/aim_policy_v2 --hidden-dim 256 --epochs 80
```

### 3. Evaluate & Run Live (60 FPS + Audio)
```bash
# Offline stratified Far/Mid/Close skull-hit evaluation
python autoresearch/eval_pose.py --weights runs/pose_detector_v2/weights/best.pt --data datasets/cs2_pose_v2/data.yaml --imgsz 640

# Live closed-loop aim_botz (stationary or --moving-bots) with synced VB-Cable game audio
python live/play_cs2.py \
  --detector runs/pose_detector_v2/weights/best.pt \
  --policy runs/aim_policy_v2/best.pt \
  --duration 30 --fps 60 --conf 0.24 --head-y-bias 0.055 \
  --sector-deg 105 --clamp-sector --sweep-360 \
  --audio-device "CABLE Output (VB-Audio Virtual Cable)" \
  --record recordings/aimbotz_v3_audio.mp4

# Auto-score kills & cut highlight reel
python autoresearch/score_video.py recordings/aimbotz_v3_audio.mp4 --cut-highlights recordings/highlights.mp4
```
