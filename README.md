# cs2-gemini

Neural network CS2 player trained on [`ArnieRamesh/CounterStrike-Dataset`](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) (`CounterStrike-1K`) that runs live in CS2 (`-insecure` offline mode) on a **GCP Windows GPU VM (NVIDIA L4)** and records gameplay.

## Architecture (Two-Stage Neural Pipeline)
1. **Stage 1 — Vision Detector (`models/train_detector.py`)**: YOLO11s trained on CS2 enemy bodies & heads extracted from `CounterStrike-1K`.
2. **Stage 2 — Aim & Fire Policy (`models/aim_policy.py`, `models/train_aim_policy.py`)**: Lightweight GRU neural network trained on pro combat sequences `(target_dx, target_dy, box_w, box_h, vel_x, vel_y, recent_actions) -> (delta_yaw, delta_pitch, shoot_prob)`.
3. **Live Closed-Loop Runner (`live/play_cs2.py`)**: Captures CS2 at 60 FPS on the Windows GPU VM (`dxcam`), runs Stage 1 + Stage 2 on GPU, injects raw mouse deltas & clicks via Win32 `SendInput`, and records `.mp4` via `ffmpeg`.

## Quickstart

### 1. Install `gcloud` CLI & Authenticate (on your Mac)
```bash
brew install --cask gcloud-cli
gcloud auth login
```
Copy `.env.example` to `.env` and set `GCP_PROJECT=<your-gcp-project-id>`.

### 2. Create & Control the GCP Windows GPU VM (NVIDIA L4)
```bash
python3 cloud/vm.py create          # creates g2-standard-4 (1x NVIDIA L4 24GB, Windows Server 2022, 120GB SSD)
python3 cloud/vm.py status
python3 cloud/vm.py start
python3 cloud/vm.py stop            # halts 100% of GPU/compute billing
python3 cloud/vm.py sync            # uploads code to C:\cs2-gemini
python3 cloud/vm.py exec "nvidia-smi"
python3 cloud/vm.py pull C:/cs2-gemini/recordings/demo.mp4 ./demo.mp4
```

### 3. One-Time Windows VM Bootstrap (via RDP)
1. Reset your Windows RDP password:
   ```bash
   gcloud compute reset-windows-password cs2-gemini-win --zone us-central1-a --user cs2user
   ```
2. RDP into the VM (Microsoft Windows App on macOS), install:
   - NVIDIA L4 Windows Gaming/vWS driver (from GCP's NVIDIA driver bucket or NVIDIA website)
   - Steam + CS2 (free), launch options: `-insecure -windowed -noborder -w 1280 -h 720`
3. Run `cloud/setup_windows.ps1` in an Administrator PowerShell and add your Mac's `~/.ssh/id_ed25519.pub` to `C:\ProgramData\ssh\administrators_authorized_keys`.

### 4. Inspect, Export, Train & Record
```bash
python data/inspect_dataset.py
python data/build_dataset.py --max-frames 20000 --out datasets/cs2_combat
python models/train_detector.py --data datasets/cs2_combat/yolo/data.yaml --epochs 40
python models/train_aim_policy.py --data datasets/cs2_combat/aim_sequences.npz --epochs 40
python live/calibrate_sens.py --sens 2.0
python live/play_cs2.py --detector runs/detector/weights/best.pt --policy runs/aim_policy/best.pt --record recordings/demo.mp4
```
