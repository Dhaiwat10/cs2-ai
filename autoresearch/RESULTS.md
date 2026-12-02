# CS2 Neural Agent — Autoresearch Results

## Summary
Upgraded our closed-loop Counter-Strike 2 neural player (`yolo11s-pose` head-keypoint detector + `AimFirePolicy` GRU + locked-60 FPS CUDA Graph controller) from **v1 (4 kills / 30s, 57% far skull-hit rate)** to **v2 (10 pure AK-47 1-tap headshots / 30s, 97% far skull-hit rate, 59% 1-tap kill efficiency)**.

---

## Offline Benchmark (`cs2_pose_v2` val set — 464 images, 1,271 bots)
Evaluated with `autoresearch/eval_pose.py` (exact live FP16 letterbox preprocessing, `conf=0.32`, `IoU=0.50`, CS2 skull radius = `0.065 * gt_box_height`).

| Run | Data / Config | Overall Recall | Overall MAE / Med (px) | Overall Skull Hit % | **Far (`<60px`) Skull Hit %** | **Far EffHS %** | Mid (`60-110px`) Skull % | Close (`>=110px`) Skull % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **v1 Baseline** (`640px`) | 4 shards, 5 epochs, crown keypoint `0.10*h`, synth `>=60px` | 98.58% | 4.55 / 3.76 | 75.02% | 57.14% | 55.21% | 75.63% | 90.13% |
| **v2** (`640px`, **winner**) | **12 shards (all 7 maps), 14k imgs (`34-245px` synth + ledge aug), 30 epochs, `pose=24.0`, skull-center `0.135*h`** | **98.90%** | **2.21 / 1.56** | **98.01%** | **97.03%** | **94.92%** | **97.74%** | **99.12%** |
| **v2** (`800px`) | Same v2 weights @ `800x480` | 98.90% | 2.30 / 1.58 | 97.61% | 97.28% | 95.16% | 97.48% | 98.02% |

**Key takeaway:** Fixing the dataset keypoint target (`0.10*h` helmet crown → `0.135*h` skull/eyes center), adding multi-scale `34–95px` mid/far copy-paste cutouts with waist-ledge occlusion, scaling to 12 shards across all 7 maps, and training 30 full epochs with `2×` pose loss weight (`pose=24.0`) cut far-bot head error by **2.4× (`2.94 px → 1.22 px`, median `1.08 px`)** and lifted overall skull-hitbox hit rate by **+23.0 percentage points (`75.0% → 98.0%`)** at zero extra inference latency.

---

## Live Closed-Loop `aim_botz` Benchmark (60 FPS, AK-47 only)
Scored objectively using `autoresearch/score_video.py` (kill-card flash detector) + `live/play_cs2.py` `SCORECARD` telemetry.

| Run | Model & Controller | Rec FPS | Det Latency | Taps (30s) | **Kills (30s)** | **Kills/Min** | **1-Tap Efficiency** | Avg Pre-Tap Err | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **v1 (`cs2-gemini-aimbotz.mp4`)** | v1 5ep + screen-space blacklist | 59.7 | 25.4 ms | 21 | 4 | 8.02 | 19.0% | — | Screen-center blacklist blocked newly acquired bots; far-bot keypoint jitter |
| **v2 Live #1** (`aimbotz_v2_live.mp4`) | v2 30ep (`bias=0.0`) + world-angle blacklist + `4.5°` snap | 59.8 | 14.9 ms | 13 | 4 | 7.99 | 30.8% | 0.70° | Went **4/4 headshots in first 4.8s**, then ping-ponged on `idle_frames>=2` |
| **v2 Live #2** (`aimbotz_v2_hs.mp4`, **winner**) | **v2 30ep (`bias=0.055`, `conf=0.24`, `idle_frames>=8`)** | **59.9** | **10.8 ms** | **17** | **10** | **19.99** | **58.8%** | **0.57°** | **2.5× kills, 3.1× tap efficiency**; includes 5 kills in 5.0s & 4 kills in 2.95s streaks |
| **v2 Live #3** (`aimbotz_v2_360.mp4`) | v2 30ep center `(0,0,64)` 360° sweep | 59.9 | 17.6 ms | 23 | 7 | 13.98 | 30.4% | 0.58° | Zero blacklists, steady 360° clearing |
| **v3 Stationary + Audio** (`aimbotz_v3_stationary_audio.mp4`, **new record**) | **v2 pose + 60k Stage 2 v2 (`h=256`) + `--clamp-sector 105°` + VB-Cable audio** | **60.0** | **12.8 ms** | **47** | **12** | **23.99** | **25.5%** | **0.91°** | **3.0× v1 kills**, 4 headshots in 2.15s + 3 in 1.65s, synced CS2 audio (`-20.2 dB / -0.2 dB`) |
| **v3 Moving Bots + Audio** (`aimbotz_v3_moving_audio.mp4`) | **v2 pose + 60k Stage 2 v2 + `--moving-bots --lead-ms 95` + VB-Cable audio (`bot_stop 0`)** | **60.0** | **11.8 ms** | **18** | **10** | **19.98** | **55.6%** | **1.95°** | **10 kills / 18 taps on actively strafing bots**, synced CS2 audio (`-23.3 dB / -0.1 dB`) |

---

## Stage 2 `AimFirePolicy` v2 Scaling (`data/build_aim_v2.py`)
- Scaled from **2,105** engaged frames (v1) to **60,000 sequences** (**51,724** engaged: `28,029` snap, `30,312` moving-target tracking, `26,654` fire + `8,276` clean negatives) across **21 matches / 4,394 clips** spanning all 7 CS2 maps via zero-tar parquet extraction (~11 MB/match).
- Validation metrics on leak-free clip-level split (`5,973` val sequences, `hidden_dim=256`):
  - `yaw_MAE = 0.542°` (`moving_target = 0.799°`), `pitch_MAE = 0.189°`
  - `dir_acc = 91.04%`, `fire_F1 = 0.8971` (`precision = 91.6%`, `recall = 87.9%`)

---

## Root Causes Fixed
1. **Screen-center blacklist bug (`live/play_cs2.py`):** Previously blacklisted `(hx, hy) ≈ (0.50, 0.50)` in screen space after 3 misses, causing the agent to ignore newly acquired bots centered under the crosshair for 2.5s. Replaced with a **world-angle `(yaw, pitch)` blacklist**.
2. **Helmet-crown label bias & missing far-bot scale (`data/build_pose_dataset.py`):** Shifted keypoint extraction from `0.10*h` to `0.135*h` (true CS2 skull/eyes center), expanded synthetic `aim_botz` cutouts down to `34 px` tall with 35% waist-ledge occlusion, and scaled to 12 shards across all 7 maps (14,000 images).
3. **Undertrained Stage 1 (`models/train_pose_detector.py`):** Trained full 30 epochs with `pose=24.0` (`2×` default keypoint loss weight).
4. **Sweep ping-pong & reload stalls (`live/play_cs2.py`):** Increased `idle_frames` hysteresis (`2 → 8`) and enabled `sv_infinite_ammo 1`.
