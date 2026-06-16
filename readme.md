# TurtleBot3 Autonomous Navigation with Deep Reinforcement Learning

Autonomous indoor navigation system for TurtleBot3 trained with PPO (RSL-RL) in Isaac Lab using a 9-level curriculum learning framework.

The policy is a Transformer-based model (LiDAR encoder + navigation state encoder) trained entirely in simulation and deployed to real hardware via ONNX export.

---

## Architecture

```
obs (N, H, 367)
  ├─ lidar  (N, H, 360) → LidarEncoder [Conv1d]  → (N, H, 64)
  └─ state  (N, H,   7) → PosEncoder   [Linear]  → (N, H, 32)
                          concat                  → (N, H, 96)
                          TimestepEncoder + PosEmbedding
                          TransformerEncoder (d=96, heads=4, layers=2)
                          last token              → (N, 96)
                          MLP [256 → 128]         → (N, 2)  [v, w]
```

**Observation (7 state dims + 360 LiDAR dims, history length H):**

| Index | Description |
|-------|-------------|
| 0 | dx to goal (normalized) |
| 1 | dy to goal (normalized) |
| 2 | linear velocity |
| 3 | angular velocity |
| 4–6 | forward direction vector (dir_x, dir_y, dir_z) |
| 7–366 | LiDAR scan (360° normalized distances) |

**Action:** `[linear_velocity, angular_velocity]` — clipped to `[-1, 1]`, scaled by `max_linear_speed` / `max_angular_speed`.

---

## Curriculum

Training progresses through 9 levels automatically based on a sliding-window success rate.

| Level | Description |
|-------|-------------|
| 1 | Fixed goal, no obstacles |
| 2 | Random goal, no obstacles |
| 3 | + Static obstacle cube |
| 4 | + Stationary target cylinder |
| 5 | + Moving target cylinder |
| 6 | + Sine-wave obstacle cylinder; dynamic cube spawn |
| 7 | Corridor navigation with random rotation per episode |
| 8 | Corridor + zigzag obstacle cubes (L-R-L / R-L-R) |
| 9 | Corridor + moving decoy cylinder (two approach modes) |

Levels 7–9 use **curriculum replay** (configurable ratio) to prevent catastrophic forgetting of earlier levels.

---

## Project Structure

```
turtlebot3nav/
├── agent/
│   ├── level1_model.py       # Transformer policy model
│   └── rsl_rl_cfg.py         # RSL-RL PPO runner & model configs
├── env/
│   ├── environment.py        # Turtlebot3Env + curriculum logic
│   └── scene.py              # Isaac Lab scene config
├── manager/
│   ├── observation.py        # Observation terms
│   ├── reward.py             # Reward functions
│   ├── termination.py        # Termination conditions
│   └── curriculum.py        # Auto-advance curriculum manager
├── scripts/
│   ├── train.py              # Training entry point
│   ├── play.py               # Inference / visualization
│   ├── test.py               # Manual control & debug tests
│   └── export_onnx.py        # Export policy to ONNX
├── cfg_loader.py             # config.yaml → SimpleNamespace
└── config.yaml               # All hyperparameters
```

---

## Requirements

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- isaaclab-rl
- PyTorch
- ONNX Runtime (for deployment)

---

## Quick Start

All commands are run from the Isaac Lab root:

```bash
cd /home/lars/isaaclab/IsaacLab
```

**Train:**
```bash
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --num_envs 64
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --checkpoint logs/rsl_rl/.../model_N.pt
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --resume
```

**Play (inference):**
```bash
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/play.py \
    --checkpoint logs/rsl_rl/turtlebot3_navigation-v5/.../model_best_level8.pt \
    --num_envs 1 --level 8
```

**Export to ONNX:**
```bash
python3 source/workspace/turtlebot3nav/scripts/export_onnx.py \
    --checkpoint logs/rsl_rl/.../model_best_level8.pt \
    --output level8.onnx \
    --state_dim 7 --lidar_dim 180 --history_length 10
```

**Manual keyboard control / debug tests:**
```bash
./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/test.py
```

---

## Configuration

All hyperparameters live in `config.yaml`. Key sections:

| Section | Description |
|---------|-------------|
| `scene` | Number of parallel environments, spacing |
| `env` | Episode length, position/LiDAR range limits |
| `action` | Max linear / angular speed |
| `lidar` | Resolution, FOV, update period |
| `reward.levelN` | Per-level reward weights |
| `algorithm` | PPO hyperparameters, log_std clamp |
| `curriculum` | Success threshold, window size, replay ratio |
| `corridor` | Dimensions, cube gaps, decoy speeds |

Changes to `config.yaml` are picked up automatically at runtime — no code changes needed.

---

## Deployment

Export the trained policy to ONNX and run inference on Raspberry Pi:

```bash
# Export
python3 source/workspace/turtlebot3nav/scripts/export_onnx.py \
    --checkpoint model_best_level8.pt --output policy.onnx \
    --lidar_dim 180 --history_length 10

# Input shape:  (1, H * (state_dim + lidar_dim))  =  (1, 10 * 187)  =  (1, 1870)
# Output shape: (1, 2)  →  [linear_vel, angular_vel]
```

The ONNX model is self-contained and runs with ONNX Runtime on any platform without Isaac Lab.

---

## Key Design Decisions

- **LiDAR-only perception** — no camera, works in any lighting condition
- **History window** — Transformer over H=10 timesteps replaces recurrent state
- **Curriculum replay** — 50% of envs replay earlier levels to prevent forgetting
- **log_std clamping** — forward hook clamps action std to a stable range via yaml
- **Single config file** — `config.yaml` is the sole source of truth; all managers read from it at instantiation