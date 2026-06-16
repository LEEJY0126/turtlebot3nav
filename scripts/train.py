"""TurtleBot3 v5 — Curriculum training script.

Usage:
    cd /home/lars/isaaclab/IsaacLab
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --num_envs 64
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --resume
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --resume_dir logs/rsl_rl/.../2026-01-01_00-00-00
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/train.py --checkpoint logs/rsl_rl/turtlebot3_navigation-v5/2026-05-30_22-32-32_level1/model_3000.pt
"""

import os
import sys
import glob
import argparse

# ── Workspace path registration ────────────────────────────
WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

# ── AppLauncher ────────────────────────────────────────────
# pxr (Isaac Sim) modules are only available after AppLauncher.
# All cfg_loader / isaaclab imports must happen below AppLauncher.
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Turtlebot3 v5 Curriculum Training")
parser.add_argument("--num_envs",       type=int,  default=None)
parser.add_argument("--max_iterations", type=int,  default=None)
parser.add_argument("--seed",           type=int,  default=42)
parser.add_argument("--video",          action="store_true", default=False)
parser.add_argument("--video_length",   type=int,  default=200)
parser.add_argument("--video_interval", type=int,  default=2000)
parser.add_argument("--resume",         action="store_true", default=False)
parser.add_argument("--resume_dir",     type=str,  default=None)
parser.add_argument("--checkpoint",     type=str,  default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if not args_cli.video:
    args_cli.headless = True

app_launcher = AppLauncher(args_cli)

# ── Contact sensor API ─────────────────────────────────────
from pxr import Usd, PhysxSchema
usda_path = "/home/lars/isaaclab/IsaacLab/source/workspace/turtlebot3nav/world/turtlebot3_burger.usda"
stage = Usd.Stage.Open(usda_path)
prim  = stage.GetPrimAtPath("/turtlebot3_burger/base_footprint")
if prim.IsValid():
    PhysxSchema.PhysxContactReportAPI.Apply(prim)
    stage.GetRootLayer().Save()
    print("[INFO] PhysxContactReportAPI applied")

simulation_app = app_launcher.app

# ══════════════════════════════════════════════════════════════════════════════
# Imports after AppLauncher — pxr / isaaclab / cfg_loader all loaded here
# ══════════════════════════════════════════════════════════════════════════════

import gymnasium as gym
import torch
import time
import logging
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
from turtlebot3nav.agent.goal_predictor import GoalPredictor
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# Load cfg_loader directly to avoid traversing the full turtlebot3nav package
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "cfg_loader",
    os.path.join(WORKSPACE, "turtlebot3nav", "cfg_loader.py"),
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
C = _mod.C   # config.yaml namespace

import turtlebot3nav
from turtlebot3nav.env.environment import Turtlebot3EnvCfg
from turtlebot3nav.agent.rsl_rl_cfg import Turtlebot3PPORunnerLevel1Cfg

logger = logging.getLogger(__name__)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True
torch.backends.cudnn.deterministic    = False
torch.backends.cudnn.benchmark        = False


# ── Utilities ──────────────────────────────────────────────

def get_latest_checkpoint(folder: str) -> str | None:
    """Return the checkpoint with the highest numeric suffix in the folder."""
    # Collect only model_{number}.pt files (excludes model_level1.pt etc.)
    numeric = []
    for f in glob.glob(os.path.join(folder, "model_*.pt")):
        stem = os.path.basename(f)[len("model_"):-len(".pt")]
        if stem.isdigit():
            numeric.append((int(stem), f))
    if not numeric:
        return None
    numeric.sort(key=lambda x: x[0])
    return numeric[-1][1]


def get_latest_run_dir(log_root: str) -> str | None:
    """Return the most recently created run directory under log_root."""
    dirs = [d for d in glob.glob(os.path.join(log_root, "*")) if os.path.isdir(d)]
    return sorted(dirs)[-1] if dirs else None


# ── Main ───────────────────────────────────────────────────

def main():
    device = getattr(args_cli, "device", None) or "cuda:0"

    # Build configs — all values already injected from config.yaml via C
    env_cfg   = Turtlebot3EnvCfg()
    agent_cfg = Turtlebot3PPORunnerLevel1Cfg()

    # CLI overrides
    if args_cli.num_envs:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations:
        agent_cfg.max_iterations = args_cli.max_iterations

    env_cfg.seed       = args_cli.seed
    env_cfg.sim.device = device
    agent_cfg.device   = device
    agent_cfg.seed     = args_cli.seed

    print(f"[CFG] num_envs         : {env_cfg.scene.num_envs}")
    print(f"[CFG] episode_length_s : {env_cfg.episode_length_s}")
    print(f"[CFG] max_iterations   : {agent_cfg.max_iterations}")
    print(f"[CFG] initial_level    : {env_cfg.initial_curriculum_level}")

    # Log directory
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir  = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root, log_dir)
    print(f"[INFO] Logging to: {log_dir}")

    # Build environment
    gym_id = f"Isaac-Navigation-Turtlebot-v{C.version}"
    print(f"[INFO] gym env: {gym_id}")

    env = gym.make(gym_id, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    print(f"[CFG] num_envs (actual): {env.unwrapped.num_envs}")

    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos", "train"),
            step_trigger=lambda s: s % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )

    # RSL-RL wrapper and runner
    env    = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    agent_cfg.max_iterations = C.algorithm.max_iterations
    agent_cfg.save_interval  = C.algorithm.save_interval
    if args_cli.max_iterations:
        agent_cfg.max_iterations = args_cli.max_iterations
    print(f"[CFG] max_iterations (final): {agent_cfg.max_iterations}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=device)

    env.unwrapped._runner         = runner
    env.unwrapped._runner_log_dir = log_dir
    env.unwrapped._registered_models = [runner.alg.actor, runner.alg.critic]
    print("[INFO] Actor/Critic models registered")

    # ── GoalPredictor init — auto-updated inside env.step() ──────────
    goal_predictor = GoalPredictor(
        state_dim      = 7,
        lidar_dim      = C.lidar.lidar_dim,
        history_length = C.observation.history_length,
        gru_hidden_dim = 128,
    ).to(device)
    goal_predictor.train()
    # Unwrap all wrappers to reach Turtlebot3Env
    _uw = env
    while hasattr(_uw, 'env'):
        _uw = _uw.env
    while hasattr(_uw, 'unwrapped') and _uw.unwrapped is not _uw:
        _uw = _uw.unwrapped
    print(f"[INFO] GoalPredictor target env: {type(_uw).__name__}")
    _uw._goal_predictor = {
        'model':         goal_predictor,
        'optim':         torch.optim.Adam(goal_predictor.parameters(), lr=1e-3),
        'loss_fn':       torch.nn.MSELoss(),
        'losses':        [],
        'step':          0,
        'log_interval':  C.algorithm.gp_log_interval,    # yaml: algorithm.gp_log_interval
        'save_interval': C.algorithm.gp_save_interval,   # yaml: algorithm.gp_save_interval
        'save_dir':      log_dir,
    }
    print("[INFO] GoalPredictor initialized")

    # ── GoalPredictor data collection buffer ──────────────────────────
    gp_buffer_size = C.algorithm.gp_buffer_size          # yaml: algorithm.gp_buffer_size
    gp_save_every  = C.algorithm.gp_data_save_interval   # yaml: algorithm.gp_data_save_interval (iterations)
    from collections import deque as _deque
    _uw._gp_buffer = {
        'obs':   _deque(maxlen=gp_buffer_size),
        'goal':  _deque(maxlen=gp_buffer_size),
        'count': 0,
    }
    print(f"[INFO] GoalPredictor buffer initialized (size={gp_buffer_size})")

    # Checkpoint loading
    if args_cli.checkpoint:
        runner.load(args_cli.checkpoint)
        print(f"[INFO] Loaded: {args_cli.checkpoint}")
    elif args_cli.resume_dir:
        ckpt = get_latest_checkpoint(args_cli.resume_dir)
        if not ckpt:
            raise FileNotFoundError(f"No checkpoint in: {args_cli.resume_dir}")
        runner.load(ckpt)
        print(f"[INFO] Resumed: {ckpt}")
    elif args_cli.resume:
        latest = get_latest_run_dir(log_root)
        if not latest:
            raise FileNotFoundError(f"No run dirs in: {log_root}")
        ckpt = get_latest_checkpoint(latest)
        if not ckpt:
            raise FileNotFoundError(f"No checkpoint in: {latest}")
        runner.load(ckpt)
        print(f"[INFO] Resumed: {ckpt}")

    # Save configs
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"),   env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # Also copy the original config.yaml
    import shutil as _shutil
    _config_src = os.path.join(WORKSPACE, "turtlebot3nav", "config.yaml")
    _config_dst = os.path.join(log_dir, "params", "config.yaml")
    if os.path.exists(_config_src):
        _shutil.copy2(_config_src, _config_dst)
        print(f"[INFO] config.yaml saved → {_config_dst}")

    # ── Training loop ─────────────────────────────────────────────────
    # Single runner.learn() call; save_interval is handled internally by OnPolicyRunner.
    start       = time.time()
    save_interval = C.algorithm.save_interval
    total_iters   = agent_cfg.max_iterations
    print(f"[CFG] save_interval={save_interval} total_iters={total_iters}")

    runner.learn(
        num_learning_iterations=total_iters,
        init_at_random_ep_len=True,
    )

    # Save GoalPredictor dataset on training completion
    gp_buf = getattr(_uw, '_gp_buffer', None)
    if gp_buf and len(gp_buf['obs']) > 0:
        ds_path = os.path.join(log_dir, "gp_dataset_final.pt")
        torch.save({
            'obs':   torch.cat(list(gp_buf['obs']),  dim=0),
            'goal':  torch.cat(list(gp_buf['goal']), dim=0),
            'count': gp_buf['count'],
        }, ds_path)
        print(f"[GoalPredictor] final dataset → {ds_path} ({gp_buf['count']} samples)")

    # Save GoalPredictor model
    gp_path = os.path.join(log_dir, "goal_predictor.pt")
    torch.save({
        "model_state_dict": gp_model.state_dict(),
        "state_dim":        7,
        "lidar_dim":        C.lidar.lidar_dim,
        "history_length":   C.observation.history_length,
        "gru_hidden_dim":   128,
    }, gp_path)
    print(f"[INFO] GoalPredictor saved → {gp_path}")
    print(f"[INFO] Training time: {round(time.time() - start, 2)}s")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()