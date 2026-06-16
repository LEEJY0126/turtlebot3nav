"""TurtleBot3 v5 play script.

Usage:
    cd /home/lars/isaaclab/IsaacLab

    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/play.py \
        --checkpoint /home/lars/isaaclab/IsaacLab/logs/rsl_rl/turtlebot3_navigation-v5/2026-05-31_06-11-25_level1/model_2400.pt \
        --num_envs 1 --level 7

    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/play.py \
        --checkpoint logs/rsl_rl/turtlebot3_navigation-v5/2026-05-27_16-56-00_level1/model_best_level5.pt \
        --num_envs 1 --level 5

    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/play.py \
        --checkpoint logs/rsl_rl/.../model_N.pt --num_envs 1 --headless

    # Force a specific curriculum level
    ./isaaclab.sh -p source/workspace/turtlebot3nav/scripts/play.py \
        --checkpoint logs/rsl_rl/.../model_N.pt --num_envs 1 --level 2
"""

import argparse
import os
import sys

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Turtlebot3 v5 Play")
parser.add_argument("--num_envs",     type=int, default=1)
parser.add_argument("--checkpoint",   type=str, required=True)
parser.add_argument("--num_steps",    type=int, default=10000)
parser.add_argument("--video",        action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=500)
parser.add_argument("--level",        type=int, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)

from pxr import Usd, PhysxSchema
usda_path = "/home/lars/isaaclab/IsaacLab/source/workspace/turtlebot3_4/world/turtlebot3_burger.usda"
stage = Usd.Stage.Open(usda_path)
prim  = stage.GetPrimAtPath("/turtlebot3_burger/base_footprint")
if prim.IsValid():
    PhysxSchema.PhysxContactReportAPI.Apply(prim)
    stage.GetRootLayer().Save()
    print("[INFO] PhysxContactReportAPI applied")

simulation_app = app_launcher.app

import torch
import gymnasium as gym
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "cfg_loader",
    os.path.join(WORKSPACE, "turtlebot3nav", "cfg_loader.py"),
)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
C = _mod.C

import turtlebot3nav
from turtlebot3nav.env.environment import Turtlebot3EnvCfg
from turtlebot3nav.agent.rsl_rl_cfg import Turtlebot3PPORunnerLevel1Cfg, Turtlebot3PPORunnerLevel0Cfg


def main():
    device = getattr(args_cli, "device", None) or "cuda:0"

    env_cfg   = Turtlebot3EnvCfg()
    agent_cfg = Turtlebot3PPORunnerLevel1Cfg()

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = device
    agent_cfg.device       = device

    level = args_cli.level if args_cli.level is not None else C.curriculum.initial_level
    env_cfg.initial_curriculum_level = level

    print(f"[CFG] num_envs         : {env_cfg.scene.num_envs}")
    print(f"[CFG] episode_length_s : {env_cfg.episode_length_s}")
    print(f"[CFG] curriculum_level : {level}")

    gym_id = f"Isaac-Navigation-Turtlebot-v{C.version}"
    print(f"[INFO] gym env: {gym_id}")

    env = gym.make(gym_id, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if hasattr(env.unwrapped, "set_curriculum_level"):
        env.unwrapped.set_curriculum_level(level)
        print(f"[INFO] Curriculum level set to: {level}")

    if args_cli.video:
        log_dir = os.path.join("logs", "play", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=os.path.join(log_dir, "videos"),
            step_trigger=lambda s: s == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=os.path.dirname(args_cli.checkpoint),
        device=device,
    )
    runner.load(args_cli.checkpoint)
    print(f"[INFO] Loaded: {args_cli.checkpoint}")

    env.unwrapped._registered_models = [runner.alg.actor, runner.alg.critic]

    policy = runner.get_inference_policy(device=device)

    # ── Obs normalizer status ─────────────────────────────
    print(f"[INFO] empirical_normalization: {agent_cfg.empirical_normalization}")
    if hasattr(env, 'obs_normalizer') and env.obs_normalizer is not None:
        print(f"[INFO] obs_normalizer loaded")
    else:
        print(f"[WARN] obs_normalizer not found — normalization not applied")

    obs, _ = env.reset()
    step   = 0

    # LiDAR back index (0=front, lidar_dim//2=back)
    lidar_dim  = C.lidar.lidar_dim
    lidar_back = lidar_dim // 2

    with torch.inference_mode():
        while simulation_app.is_running() and step < args_cli.num_steps:
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)

            uw = env.unwrapped

            # ── Robot and goal positions ───────────────────
            robot_w = uw.scene["turtlebot3_burger"].data.root_pos_w[0]
            origins = uw.scene.env_origins[0]
            rx = (robot_w[0] - origins[0]).item()
            ry = (robot_w[1] - origins[1]).item()
            gx, gy = uw.goal_pos[0].tolist()

            root_vel = uw.scene["turtlebot3_burger"].data.root_vel_w[0]
            lin_vel  = torch.norm(root_vel[:3]).item()
            ang_vel  = root_vel[5].item()

            raw_act = uw.action_manager.action[0]
            lv      = getattr(uw, "curriculum_level", 0)
            g_label = "TGT" if getattr(uw, "goal_target", torch.zeros(1))[0].item() == 0 else "DEC"

            # ── LiDAR distances (recomputed each step) ─────
            robot_pos    = uw.scene["turtlebot3_burger"].data.root_pos_w[0]
            lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=device)
            ray_hits     = uw.scene["lidar_cfg"].data.ray_hits_w[0]      # (lidar_dim, 3)
            lidar_dists  = torch.norm(ray_hits - lidar_origin.unsqueeze(0), dim=-1)
            lidar_dists  = torch.nan_to_num(
                lidar_dists,
                nan=uw.cfg.max_lidar_range,
                posinf=uw.cfg.max_lidar_range,
            ).clamp(max=uw.cfg.max_lidar_range)

            lidar_front  = lidar_dists[0].item()
            lidar_back_  = lidar_dists[lidar_back].item()
            lidar_argmin = lidar_dists.argmin().item()
            lidar_min    = lidar_dists[lidar_argmin].item()
            # World→local conversion of the closest hit point
            hit_w     = ray_hits[lidar_argmin]
            hit_local = hit_w - uw.scene.env_origins[0]

            net_forces = uw.scene["contact_sensor"].data.net_forces_w[0, :, :2]  # (B, 2)
            force_norm = torch.norm(net_forces, dim=-1).max().item()

            print(
                f"[L{lv}|{g_label}] "
                f"robot=({rx:.2f},{ry:.2f}) | "
                f"goal=({gx:.2f},{gy:.2f}) | "
                f"act=({raw_act[0]:.2f},{raw_act[1]:.2f}) | "
                f"v={lin_vel:.3f} w={ang_vel:.3f} | "
                f"lidar F={lidar_front:.3f}m B={lidar_back_:.3f}m "
                f"min={lidar_min:.3f}m@{lidar_argmin}deg "
                f"hit=({hit_local[0]:.2f},{hit_local[1]:.2f},{hit_local[2]:.2f}) | "
                f"force={force_norm:.3f}N",
                end="\r"
            )

            # ── Episode end logging ────────────────────────
            if dones.any():
                term_manager = uw.termination_manager

                for i in dones.nonzero().squeeze(-1).tolist():
                    reasons = []
                    for term_name in term_manager._term_names:
                        val = term_manager.get_term(term_name)
                        if val is not None and val[i]:
                            if term_name == "success":
                                reasons.append("SUCCESS ✅")
                            elif term_name == "fail":
                                reasons.append("FAIL ❌")
                            elif term_name == "collision":
                                reasons.append("COLLISION 💥")
                    if not reasons:
                        reasons.append("TIMEOUT ⏱")

                    rxi = (uw.scene["turtlebot3_burger"].data.root_pos_w[i, 0]
                           - uw.scene.env_origins[i, 0]).item()
                    ryi = (uw.scene["turtlebot3_burger"].data.root_pos_w[i, 1]
                           - uw.scene.env_origins[i, 1]).item()
                    gxi, gyi = uw.goal_pos[i].tolist()
                    dist     = ((rxi - gxi)**2 + (ryi - gyi)**2) ** 0.5
                    cum_r    = getattr(uw, "episode_cumulative_reward", torch.zeros(1))

                    nf_ep = torch.norm(
                        uw.scene["contact_sensor"].data.net_forces_w[i, :, :2], dim=-1
                    ).max().item()

                    print(
                        f"\n[EP END env={i}] {' | '.join(reasons)} | "
                        f"robot=({rxi:.2f},{ryi:.2f}) | "
                        f"goal=({gxi:.2f},{gyi:.2f}) | "
                        f"dist={dist:.3f}m | "
                        f"force={nf_ep:.3f}N | "
                        f"cumulative_reward={cum_r[i].item():.2f}"
                    )

            step += 1

    print(f"\n[INFO] Done. Ran {step} steps.")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()