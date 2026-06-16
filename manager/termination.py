# termination.py
# Location: source/workspace/turtlebot3nav/manager/termination.py

import os, sys
_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs import mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from turtlebot3nav.cfg_loader import C


# ── Termination functions ──────────────────────────────────────────────────────

def reached_goal_term(
    env: ManagerBasedRLEnv,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Terminate with success when the robot enters the goal proximity zone."""
    robot_w = env.scene["turtlebot3_burger"].data.root_pos_w
    robot_x = robot_w[:, 0] - env.scene.env_origins[:, 0]
    robot_y = robot_w[:, 1] - env.scene.env_origins[:, 1]
    dx   = robot_x - env.goal_pos[:, 0]
    dy   = robot_y - env.goal_pos[:, 1]
    dist = torch.sqrt(dx * dx + dy * dy)
    return dist < threshold


def collision_term_lidar(
    env: ManagerBasedRLEnv,
    lidar_min_threshold: float = 0.09,
    warmup_steps: int = 5,
) -> torch.Tensor:
    """Terminate with collision when the minimum LiDAR distance falls below the threshold."""
    robot_pos    = env.scene["turtlebot3_burger"].data.root_pos_w
    lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=env.device)
    ray_hits     = env.scene["lidar_cfg"].data.ray_hits_w

    distances = torch.norm(ray_hits - lidar_origin.unsqueeze(1), dim=-1)
    distances = torch.nan_to_num(
        distances, nan=env.cfg.max_lidar_range, posinf=env.cfg.max_lidar_range
    ).clamp(max=env.cfg.max_lidar_range)

    lidar_min   = distances.min(dim=-1).values          # (N,)
    in_contact  = lidar_min < lidar_min_threshold
    past_warmup = env.episode_length_buf > warmup_steps
    return in_contact & past_warmup


def score_fail_term(
    env: ManagerBasedRLEnv,
    score_threshold: float = -100.0,
) -> torch.Tensor:
    """Terminate when the cumulative episode reward falls below the score threshold."""
    return env.episode_cumulative_reward <= score_threshold


# ── Termination config ─────────────────────────────────────────────────────────

@configclass
class TerminationManagerCfg:
    """Termination manager config: timeout, success, collision, and score-fail conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Distance-based goal success termination
    success = DoneTerm(
        func=reached_goal_term,
        params={"threshold": C.termination.reached_goal_threshold},
    )

    # LiDAR-based collision termination
    collision = DoneTerm(
        func=collision_term_lidar,
        params={
            "lidar_min_threshold": C.termination.lidar_collision_threshold,  # yaml: termination.lidar_collision_threshold
            "warmup_steps":        C.termination.warmup_steps,
        },
    )

    fail = DoneTerm(
        func=score_fail_term,
        params={"score_threshold": C.curriculum.score_fail},
    )