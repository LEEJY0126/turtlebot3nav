# reward.py
# Location: source/workspace/turtlebot3nav/manager/reward.py

import os, sys
_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

import torch
import torch.nn.functional as F
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from turtlebot3nav.cfg_loader import C


# ── Helpers ───────────────────────────────────────────────────────────────────

def _robot_target_dist(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return Euclidean distance from robot to goal_pos for each env. Shape: (N,)."""
    robot_w = env.scene["turtlebot3_burger"].data.root_pos_w
    robot_x = robot_w[:, 0] - env.scene.env_origins[:, 0]
    robot_y = robot_w[:, 1] - env.scene.env_origins[:, 1]
    dx = robot_x - env.goal_pos[:, 0]
    dy = robot_y - env.goal_pos[:, 1]
    return torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)


def _level_cfg(env: ManagerBasedRLEnv):
    """Return the reward config for the current curriculum level."""
    lv = getattr(env, 'curriculum_level', 0)
    if lv == 1: return C.reward.level1
    if lv == 2: return C.reward.level2
    if lv == 3: return C.reward.level3
    if lv == 4: return C.reward.level4
    if lv == 5: return C.reward.level5
    if lv == 6: return C.reward.level6
    if lv == 7: return C.reward.level7
    if lv == 8: return C.reward.level8
    return C.reward.level9   # level 9+


# ── Reward functions ──────────────────────────────────────────────────────────

def delta_distance_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for moving toward the goal; negative when moving away.

    Supports per-axis weighting for corridor environments:
        yaml: reward.levelN.motion_weight_x  (default 1.0 — x-axis weight)
              reward.levelN.motion_weight_y  (default 1.0 — y-axis weight)
              reward.levelN.motion_clamp_min / motion_clamp_max

    Higher weight_x encourages forward progress along the corridor.
    When weight_x == weight_y == 1.0, this is equivalent to standard delta_distance.
    """
    robot_w  = env.scene["turtlebot3_burger"].data.root_pos_w
    robot_xy = robot_w[:, :2] - env.scene.env_origins[:, :2]   # (N, 2) local

    if "prev_xy" not in env.extras:
        env.extras["prev_xy"] = robot_xy.clone()
        return torch.zeros(env.num_envs, device=env.device)

    is_new = (env.episode_length_buf <= 1)
    if is_new.any():
        env.extras["prev_xy"][is_new] = robot_xy[is_new]

    # Unit vector toward goal
    goal_vec  = env.goal_pos - robot_xy                          # (N, 2)
    goal_dist = goal_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    goal_dir  = goal_vec / goal_dist                             # (N, 2)

    # Displacement since last step
    move_vec = robot_xy - env.extras["prev_xy"]                  # (N, 2)
    env.extras["prev_xy"] = robot_xy.clone()

    # Project x/y displacement components onto goal direction
    delta_x = move_vec[:, 0] * goal_dir[:, 0]                   # (N,)
    delta_y = move_vec[:, 1] * goal_dir[:, 1]                   # (N,)

    cfg       = _level_cfg(env)
    wx        = float(getattr(cfg, 'motion_weight_x', 1.0))
    wy        = float(getattr(cfg, 'motion_weight_y', 1.0))
    max_step  = env.cfg.max_linear_speed * env.cfg.sim.dt * env.cfg.decimation
    clamp_min = float(getattr(cfg, 'motion_clamp_min', -1.0))
    clamp_max = float(getattr(cfg, 'motion_clamp_max',  1.0))

    # Weighted sum, normalized, clamped
    delta = (wx * delta_x + wy * delta_y) / max(wx + wy, 1e-6) * 2.0
    return (delta / max_step).clamp(min=clamp_min, max=clamp_max)


def heading_alignment_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cosine similarity between actual movement direction and goal direction. Range: [-1, 1]."""
    robot_w  = env.scene["turtlebot3_burger"].data.root_pos_w
    curr_pos = robot_w[:, :2] - env.scene.env_origins[:, :2]

    if "prev_pos" not in env.extras:
        env.extras["prev_pos"] = curr_pos.clone()
        return torch.zeros(env.num_envs, device=env.device)

    prev_pos = env.extras["prev_pos"]

    is_new = (env.episode_length_buf <= 1)
    if is_new.any():
        prev_pos[is_new] = curr_pos[is_new]

    move_vec  = curr_pos - prev_pos
    env.extras["prev_pos"] = curr_pos.clone()

    move_norm  = torch.norm(move_vec, dim=-1)
    stationary = move_norm < 1e-5

    move_dir = F.normalize(move_vec, dim=-1)
    goal_dir = F.normalize(env.goal_pos - curr_pos, dim=-1)

    reward = (move_dir * goal_dir).sum(dim=-1)
    reward[stationary] = 0.0
    return reward


def success_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """One-time bonus when the robot first enters the goal proximity zone."""
    cfg     = _level_cfg(env)
    dist    = _robot_target_dist(env)
    in_zone = dist < cfg.proximity_threshold

    if "prev_in_zone" not in env.extras:
        env.extras["prev_in_zone"] = in_zone.clone()
        return torch.zeros(env.num_envs, device=env.device)

    just_entered = (~env.extras["prev_in_zone"]) & in_zone
    env.extras["prev_in_zone"] = in_zone.clone()

    remaining_steps = (env.max_episode_length - env.episode_length_buf).float().clamp(min=0.0)
    time_bonus = cfg.success_time_bonus_per_step * remaining_steps

    return just_entered.float() * (1.0 + time_bonus)


def collision_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty when the minimum LiDAR distance drops below the collision threshold."""
    cfg          = _level_cfg(env)
    robot_pos    = env.scene["turtlebot3_burger"].data.root_pos_w
    lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=env.device)
    ray_hits     = env.scene["lidar_cfg"].data.ray_hits_w

    distances = torch.norm(ray_hits - lidar_origin.unsqueeze(1), dim=-1)
    distances = torch.nan_to_num(
        distances, nan=env.cfg.max_lidar_range, posinf=env.cfg.max_lidar_range
    ).clamp(max=env.cfg.max_lidar_range)

    lidar_min   = distances.min(dim=-1).values
    in_contact  = (lidar_min < cfg.lidar_collision_threshold).float()
    past_warmup = (env.episode_length_buf > cfg.warmup_steps).float()
    return in_contact * past_warmup


def alive_penalty_outside_threshold(
    env: ManagerBasedRLEnv,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Per-step penalty when the robot is farther than threshold from the goal."""
    return (_robot_target_dist(env) >= threshold).float()


def angular_acceleration_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty proportional to angular acceleration to discourage abrupt turning."""
    curr_w = env.scene["turtlebot3_burger"].data.root_ang_vel_b[:, 2]

    if "prev_ang_vel" not in env.extras:
        env.extras["prev_ang_vel"] = curr_w.clone()
        return torch.zeros(env.num_envs, device=env.device)

    is_new = (env.episode_length_buf <= 1)
    if is_new.any():
        env.extras["prev_ang_vel"][is_new] = curr_w[is_new]

    dt          = env.cfg.sim.dt * env.cfg.decimation
    ang_accel   = (curr_w - env.extras["prev_ang_vel"]) / dt
    env.extras["prev_ang_vel"] = curr_w.clone()

    max_accel = env.cfg.max_angular_speed / dt
    return (ang_accel.abs() / max_accel).clamp(max=1.0)


def angular_velocity_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty proportional to |yaw rate| to suppress in-place spinning.

    Normalized by max_angular_speed → range [0, 1].
    Controlled by yaml reward.levelN.angular_velocity_weight (negative value).
    """
    w = env.scene["turtlebot3_burger"].data.root_ang_vel_b[:, 2]  # (N,)
    return (w.abs() / env.cfg.max_angular_speed).clamp(max=1.0)   # [0, 1]


def collision_avoidance_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward based on frontal LiDAR clearance when moving toward the goal.

    Conditions for activation:
        - Robot must be moving (not stationary or reversing).
        - Movement direction must have a positive dot product with goal direction.
        - Only the ray closest to the robot's heading is considered.

    reward = ray_dist / max_lidar_range → [0, 1] (higher = more clearance).
    """
    lv = getattr(env, 'curriculum_level', 0)
    if lv < 2:
        return torch.zeros(env.num_envs, device=env.device)

    robot_pos = env.scene["turtlebot3_burger"].data.root_pos_w
    curr_pos  = robot_pos[:, :2] - env.scene.env_origins[:, :2]  # (N, 2)

    if "ca_prev_pos" not in env.extras:
        env.extras["ca_prev_pos"] = curr_pos.clone()
        return torch.zeros(env.num_envs, device=env.device)

    is_new = (env.episode_length_buf <= 1)
    if is_new.any():
        env.extras["ca_prev_pos"][is_new] = curr_pos[is_new]

    move_vec  = curr_pos - env.extras["ca_prev_pos"]   # (N, 2)
    env.extras["ca_prev_pos"] = curr_pos.clone()

    move_norm  = torch.norm(move_vec, dim=-1)           # (N,)
    stationary = move_norm < 1e-5

    # Robot heading vector
    quat = env.scene["turtlebot3_burger"].data.root_quat_w
    w_q, x_q, y_q, z_q = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x   = 1.0 - 2.0 * (y_q**2 + z_q**2)
    fwd_y   = 2.0 * (x_q * y_q + w_q * z_q)
    heading = torch.stack([fwd_x, fwd_y], dim=-1)       # (N, 2)

    # Only active when moving toward goal
    move_dir = F.normalize(move_vec, dim=-1)                      # (N, 2)
    goal_dir = F.normalize(env.goal_pos - curr_pos, dim=-1)       # (N, 2)
    toward_goal = (move_dir * goal_dir).sum(dim=-1) >= 0.0        # (N,) bool

    active = (~stationary) & toward_goal                          # (N,) bool

    # LiDAR ray computation
    lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=env.device)
    ray_hits     = env.scene["lidar_cfg"].data.ray_hits_w  # (N, L, 3)

    ray_hits_xy = torch.nan_to_num(
        ray_hits[..., :2], nan=0.0,
        posinf=env.cfg.max_lidar_range, neginf=-env.cfg.max_lidar_range,
    )
    ray_vec  = ray_hits_xy - lidar_origin[:, :2].unsqueeze(1)  # (N, L, 2)
    ray_dist = torch.norm(ray_vec, dim=-1).clamp(min=1e-6)      # (N, L)
    ray_dist = torch.where(
        ray_dist < 0.16,
        torch.full_like(ray_dist, env.cfg.max_lidar_range),
        ray_dist,
    )
    ray_dir = ray_vec / ray_dist.unsqueeze(-1)  # (N, L, 2)

    # Select the ray closest to the heading direction
    heading_dot = (ray_dir * heading.unsqueeze(1)).sum(dim=-1)  # (N, L)
    closest_idx = heading_dot.argmax(dim=-1)                     # (N,)
    min_front   = ray_dist[torch.arange(env.num_envs, device=env.device), closest_idx]  # (N,)

    reward = min_front / env.cfg.max_lidar_range  # (N,) [0, 1]
    reward[~active] = 0.0
    return reward


def min_lidar_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty that grows as the minimum LiDAR distance decreases.

    penalty = 1 - min_dist / max_lidar_range → [0, 1].
    Higher penalty when closer to obstacles. Set yaml weight to a negative value.
    """
    robot_pos    = env.scene["turtlebot3_burger"].data.root_pos_w
    lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=env.device)
    ray_hits     = env.scene["lidar_cfg"].data.ray_hits_w

    distances = torch.norm(ray_hits - lidar_origin.unsqueeze(1), dim=-1)
    distances = torch.nan_to_num(
        distances, nan=env.cfg.max_lidar_range, posinf=env.cfg.max_lidar_range
    ).clamp(min=0.16, max=env.cfg.max_lidar_range)

    min_dist = distances.min(dim=-1).values  # (N,)
    return 1.0 - min_dist / env.cfg.max_lidar_range  # [0, 1]


def decoy_perpendicular_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Level 9 only: reward for moving perpendicular to the approaching decoy cylinder.

    Uses the 2D cross product magnitude (sin θ) between the robot's movement direction
    and the decoy's movement direction. Higher reward when the robot moves sideways
    to avoid the decoy (θ ≈ 90°).

    Active only when:
        - The robot is moving.
        - The decoy is active (not idle).
        - The decoy is approaching the robot.
        - The robot lies within the decoy's collision path width.
    """
    lv = getattr(env, 'curriculum_level', 0)
    if lv != 9:
        return torch.zeros(env.num_envs, device=env.device)

    # ── Robot movement direction ──────────────────────────
    robot_pos = env.scene["turtlebot3_burger"].data.root_pos_w
    curr_pos  = robot_pos[:, :2] - env.scene.env_origins[:, :2]  # (N, 2)

    if "dp_prev_pos" not in env.extras:
        env.extras["dp_prev_pos"] = curr_pos.clone()
        return torch.zeros(env.num_envs, device=env.device)

    is_new = (env.episode_length_buf <= 1)
    if is_new.any():
        env.extras["dp_prev_pos"][is_new] = curr_pos[is_new]

    move_vec  = curr_pos - env.extras["dp_prev_pos"]   # (N, 2)
    env.extras["dp_prev_pos"] = curr_pos.clone()

    move_norm  = torch.norm(move_vec, dim=-1)           # (N,)
    stationary = move_norm < 1e-5
    robot_dir  = F.normalize(move_vec, dim=-1)          # (N, 2)

    # ── Decoy movement direction ──────────────────────────
    ang    = env._corridor_angle  # (N,)
    mode   = env._dcyl_mode       # (N,)
    active = env._dcyl_active     # (N,)

    corr_x = torch.cos(ang)
    corr_y = torch.sin(ang)

    # mode 1: -corridor axis, mode 2: +corridor axis, idle: zero
    sign = torch.where(mode == 1,
                       torch.full_like(ang, -1.0),
                       torch.where(mode == 2,
                                   torch.full_like(ang,  1.0),
                                   torch.zeros_like(ang)))
    decoy_dir_x = sign * corr_x   # (N,)
    decoy_dir_y = sign * corr_y   # (N,)

    # ── Check whether decoy is approaching ───────────────
    decoy_xy  = env.decoy_pos[:, 0, :]                            # (N, 2)
    dist_vec  = curr_pos - decoy_xy                               # (N, 2) robot→decoy
    dist_now  = dist_vec.norm(dim=-1).clamp(min=1e-6)             # (N,)

    if "dp_prev_dist" not in env.extras:
        env.extras["dp_prev_dist"] = dist_now.clone()
        return torch.zeros(env.num_envs, device=env.device)
    if is_new.any():
        env.extras["dp_prev_dist"][is_new] = dist_now[is_new]

    delta_dist = dist_now - env.extras["dp_prev_dist"]            # positive=moving away
    env.extras["dp_prev_dist"] = dist_now.clone()

    approaching = delta_dist < 0.0                                 # (N,) bool

    # ── Check whether robot is in decoy's collision path ──
    decoy_to_robot = curr_pos - decoy_xy                          # (N, 2)
    # lateral distance = |cross(decoy_dir, decoy→robot)|
    lateral_dist = (decoy_dir_x * decoy_to_robot[:, 1]
                    - decoy_dir_y * decoy_to_robot[:, 0]).abs()   # (N,)
    cfg = _level_cfg(env)
    decoy_radius    = float(getattr(env.cfg, 'decoy_cylinder_radius', 0.1))
    lidar_thresh    = float(getattr(cfg, 'lidar_collision_threshold', 0.16))
    collision_width = decoy_radius + lidar_thresh
    on_path = lateral_dist < collision_width                       # (N,) bool

    # ── 2D cross product → sin θ ──────────────────────────
    cross     = robot_dir[:, 0] * decoy_dir_y - robot_dir[:, 1] * decoy_dir_x  # (N,)
    sin_theta = cross.abs()  # [0, 1]

    # Apply activation masks
    reward = sin_theta
    reward[stationary]   = 0.0   # robot not moving
    reward[~active]      = 0.0   # decoy idle
    reward[~approaching] = 0.0   # decoy moving away
    reward[~on_path]     = 0.0   # robot not in decoy's path

    return reward


def timeout_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """One-time penalty at the final step of a timed-out episode."""
    return (env.episode_length_buf >= env.max_episode_length - 1).float()


# ── Reward config ─────────────────────────────────────────────────────────────

@configclass
class RewardManagerCfg:
    """Reward manager config. All weights are overridden per level by _apply_reward_weights."""

    motion = RewTerm(
        func=delta_distance_reward,
        params={},
        weight=C.reward.level1.motion_weight,
    )

    heading = RewTerm(
        func=heading_alignment_reward,
        params={},
        weight=C.reward.level1.heading_weight,
    )

    success_bonus = RewTerm(
        func=success_bonus,
        params={},
        weight=C.reward.level1.success_bonus_weight,
    )

    collision = RewTerm(
        func=collision_penalty,
        params={},
        weight=C.reward.level1.collision_weight,
    )

    angular_acceleration = RewTerm(
        func=angular_acceleration_penalty,
        params={},
        weight=C.reward.level1.angular_acceleration_weight,
    )

    # Yaw rate penalty to suppress in-place spinning
    # yaml: reward.levelN.angular_velocity_weight (negative)
    angular_velocity = RewTerm(
        func=angular_velocity_penalty,
        params={},
        weight=C.reward.level1.angular_velocity_weight,
    )

    alive_penalty = RewTerm(
        func=alive_penalty_outside_threshold,
        params={"threshold": C.reward.level1.proximity_threshold},
        weight=C.reward.level1.alive_penalty_weight,
    )

    collision_avoidance = RewTerm(
        func=collision_avoidance_reward,
        params={},
        weight=C.reward.level1.collision_avoidance_weight,
    )

    # Penalty that grows as the robot approaches obstacles
    # yaml: reward.levelN.min_lidar_weight (negative)
    min_lidar = RewTerm(
        func=min_lidar_penalty,
        params={},
        weight=C.reward.level1.min_lidar_weight,
    )

    # Level 9 only: reward for evading the decoy perpendicularly
    # yaml: reward.levelN.decoy_perpendicular_weight (positive)
    decoy_perpendicular = RewTerm(
        func=decoy_perpendicular_reward,
        params={},
        weight=C.reward.level1.decoy_perpendicular_weight,
    )

    timeout = RewTerm(
        func=timeout_penalty,
        params={},
        weight=C.reward.level1.timeout_weight,
    )