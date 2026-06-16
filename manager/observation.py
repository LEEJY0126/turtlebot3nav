# observation.py
# Location: source/workspace/turtlebot3nav/manager/observation.py

from isaaclab.utils import configclass
from isaaclab.managers.manager_term_cfg import ObservationGroupCfg
from isaaclab.managers import ObservationTermCfg
from turtlebotnav.cfg_loader import C
import torch


# ── State terms (7 dims) ──────────────────────────────────────────────────────
# dx(1), dy(1), linear_vel(1), angular_vel(1), dir_x(1), dir_y(1), dir_z(1)

def obs_dx(env) -> torch.Tensor:
    """Normalized x displacement from robot to goal in local frame.

    Output: (N, 1)
    """
    if not hasattr(env, "fixed_goal_pos"):
        return torch.zeros(env.num_envs, 1, device=env.device)

    pos_x_local = (
        env.scene["turtlebot3_burger"].data.root_pos_w[:, 0]
        - env.scene.env_origins[:, 0]
    )
    dx = env.fixed_goal_pos[:, 0] - pos_x_local
    return dx.unsqueeze(1) / env.cfg.max_position


def obs_dy(env) -> torch.Tensor:
    """Normalized y displacement from robot to goal in local frame.

    Output: (N, 1)
    """
    if not hasattr(env, "fixed_goal_pos"):
        return torch.zeros(env.num_envs, 1, device=env.device)

    pos_y_local = (
        env.scene["turtlebot3_burger"].data.root_pos_w[:, 1]
        - env.scene.env_origins[:, 1]
    )
    dy = env.fixed_goal_pos[:, 1] - pos_y_local
    return dy.unsqueeze(1) / env.cfg.max_position


def obs_linear_vel(env) -> torch.Tensor:
    """Normalized forward linear velocity."""
    return (
        env.scene["turtlebot3_burger"].data.root_lin_vel_b[:, 0:1]
        / env.cfg.max_linear_speed
    )


def obs_angular_vel(env) -> torch.Tensor:
    """Normalized yaw angular velocity."""
    return (
        env.scene["turtlebot3_burger"].data.root_ang_vel_b[:, 2:3]
        / env.cfg.max_angular_speed
    )


def obs_direction(env) -> torch.Tensor:
    """Robot forward direction vector in world frame.

    Output: (N, 3)  [dir_x, dir_y, dir_z]
    """
    quat = env.scene["turtlebot3_burger"].data.root_quat_w  # (N, 4) [w, x, y, z]
    w = quat[:, 0]
    x = quat[:, 1]
    y = quat[:, 2]
    z = quat[:, 3]

    fwd_x = 1.0 - 2.0 * (y**2 + z**2)
    fwd_y = 2.0 * (x * y + w * z)
    fwd_z = 2.0 * (x * z - w * y)

    return torch.stack([fwd_x, fwd_y, fwd_z], dim=-1)  # (N, 3)


def obs_lidar_scan(env) -> torch.Tensor:
    """Normalized LiDAR scan distances.

    For levels 7–9, ray indices are shifted to align with the corridor rotation angle:
        shift_steps = round(θ / (2π) × lidar_dim), applied via torch.roll.
    Assumes counter-clockwise ray ordering (Isaac Lab default).
    """
    robot_pos    = env.scene["turtlebot3_burger"].data.root_pos_w
    lidar_origin = robot_pos + torch.tensor([0.0, 0.0, 0.191], device=env.device)
    ray_hits     = env.scene["lidar_cfg"].data.ray_hits_w

    distances = torch.norm(ray_hits - lidar_origin.unsqueeze(1), dim=-1)

    distances = torch.nan_to_num(
        distances,
        nan=env.cfg.max_lidar_range,
        posinf=env.cfg.max_lidar_range,
        neginf=env.cfg.max_lidar_range,
    )

    MIN_LIDAR_RANGE = 0.16
    distances = torch.where(
        distances < MIN_LIDAR_RANGE,
        torch.full_like(distances, env.cfg.max_lidar_range),
        distances,
    )
    distances = distances.clamp(max=env.cfg.max_lidar_range) / env.cfg.max_lidar_range  # (N, lidar_dim)

    return distances


# ── Observation Manager ────────────────────────────────────────────────────────

@configclass
class ObservationsCfg:
    """Observation manager config."""

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Observation group for the policy: state (7 dims) + LiDAR scan."""

        history_length:      int  = C.observation.history_length
        flatten_history_dim: bool = C.observation.flatten_history_dim
        concatenate_terms:   bool = True
        enable_corruption:   bool = False

        # state (7 dims):
        #   dx(1), dy(1), linear_vel(1), angular_vel(1),
        #   dir_x(1), dir_y(1), dir_z(1)
        dx          = ObservationTermCfg(func=obs_dx)          # (N, 1)
        dy          = ObservationTermCfg(func=obs_dy)          # (N, 1)
        linear_vel  = ObservationTermCfg(func=obs_linear_vel)  # (N, 1)
        angular_vel = ObservationTermCfg(func=obs_angular_vel) # (N, 1)
        direction   = ObservationTermCfg(func=obs_direction)   # (N, 3)
        lidar_scan  = ObservationTermCfg(func=obs_lidar_scan)  # (N, lidar_dim)

    policy: PolicyCfg = PolicyCfg()