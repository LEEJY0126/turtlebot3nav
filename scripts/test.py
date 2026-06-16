# test.py
# Location: source/workspace/turtlebot3nav/scripts/test.py

import argparse
import os
import sys

# ── Path setup ─────────────────────────────────────────────
WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Turtlebot3 v5 Test")
parser.add_argument("--num_envs", type=int, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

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

# ── Imports after AppLauncher ──────────────────────────────
import torch
import math
import importlib.util as _ilu

def _load_module(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_mod = _load_module("cfg_loader", os.path.join(WORKSPACE, "turtlebot3nav", "cfg_loader.py"))
C = _mod.C

import turtlebot3nav
from turtlebot3nav.env.environment import Turtlebot3Env, Turtlebot3EnvCfg


# ── Environment factory ────────────────────────────────────

def make_env(num_envs_override: int | None = None) -> Turtlebot3Env:
    env_cfg = Turtlebot3EnvCfg()

    if num_envs_override is not None:
        env_cfg.scene.num_envs = num_envs_override
    elif args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    device = getattr(args_cli, "device", None) or "cuda:0"
    env_cfg.sim.device = device

    env = Turtlebot3Env(cfg=env_cfg)
    print(
        f"[CFG] num_envs={env.num_envs} | "
        f"max_linear_speed={env.cfg.max_linear_speed} | "
        f"max_angular_speed={env.cfg.max_angular_speed}"
    )
    return env


# ── Helpers ────────────────────────────────────────────────

def _robot_local(env, i=0):
    """Return robot (x, y) in environment-local coordinates."""
    robot_w = env.scene["turtlebot3_burger"].data.root_pos_w[i]
    rx = (robot_w[0] - env.scene.env_origins[i, 0]).item()
    ry = (robot_w[1] - env.scene.env_origins[i, 1]).item()
    return rx, ry

def _lidar_distances(env, i=0):
    """Return clamped LiDAR distances for environment i."""
    sensor_pos = env.scene["turtlebot3_burger"].data.root_pos_w[i] + \
                 torch.tensor([0.0, 0.0, 0.191], device=env.device)
    hits = env.scene["lidar_cfg"].data.ray_hits_w[i]
    dist = torch.norm(hits - sensor_pos.unsqueeze(0), dim=-1)
    return torch.clamp(dist, max=env.cfg.max_lidar_range)


# ══════════════════════════════════════════════════════════════════════════════
# Test functions
# ══════════════════════════════════════════════════════════════════════════════

def test_goal():
    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()

    print("=== Testing Goal Position ===")
    print(f"[INIT] goal_local : {env.goal_pos[0].tolist()}")
    print(f"[INIT] goal_world : {(env.goal_pos[0] + env.scene.env_origins[0, :2]).tolist()}")
    print("-" * 60)

    episode = 0
    while simulation_app.is_running():
        actions = torch.tensor([[0.5, 0.0]], device=env.device)
        obs, rewards, terminations, truncations, info = env.step(actions)

        rx, ry  = _robot_local(env)
        gx, gy  = env.goal_pos[0].tolist()
        dist    = ((rx - gx)**2 + (ry - gy)**2) ** 0.5

        policy_obs = obs["policy"]
        dx = policy_obs[0, -1, 0].item() * env.cfg.max_position
        dy = policy_obs[0, -1, 1].item() * env.cfg.max_position

        print(
            f"robot=({rx:.2f},{ry:.2f}) | "
            f"goal=({gx:.2f},{gy:.2f}) | "
            f"dx={dx:.3f} dy={dy:.3f} | "
            f"dist={dist:.3f}m | "
            f"reward={rewards[0].item():.3f}",
            end="\r"
        )

        if terminations[0] or truncations[0]:
            episode += 1
            obs, info = env.reset()
            print(f"\n[EPISODE {episode}] new goal: ({env.goal_pos[0, 0]:.2f}, {env.goal_pos[0, 1]:.2f})")

    env.close()
    simulation_app.close()


def test_lidar():
    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()

    lidar_dim = C.lidar.lidar_dim
    q1 = lidar_dim // 4

    print(f"=== Testing Lidar (dim={lidar_dim}) ===")
    while simulation_app.is_running():
        actions = torch.tensor([[0.0, 0.0]], device=env.device)
        obs, rewards, terminations, truncations, info = env.step(actions)

        distances = _lidar_distances(env)
        print(
            f"F:{distances[0]:.3f}m | L:{distances[q1]:.3f}m | "
            f"B:{distances[q1*2]:.3f}m | R:{distances[q1*3]:.3f}m",
            end="\r"
        )

    env.close()
    simulation_app.close()


def test_velocity():
    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()

    print("=== Testing Velocity ===")
    while simulation_app.is_running():
        actions = torch.tensor([[0.99, 0.0]], device=env.device)
        obs, rewards, terminations, truncations, info = env.step(actions)

        root_vel = env.scene["turtlebot3_burger"].data.root_vel_w[0]
        lin_vel  = torch.norm(root_vel[:3])
        ang_vel  = root_vel[5]
        print(f"Action: {actions[0].tolist()} | LinVel: {lin_vel:.3f} | AngVel Z: {ang_vel:.3f}", end="\r")

    env.close()
    simulation_app.close()


def test_contact():
    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()

    force_threshold = C.reward.collision_force_threshold
    print("=== Testing Contact Sensor ===")
    print(f"[CFG] force_threshold: {force_threshold}N")
    print("-" * 60)

    while simulation_app.is_running():
        actions = torch.tensor([[0.5, 0.0]], device=env.device)
        obs, rewards, terminations, truncations, info = env.step(actions)

        net_forces = env.scene["contact_sensor"].data.net_forces_w
        force_norm = torch.norm(net_forces, dim=-1)
        in_contact = (force_norm > force_threshold).any(dim=-1)

        rx, ry = _robot_local(env)
        print(
            f"pos=({rx:.2f},{ry:.2f}) | "
            f"force={force_norm[0, 0].item():.3f}N | "
            f"in_contact={in_contact[0].item()} | "
            f"reward={rewards[0].item():.3f}",
            end="\r"
        )

        if in_contact[0]:
            print(f"\n💥 CONTACT DETECTED! force={force_norm[0, 0].item():.3f}N")

        if terminations[0] or truncations[0]:
            reason = "SUCCESS ✅" if not in_contact[0] else "COLLISION 💥"
            print(f"\n[RESET] {reason}")
            obs, info = env.reset()

    env.close()
    simulation_app.close()


def test_obs2():
    env = make_env(num_envs_override=2)
    simulation_app.update()

    print("=== Observation History Test (dx/dy) ===")
    while simulation_app.is_running():
        obs, info = env.reset()
        while simulation_app.is_running():
            actions = torch.tensor(
                [[0.5, 0.0]] * env.num_envs,
                device=env.device, dtype=torch.float32
            )
            obs, rewards, terminated, truncated, info = env.step(actions)

            policy_obs = obs["policy"]
            print("\033[2J\033[H", end="")
            print("=== ENV 0 HISTORY ===")
            print(f"dx      : {[round(v.item(), 4) for v in policy_obs[0, :, 0]]}")
            print(f"dy      : {[round(v.item(), 4) for v in policy_obs[0, :, 1]]}")
            print(f"Lin Vel : {[round(v.item(), 4) for v in policy_obs[0, :, 2]]}")
            print(f"Ang Vel : {[round(v.item(), 4) for v in policy_obs[0, :, 3]]}")
            print("-" * 60)

            if terminated.any() or truncated.any():
                break

    env.close()


def test_keyboard():
    """Manual robot control via keyboard."""
    from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg

    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()

    keyboard_cfg = Se2KeyboardCfg(
        v_x_sensitivity     = env.cfg.max_linear_speed,
        v_y_sensitivity     = 0.0,
        omega_z_sensitivity = env.cfg.max_angular_speed,
        sim_device          = env.device,
    )
    keyboard = Se2Keyboard(cfg=keyboard_cfg)
    print("=== Keyboard Control ===")
    print(keyboard)
    print("-" * 60)

    episode          = 0
    prev_goal_target = env.goal_target[0].item()
    lidar_dim        = C.lidar.lidar_dim
    q1               = lidar_dim // 4

    while simulation_app.is_running():
        cmd    = keyboard.advance()
        v      = cmd[0].item()
        w      = cmd[2].item()
        v_norm = v / env.cfg.max_linear_speed  if env.cfg.max_linear_speed  != 0 else 0.0
        w_norm = w / env.cfg.max_angular_speed if env.cfg.max_angular_speed != 0 else 0.0

        actions = torch.tensor([[v_norm, w_norm]], device=env.device)
        obs, rewards, terminations, truncations, info = env.step(actions)

        rx, ry  = _robot_local(env)
        gx, gy  = env.goal_pos[0].tolist()
        dist    = ((rx - gx)**2 + (ry - gy)**2) ** 0.5

        net_forces = env.scene["contact_sensor"].data.net_forces_w[..., :2]
        force      = torch.norm(net_forces, dim=-1)[0, 0].item()

        distances        = _lidar_distances(env)
        curr_goal_target = env.goal_target[0].item()

        if curr_goal_target != prev_goal_target:
            label = "TARGET 🎯" if curr_goal_target == 0 else "DECOY 🪤"
            print(
                f"\n[GOAL SWITCH] → {label} | "
                f"new_goal=({gx:.2f},{gy:.2f})"
            )
            prev_goal_target = curr_goal_target

        goal_label = "TARGET" if curr_goal_target == 0 else "DECOY "
        print(
            f"[{goal_label}] "
            f"robot=({rx:.2f},{ry:.2f}) | "
            f"goal=({gx:.2f},{gy:.2f}) | "
            f"dist={dist:.3f}m | "
            f"cmd=v:{v:.2f} w:{w:.2f} | "
            f"force={force:.2f}N | "
            f"reward={rewards[0].item():.3f} | "
            f"lidar F:{distances[0]:.2f} L:{distances[q1]:.2f} "
            f"B:{distances[q1*2]:.2f} R:{distances[q1*3]:.2f} | "
            f"switch_in={env.goal_switch_timer[0].item():3d}steps",
            end="\r"
        )

        # ── Observation slicing ───────────────────────────
        policy_obs = obs["policy"]   # (1, H, obs_dim) or (1, H*obs_dim)
        if policy_obs.dim() == 3:
            last = policy_obs[0, -1]
        else:
            H    = env.cfg.observations.policy.history_length
            last = policy_obs[0].view(H, -1)[-1]

        o_dx      = last[0].item() * env.cfg.max_position
        o_dy      = last[1].item() * env.cfg.max_position
        o_linvel  = last[2].item() * env.cfg.max_linear_speed
        o_angvel  = last[3].item() * env.cfg.max_angular_speed
        o_dirx    = last[4].item()
        o_diry    = last[5].item()
        o_dirz    = last[6].item()
        lidar_obs = last[7:]
        lidar_m   = lidar_obs * env.cfg.max_lidar_range
        o_lF = lidar_m[0].item()
        o_lL = lidar_m[q1].item()
        o_lB = lidar_m[q1 * 2].item()
        o_lR = lidar_m[q1 * 3].item()

        # ── Corridor rotation angle (levels 7–9) ──────────
        uw = env.unwrapped
        lv = getattr(uw, 'curriculum_level', 0)
        angle_rad = uw._corridor_angle[0].item() if (lv in [7, 8, 9] and hasattr(uw, '_corridor_angle')) else 0.0
        angle_deg = math.degrees(angle_rad)

        # Raw dx/dy in world coordinates (before rotation)
        pos_x_local = (uw.scene["turtlebot3_burger"].data.root_pos_w[0, 0]
                       - uw.scene.env_origins[0, 0]).item()
        pos_y_local = (uw.scene["turtlebot3_burger"].data.root_pos_w[0, 1]
                       - uw.scene.env_origins[0, 1]).item()
        raw_dx = uw.fixed_goal_pos[0, 0].item() - pos_x_local
        raw_dy = uw.fixed_goal_pos[0, 1].item() - pos_y_local

        print(
            f"\n[OBS] "
            f"dx={o_dx:+.3f}m  dy={o_dy:+.3f}m  "
            f"(raw dx={raw_dx:+.3f}  dy={raw_dy:+.3f}) | "
            f"dir_x={o_dirx:+.3f}  dir_y={o_diry:+.3f}  dir_z={o_dirz:+.3f} | "
            f"lidar(obs) F={o_lF:.3f}  L={o_lL:.3f}  B={o_lB:.3f}  R={o_lR:.3f}"
        )
        if lv in [7, 8, 9]:
            print(
                f"[COR] corridor_angle={angle_deg:+.1f}° ({angle_rad:.3f} rad)"
            )

        # ── Per-term reward breakdown ──────────────────────
        rew_terms = {}
        for name, cfg in zip(
            uw.reward_manager._term_names,
            uw.reward_manager._term_cfgs,
        ):
            raw_key = f"_rew_{name}"
            if raw_key in uw.extras:
                rew_terms[name] = uw.extras[raw_key][0].item()
            else:
                try:
                    val = cfg.func(uw, **cfg.params)[0].item() * cfg.weight
                    rew_terms[name] = val
                except Exception:
                    rew_terms[name] = float('nan')

        rew_str = " | ".join(f"{k}={v:+.3f}" for k, v in rew_terms.items())
        print(f"[REW] total={rewards[0].item():+.3f} | {rew_str}")

        if terminations[0] or truncations[0]:
            episode += 1
            prev_goal_target = 0
            obs, info = env.reset()
            rx, ry = _robot_local(env)
            gx, gy = env.goal_pos[0].tolist()
            init_dist = ((rx - gx)**2 + (ry - gy)**2) ** 0.5
            new_angle_rad = uw._corridor_angle[0].item() if (lv in [7, 8, 9] and hasattr(uw, '_corridor_angle')) else 0.0
            new_angle_deg = math.degrees(new_angle_rad)
            print(
                f"\n[EP {episode}] Reset | "
                f"robot=({rx:.2f},{ry:.2f}) | "
                f"goal=({gx:.2f},{gy:.2f}) | "
                f"init_dist={init_dist:.3f}m"
                + (f" | corridor_angle={new_angle_deg:+.1f}°" if lv in [7, 8, 9] else "")
            )

    keyboard.__del__()
    env.close()
    simulation_app.close()


def test_cylinder_radius():
    import omni.usd
    from pxr import UsdGeom

    env = make_env(num_envs_override=1)
    simulation_app.update()
    obs, info = env.reset()
    stage = omni.usd.get_context().get_stage()

    def inspect_cylinder(env_id: int, label: str = ""):
        """Print cylinder prim info for the given environment."""
        print(f"\n{'='*60}")
        if label:
            print(f"  {label}")
        print(f"  env_id={env_id} | target_radius={env.target_radius[env_id].item():.4f}m")

        for cyl_name in ["TargetCylinder1", "TargetCylinder2"]:
            prim_path = f"/World/envs/env_{env_id}/{cyl_name}"
            prim = stage.GetPrimAtPath(prim_path)
            print(f"\n  [{cyl_name}]")
            if not prim.IsValid():
                print(f"    ❌ prim NOT FOUND")
                continue
            print(f"    ✅ type={prim.GetTypeName()}")
            def walk(p, depth=1):
                indent = "  " * (depth + 2)
                for child in p.GetAllChildren():
                    print(f"{indent}child: {child.GetName()!r:25s} type={child.GetTypeName()!r}")
                    if child.GetTypeName() == "Cylinder":
                        r = UsdGeom.Cylinder(child).GetRadiusAttr().Get()
                        h = UsdGeom.Cylinder(child).GetHeightAttr().Get()
                        print(f"{indent}       → radius={r}  height={h}")
                    walk(child, depth + 1)
            walk(prim)
        print(f"{'='*60}")

    inspect_cylinder(0, label="[RESET 1] Initial state")
    env._reset_idx(torch.arange(env.num_envs, device=env.device))
    simulation_app.update()
    inspect_cylinder(0, label="[RESET 2] After reset")

    episode = 0
    while simulation_app.is_running():
        actions = torch.zeros((env.num_envs, 2), device=env.device)
        obs, rewards, terminated, truncated, info = env.step(actions)

        r  = env.target_radius[0].item()
        tx, ty = env.target_pos[0].tolist()
        rx, ry = _robot_local(env)
        dist = ((rx - tx)**2 + (ry - ty)**2) ** 0.5

        print(
            f"radius={r:.3f}m | target=({tx:.2f},{ty:.2f}) | "
            f"robot=({rx:.2f},{ry:.2f}) | dist={dist:.3f}m",
            end="\r"
        )

        if terminated[0] or truncated[0]:
            episode += 1
            inspect_cylinder(0, label=f"[RESET {episode+2}] After episode")

    env.close()
    simulation_app.close()


def test_episode_debug():
    env = make_env(num_envs_override=4)
    simulation_app.update()
    obs, info = env.reset()

    uw = env.unwrapped
    print(f"\n[DEBUG] max_episode_length : {uw.max_episode_length}")
    print(f"[DEBUG] episode_length_s   : {uw.cfg.episode_length_s}")
    print(f"[DEBUG] sim.dt             : {uw.cfg.sim.dt}")
    print(f"[DEBUG] decimation         : {uw.cfg.decimation}")
    print(f"[DEBUG] step_dt            : {uw.cfg.sim.dt * uw.cfg.decimation:.4f}s")
    print(f"[DEBUG] score_fail         : {uw.cfg.score_fail}")
    print(f"[DEBUG] curriculum_level   : {uw.curriculum_level}")
    print(f"[DEBUG] reached_goal_threshold : {C.termination.reached_goal_threshold}m")
    print("-" * 60)

    episode_count = 0
    for step in range(int(uw.max_episode_length) * 3):
        actions = torch.zeros((env.num_envs, 2), device=env.device)
        obs, rewards, terminated, truncated, info = env.step(actions)
        done = terminated | truncated

        if done.any():
            episode_count += 1
            for i in done.nonzero().squeeze(-1).tolist():
                cum_r = uw.episode_cumulative_reward[i].item()
                print(
                    f"[EP {episode_count}] env={i} | step={step} | "
                    f"terminated={terminated[i].item()} | "
                    f"truncated={truncated[i].item()} | "
                    f"episode_length_buf={uw.episode_length_buf[i].item()} | "
                    f"cumulative_reward={cum_r:.4f} | "
                    f"reward={rewards[i].item():.4f}"
                )

        if episode_count >= 5:
            break

    if episode_count == 0:
        print(f"[ERROR] No episodes ended in {uw.max_episode_length * 3} steps!")
        print(f"[DEBUG] episode_length_buf: {uw.episode_length_buf.tolist()}")

    env.close()
    simulation_app.close()


# ── Entry point ────────────────────────────────────────────

if __name__ == "__main__":
    test_keyboard()