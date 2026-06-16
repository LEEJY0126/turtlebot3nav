# environment.py
# Location: source/workspace/turtlebot3nav/env/environment.py

import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from .scene import Turtlebot3SceneCfg
from manager.observation import ObservationsCfg
from manager.action import ActionManagerCfg
from manager.reward import RewardManagerCfg
from manager.termination import TerminationManagerCfg
from manager.curriculum import CurriculumManagerCfg
from isaaclab.utils import configclass
from isaaclab.sim import SimulationCfg
from turtlebot3nav.cfg_loader import C

import torch
import torch.nn.functional as F
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg


# ── Constants ──────────────────────────────────────────────

SPAWN_POINTS = torch.tensor([
    [-2.0,  2.0],
    [ 2.0,  2.0],
    [-2.0, -2.0],
    [ 2.0, -2.0],
], dtype=torch.float32)

FIXED_ROBOT_POS  = torch.tensor([-2.0, -2.0], dtype=torch.float32)
FIXED_GOAL_POS   = torch.tensor([ 2.0,  2.0], dtype=torch.float32)  # fixed goal for levels 1, 2, 3

TARGET_DIR_MIN_STEPS:  int = 60
TARGET_DIR_MAX_STEPS:  int = 180

GOAL_SWITCH_MIN_STEPS: int = 1500
GOAL_SWITCH_MAX_STEPS: int = 2000

LEG_OFFSET:           float = 0.2
CYLINDER_BASE_RADIUS: float = 0.1
CYLINDER_RADIUS_MIN:  float = 0.08
CYLINDER_RADIUS_MAX:  float = 0.12

HIDDEN_Z: float = -10.0

# Level 7 corridor config
# Corridor dimensions — yaml: corridor.half_len / half_w / offset / zone_len
_corridor_cfg = getattr(C, 'corridor', None)
CORRIDOR_HALF_LEN:  float = float(getattr(_corridor_cfg, 'half_len',  5.0)) if _corridor_cfg else 5.0  # half-length of corridor (total 10m)
CORRIDOR_HALF_W:    float = float(getattr(_corridor_cfg, 'half_w',    3.0)) if _corridor_cfg else 3.0  # half-width of corridor (yaml: corridor.half_w)
CORRIDOR_OFFSET:    float = float(getattr(_corridor_cfg, 'offset',    1.0)) if _corridor_cfg else 1.0  # minimum margin between spawn/goal and wall/end
CORRIDOR_ZONE_LEN:  float = float(getattr(_corridor_cfg, 'zone_len',  1.0)) if _corridor_cfg else 1.0  # length of spawn/goal zone
DCYL_ROBOT_X_GOAL:  float = 3.0    # robot x threshold to activate goal→spawn decoy
DCYL_ROBOT_X_SPAWN: float = -3.0   # robot x threshold to activate spawn→goal decoy
# yaml: corridor.decoy_speed_goal / decoy_speed_spawn / decoy_timer_min / decoy_timer_max
DCYL_SPEED_GOAL:    float = float(getattr(_corridor_cfg, 'decoy_speed_goal',  0.2)) if _corridor_cfg else 0.2  # speed for goal→spawn direction
DCYL_SPEED_SPAWN:   float = float(getattr(_corridor_cfg, 'decoy_speed_spawn', 0.6)) if _corridor_cfg else 0.6  # speed for spawn→goal direction
DCYL_TIMER_MIN:     float = float(getattr(_corridor_cfg, 'decoy_timer_min',   0.5)) if _corridor_cfg else 0.5  # minimum spawn timer (seconds)
DCYL_TIMER_MAX:     float = float(getattr(_corridor_cfg, 'decoy_timer_max',   1.0)) if _corridor_cfg else 1.0  # maximum spawn timer (seconds)

# Level 8 corridor cube config
CCUBE_Y_LEFT:  float =  CORRIDOR_HALF_W / 2   # left cube y center (half of corridor half-width)
CCUBE_Y_RIGHT: float = -CORRIDOR_HALF_W / 2   # right cube y center
CCUBE_MIN_GAP: float = float(getattr(_corridor_cfg, 'cube_min_gap', 0.5)) if _corridor_cfg else 0.5  # minimum x distance between cubes (yaml: corridor.cube_min_gap)
CCUBE_SPAWN_OFFSET: float = float(getattr(_corridor_cfg, 'cube_spawn_offset', 1.5)) if _corridor_cfg else 1.5  # extra gap from spawn zone end to first cube
MAP_HALF:          float = 3.0
OBS_CYL_RADIUS:    float = 0.15
OBS_CYL_AMPLITUDE: float = (MAP_HALF * 2 - OBS_CYL_RADIUS) / 2


# ── Environment Config ─────────────────────────────────────
# Values are injected directly from config.yaml via C.
# All values are finalized on instantiation — no apply functions needed.

@configclass
class Turtlebot3EnvCfg(ManagerBasedRLEnvCfg):
    decimation = 2
    sim        = SimulationCfg(dt=0.02)

    # yaml: scene.num_envs, scene.env_spacing
    scene = Turtlebot3SceneCfg(
        num_envs    = C.scene.num_envs,
        env_spacing = C.scene.env_spacing,
    )

    observations = ObservationsCfg()
    actions      = ActionManagerCfg()
    rewards      = RewardManagerCfg()
    terminations = TerminationManagerCfg()
    curriculum   = CurriculumManagerCfg()
    commands     = None

    # yaml: env
    episode_length_s: float = C.env.episode_length_s
    max_position:     float = C.env.max_position
    max_lidar_range:  float = C.env.max_lidar_range

    # yaml: action  (referenced in observation functions as env.cfg.max_*_speed)
    max_linear_speed:  float = C.action.max_linear_speed
    max_angular_speed: float = C.action.max_angular_speed

    # yaml: decoy
    decoy_min_dist_to_target: float = C.decoy.min_dist_to_target

    # yaml: curriculum
    initial_curriculum_level: int   = C.curriculum.initial_level
    score_fail:               float = C.curriculum.score_fail


# ── Environment ────────────────────────────────────────────

class Turtlebot3Env(ManagerBasedRLEnv):
    """TurtleBot3 navigation environment with 9-level curriculum.

    Curriculum levels:
        0 : fixed goal position (no cylinder)
        1 : random goal position (no cylinder)
        2 : level 1 + obstacle_cube
        3 : level 2 + target_cylinder (stationary)
        4 : level 3 + target_cylinder (moving)
        5 : level 4 + obstacle_cylinder (sine wave)
        6 : level 5 + dynamic cube spawn (no decoy_cylinder)
        7 : corridor navigation with random rotation
        8 : level 7 + zigzag corridor cubes
        9 : level 8 + moving decoy cylinder
    """

    def __init__(self, cfg: Turtlebot3EnvCfg, **kwargs):
        super().__init__(cfg, **kwargs)

        self.scan    = torch.zeros((self.num_envs, 360), device=self.device)
        self.prev_dy = torch.zeros(self.num_envs, device=self.device)
        self.y       = torch.zeros(self.num_envs, device=self.device)

        self.spawn_points   = SPAWN_POINTS.to(self.device)
        self.goal_pos       = torch.zeros((self.num_envs, 2), device=self.device)
        self.fixed_goal_pos = torch.zeros((self.num_envs, 2), device=self.device)  # fixed at episode start
        self.decoy_min_dist = self.cfg.decoy_min_dist_to_target

        self.episode_cumulative_reward = torch.zeros(self.num_envs, device=self.device)
        self._new_episode_results:    list[int] = []
        self._new_episode_collisions: list[int] = []   # per-episode collision flag
        self._new_episode_timeouts:   list[int] = []   # per-episode timeout flag

        self.goal_target       = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_switch_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.target_pos       = torch.zeros((self.num_envs, 2), device=self.device)
        self.target_vel       = torch.zeros((self.num_envs, 2), device=self.device)
        self.target_dir_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.decoy_pos       = torch.zeros((self.num_envs, 3, 2), device=self.device)  # 3 decoys
        self.decoy_vel       = torch.zeros((self.num_envs, 3, 2), device=self.device)
        self.decoy_dir_timer = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.obs_cube_pos          = torch.zeros((self.num_envs, 3, 2), device=self.device)
        self.obs_cube_hidden        = torch.zeros((self.num_envs, 3), dtype=torch.bool, device=self.device)
        self.obs_cube_trigger_dist  = torch.ones((self.num_envs, 3), device=self.device) * 1.2

        # Level 9 decoy control buffers
        self._dcyl_active     = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._dcyl_mode       = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)  # 0=idle, 1=goal→spawn, 2=spawn→goal
        self._dcyl_timer      = torch.zeros(self.num_envs, device=self.device)  # seconds until next spawn

        self.obs_cyl_base      = torch.zeros((self.num_envs, 2), device=self.device)
        self.obs_cyl_amplitude = torch.zeros(self.num_envs, device=self.device)
        self.obs_cyl_frequency = torch.zeros(self.num_envs, device=self.device)
        self.obs_cyl_phase     = torch.zeros(self.num_envs, device=self.device)
        self.obs_cyl_axis      = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.curriculum_level: int = self.cfg.initial_curriculum_level
        # Apply reward weights immediately for the initial level
        self._pending_reward_weight_update = True
        # Curriculum replay ratio — yaml: curriculum.replay_ratio (default 0.2)
        self._replay_ratio = float(getattr(C.curriculum, 'replay_ratio', 0.2))
        # Per-episode corridor rotation angle (randomized each episode, levels 7–9)
        self._corridor_angle = torch.zeros(self.num_envs, device=self.device)  # (N,) radians
        self._new_replay_results: list[int] = []   # success flag for replay episodes
        self._replay_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # replay env mask

        all_envs = torch.arange(self.num_envs, device=self.device)
        self._randomize_target(all_envs)
        self._randomize_obs_cube(all_envs)
        self._apply_curriculum(all_envs)
        self._randomize_robot_spawn(all_envs)

    def _update_log_std_clamp(self):
        """Sync log_std clamp bounds from yaml to all registered models."""
        from turtlebot3nav.cfg_loader import C
        std_min = float(getattr(C.algorithm, 'log_std_min', -4.0))
        std_max = float(getattr(C.algorithm, 'log_std_max', -1.0))
        for model in getattr(self, '_registered_models', []):
            if hasattr(model, '_log_std_min'):
                model._log_std_min = std_min
                model._log_std_max = std_max
        print(f"[Curriculum] log_std clamp updated: [{std_min}, {std_max}]")

    def _apply_reward_weights(self):
        """Apply per-level reward weights and proximity threshold from yaml."""
        from turtlebot3nav.cfg_loader import C
        lv     = self.curriculum_level
        lv_key = f"level{max(1, min(lv, 9))}"
        if not hasattr(self, 'reward_manager'):
            print(f"[DEBUG] _apply_reward_weights: reward_manager not found (lv={lv})")
            return
        lv_cfg = getattr(C.reward, lv_key)
        weight_map = {
            "motion":               lv_cfg.motion_weight,
            "heading":              lv_cfg.heading_weight,
            "success_bonus":        lv_cfg.success_bonus_weight,
            "collision":            lv_cfg.collision_weight,
            "alive_penalty":        lv_cfg.alive_penalty_weight,
            "angular_acceleration": lv_cfg.angular_acceleration_weight,
            "angular_velocity":     getattr(lv_cfg, "angular_velocity_weight", 0.0),
            "min_lidar":            getattr(lv_cfg, "min_lidar_weight", 0.0),
            "collision_avoidance":  getattr(lv_cfg, "collision_avoidance_weight", 0.0),
            "timeout":              getattr(lv_cfg, "timeout_weight", 0.0),
            "decoy_perpendicular":  getattr(lv_cfg, "decoy_perpendicular_weight", 0.0),
        }
        applied = {}
        for name, cfg in zip(
            self.reward_manager._term_names,
            self.reward_manager._term_cfgs,
        ):
            if name in weight_map:
                cfg.weight = weight_map[name]
                applied[name] = cfg.weight
            if name == "alive_penalty":
                cfg.params["threshold"] = lv_cfg.proximity_threshold
        missing = [n for n in self.reward_manager._term_names if n not in weight_map]
        print(f"[Curriculum] reward weights applied (level={lv}) → {applied}")
        if missing:
            print(f"[Curriculum][WARN] terms not in weight_map: {missing}")
        self._update_log_std_clamp()

    def set_curriculum_level(self, level: int):
        """Set the curriculum level and reset all environments."""
        level = max(1, min(9, level))
        if level != self.curriculum_level:
            self.curriculum_level = level
            self._apply_reward_weights()
            all_envs = torch.arange(self.num_envs, device=self.device)
            self._apply_curriculum(all_envs)
            if hasattr(self, '_replay_envs') and self._replay_envs.any():
                replay_e = self._replay_envs.nonzero(as_tuple=False).squeeze(-1)
                self._hide_decoy(replay_e)
            print(f"[Curriculum] Level → {level}")

            if hasattr(self, '_runner') and self._runner is not None:
                log_dir = getattr(self, '_runner_log_dir', None)
                if log_dir:
                    save_path = os.path.join(log_dir, f"model_level{level}.pt")
                    self._runner.save(save_path)
                    print(f"[Curriculum] Saved → {save_path}")

            self._apply_reward_weights()
            all_envs = torch.arange(self.num_envs, device=self.device)
            self._reset_idx(all_envs)
            print(f"[Curriculum] Force-reset all {self.num_envs} envs")

    def _apply_curriculum(self, env_ids: torch.Tensor):
        """Show/hide scene objects according to the current curriculum level."""
        lv = self.curriculum_level
        if lv in [4, 5, 6]:
            self._show_obs_cube(env_ids)
        else:
            self._hide_obs_cube(env_ids)
        self._hide_pair(env_ids, "target_cylinder_1", "target_cylinder_2")
        self._hide_obs_cylinder(env_ids)
        if lv >= 7:
            self._show_corridor(env_ids)
        else:
            self._hide_corridor(env_ids)
        if lv == 8:
            self._show_corridor_cubes(env_ids)
        else:
            self._hide_corridor_cubes(env_ids)
        if lv == 9:
            self._show_decoy(env_ids)
        else:
            self._hide_decoy(env_ids)

    def _new_timer(self, n):
        """Sample a random direction timer for n environments."""
        return torch.randint(TARGET_DIR_MIN_STEPS, TARGET_DIR_MAX_STEPS + 1, (n,), device=self.device)

    def _new_switch_timer(self, n):
        """Sample a random goal-switch timer for n environments."""
        return torch.randint(GOAL_SWITCH_MIN_STEPS, GOAL_SWITCH_MAX_STEPS + 1, (n,), device=self.device)

    def _random_vel(self, n):
        """Sample random 2D velocities for n entities."""
        angles = torch.rand(n, device=self.device) * 2 * torch.pi
        speeds = torch.rand(n, device=self.device) * 0.25
        return torch.stack([speeds * torch.cos(angles), speeds * torch.sin(angles)], dim=-1)

    def _cylinder_positions(self, center, vel):
        """Compute left/right cylinder positions offset perpendicular to velocity."""
        speed = torch.norm(vel, dim=-1, keepdim=True).clamp(min=1e-6)
        fwd   = vel / speed
        perp  = torch.stack([-fwd[:, 1], fwd[:, 0]], dim=-1)
        return center + perp * LEG_OFFSET, center - perp * LEG_OFFSET

    def _write_pair_to_sim(self, env_ids, pos1, pos2, key1, key2):
        """Write a pair of objects to sim for the given env_ids."""
        origins = self.scene.env_origins[env_ids]
        for pos, key in [(pos1, key1), (pos2, key2)]:
            state = self.scene[key].data.root_state_w[env_ids].clone()
            state[:, 0] = origins[:, 0] + pos[:, 0]
            state[:, 1] = origins[:, 1] + pos[:, 1]
            state[:, 2] = 0.75
            state[:, 3] = 1.0
            state[:, 4:7] = 0.0
            state[:, 7:] = 0.0
            self.scene[key].write_root_state_to_sim(state, env_ids=env_ids)

    def _write_pair_all(self, center, vel, key1, key2):
        """Write a cylinder pair to sim for all environments."""
        origins = self.scene.env_origins
        pos1, pos2 = self._cylinder_positions(center, vel)
        for pos, key in [(pos1, key1), (pos2, key2)]:
            state = self.scene[key].data.root_state_w.clone()
            state[:, 0] = origins[:, 0] + pos[:, 0]
            state[:, 1] = origins[:, 1] + pos[:, 1]
            state[:, 2] = 0.75
            state[:, 7:] = 0.0
            self.scene[key].write_root_state_to_sim(state)

    def _write_single_to_sim(self, env_ids, xy, key, z=0.75):
        """Write a single object position to sim for the given env_ids."""
        origins = self.scene.env_origins[env_ids]
        state = self.scene[key].data.root_state_w[env_ids].clone()
        state[:, 0] = origins[:, 0] + xy[:, 0]
        state[:, 1] = origins[:, 1] + xy[:, 1]
        state[:, 2] = z
        state[:, 3] = 1.0
        state[:, 4:7] = 0.0
        state[:, 7:] = 0.0
        self.scene[key].write_root_state_to_sim(state, env_ids=env_ids)

    def _hide_single(self, env_ids, key):
        """Teleport a single object underground to hide it."""
        state = self.scene[key].data.root_state_w[env_ids].clone()
        state[:, 2] = HIDDEN_Z
        state[:, 7:] = 0.0
        self.scene[key].write_root_state_to_sim(state, env_ids=env_ids)

    def _hide_pair(self, env_ids, key1, key2):
        """Hide a pair of objects by teleporting them underground."""
        for key in [key1, key2]:
            self._hide_single(env_ids, key)

    def _random_pos_avoiding(self, n, avoid_positions=None, min_dist_spawn=0.8, min_dist_other=1.0):
        """Sample n random 2D positions while avoiding spawn points and given positions."""
        xy = (torch.rand(n, 2, device=self.device) * 4.0) - 2.0
        for _ in range(20):
            bad = torch.zeros(n, dtype=torch.bool, device=self.device)
            sp  = self.spawn_points.unsqueeze(0)
            bad |= (torch.norm(xy.unsqueeze(1) - sp, dim=-1) < min_dist_spawn).any(dim=-1)
            if avoid_positions:
                for avoid in avoid_positions:
                    if avoid.dim() == 1:
                        av = avoid.unsqueeze(0).expand(n, -1)
                    elif avoid.shape[0] == n:
                        av = avoid.reshape(n, 2)
                    else:
                        av = avoid.expand(n, 2)
                    bad |= torch.norm(xy - av, dim=-1) < min_dist_other
            if not bad.any():
                break
            xy[bad] = (torch.rand(bad.sum(), 2, device=self.device) * 4.0) - 2.0
        return xy

    def _init_goal(self, env_ids):
        """Initialize goal positions for the given env_ids based on curriculum level."""
        n  = len(env_ids)
        lv = self.curriculum_level
        self.goal_target[env_ids]       = 0
        self.goal_switch_timer[env_ids] = self._new_switch_timer(n)

        if lv == 1:
            self.goal_pos[env_ids] = FIXED_GOAL_POS.to(self.device).unsqueeze(0).expand(n, -1)
        elif lv in [7, 8, 9]:
            # Goal zone at the far end of corridor (θ=0 frame, then rotated)
            gx = torch.rand(n, device=self.device) * CORRIDOR_ZONE_LEN \
                 + (CORRIDOR_HALF_LEN - CORRIDOR_ZONE_LEN - CORRIDOR_OFFSET)
            gy = (torch.rand(n, device=self.device) * 2.0 - 1.0) \
                 * (CORRIDOR_HALF_W - CORRIDOR_OFFSET)
            goal_corridor = torch.stack([gx, gy], dim=-1)  # (N,2)
            self.goal_pos[env_ids] = self._rot2d(goal_corridor, self._corridor_angle[env_ids])
        elif lv >= 2:
            if lv in [3, 4, 5] and hasattr(self, '_pending_spawn_local'):
                spawn_local = self._pending_spawn_local[env_ids]
            elif lv in [3, 4, 5]:
                idx = torch.stack([torch.randperm(4, device=self.device)[:1] for _ in range(n)]).squeeze(-1)
                spawn_local = self.spawn_points[idx]
                if not hasattr(self, '_pending_spawn_local'):
                    self._pending_spawn_local = torch.zeros((self.num_envs, 2), device=self.device)
                self._pending_spawn_local[env_ids] = spawn_local
            else:
                spawn_local = FIXED_ROBOT_POS.to(self.device).unsqueeze(0).expand(n, -1)

            MIN_DIST = 3.0 if lv == 4 else 2.0
            MAP_LIMIT = 2.5
            goal = spawn_local.clone()
            unsatisfied = torch.ones(n, dtype=torch.bool, device=self.device)
            for _ in range(100):
                if not unsatisfied.any():
                    break
                nu = unsatisfied.sum()
                angles = torch.rand(nu, device=self.device) * 2 * torch.pi
                dists = torch.rand(nu, device=self.device) * 1.0 + MIN_DIST
                dx = dists * torch.cos(angles)
                dy = dists * torch.sin(angles)
                cand = spawn_local[unsatisfied] + torch.stack([dx, dy], dim=-1)
                in_map = (cand[:, 0].abs() <= MAP_LIMIT) & (cand[:, 1].abs() <= MAP_LIMIT)
                dist_ok = (cand - spawn_local[unsatisfied]).norm(dim=-1) >= MIN_DIST
                valid = in_map & dist_ok
                idxu = unsatisfied.nonzero(as_tuple=False).squeeze(-1)
                goal[idxu[valid]] = cand[valid]
                unsatisfied[idxu[valid]] = False
            self.goal_pos[env_ids] = goal
        else:
            self.goal_pos[env_ids] = self.target_pos[env_ids]

        self.fixed_goal_pos[env_ids] = self.goal_pos[env_ids].clone()

    def _update_goal_switch(self):
        """Periodically switch the active goal between target and decoy."""
        lv = self.curriculum_level
        if lv == 1:
            self.goal_pos[:] = FIXED_GOAL_POS.to(self.device)
            return
        if lv >= 2:
            return
        if lv < 6:
            self.goal_pos = self.target_pos.clone()
            return
        self.goal_switch_timer -= 1
        expired = (self.goal_switch_timer <= 0)
        if expired.any():
            expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
            n = len(expired_ids)
            self.goal_target[expired_ids] = 1 - self.goal_target[expired_ids]
            self.goal_switch_timer[expired_ids] = self._new_switch_timer(n)
            switched_to     = self.goal_target[expired_ids]
            target_switched = expired_ids[switched_to == 0]
            decoy_switched  = expired_ids[switched_to == 1]
            if len(target_switched) > 0:
                self.goal_pos[target_switched] = self.target_pos[target_switched].clone()
            if len(decoy_switched) > 0:
                self.goal_pos[decoy_switched] = self.decoy_pos[decoy_switched, 0, :].clone()

    def _randomize_robot_spawn(self, env_ids, keep_position: bool = False):
        """Randomize robot spawn pose for the given env_ids."""
        n  = len(env_ids)
        lv = self.curriculum_level
        if lv in [1, 2]:
            robot_local = FIXED_ROBOT_POS.to(self.device).unsqueeze(0).expand(n, -1)
        elif lv in [7, 8, 9]:
            if keep_position and hasattr(self, '_pending_spawn_local'):
                robot_local = self._pending_spawn_local[env_ids]
            else:
                # Sample a random corridor rotation angle for each episode
                self._corridor_angle[env_ids] = torch.rand(n, device=self.device) * 2.0 * torch.pi
                # Spawn position in corridor-local frame (θ=0), then rotate
                sx = -(torch.rand(n, device=self.device) * CORRIDOR_ZONE_LEN
                        + CORRIDOR_HALF_LEN - CORRIDOR_ZONE_LEN - CORRIDOR_OFFSET)
                sy = (torch.rand(n, device=self.device) * 2.0 - 1.0) \
                     * (CORRIDOR_HALF_W - CORRIDOR_OFFSET)
                spawn_corridor = torch.stack([sx, sy], dim=-1)  # (N,2)
                robot_local = self._rot2d(spawn_corridor, self._corridor_angle[env_ids])
                if not hasattr(self, '_pending_spawn_local'):
                    self._pending_spawn_local = torch.zeros((self.num_envs, 2), device=self.device)
                self._pending_spawn_local[env_ids] = robot_local
        elif lv in [3, 4, 5, 6]:
            if keep_position and hasattr(self, '_pending_spawn_local'):
                robot_local = self._pending_spawn_local[env_ids]
            else:
                idx = torch.stack([torch.randperm(4, device=self.device)[:1] for _ in range(n)]).squeeze(-1)
                robot_local = self.spawn_points[idx]
                if not hasattr(self, '_pending_spawn_local'):
                    self._pending_spawn_local = torch.zeros((self.num_envs, 2), device=self.device)
                self._pending_spawn_local[env_ids] = robot_local
        else:
            idx = torch.stack([torch.randperm(4, device=self.device)[:1] for _ in range(n)]).squeeze(-1)
            robot_local = self.spawn_points[idx]
        root_state = self.scene["turtlebot3_burger"].data.default_root_state[env_ids].clone()
        root_state[:, 0] = self.scene.env_origins[env_ids, 0] + robot_local[:, 0]
        root_state[:, 1] = self.scene.env_origins[env_ids, 1] + robot_local[:, 1]
        root_state[:, 2] = 0.0
        # Random yaw — applied at all levels
        yaw = torch.rand(n, device=self.device) * 2.0 * torch.pi  # (N,)
        root_state[:, 3] = torch.cos(yaw / 2.0)   # quat w
        root_state[:, 4] = 0.0                     # quat x
        root_state[:, 5] = 0.0                     # quat y
        root_state[:, 6] = torch.sin(yaw / 2.0)   # quat z
        root_state[:, 7:] = 0.0
        self.scene["turtlebot3_burger"].write_root_state_to_sim(root_state, env_ids=env_ids)
        # Apply corridor wall rotation immediately after spawning
        if lv in [7, 8, 9]:
            self._show_corridor(env_ids)
            if lv == 8:
                self._show_corridor_cubes(env_ids)

    def _randomize_target(self, env_ids):
        """Randomize target cylinder position and velocity for the given env_ids."""
        n   = len(env_ids)
        xy  = self._random_pos_avoiding(n)
        vel = self._random_vel(n)
        self.target_pos[env_ids]       = xy
        self.target_vel[env_ids]       = vel
        self.target_dir_timer[env_ids] = self._new_timer(n)
        self._hide_pair(env_ids, "target_cylinder_1", "target_cylinder_2")
        self._init_goal(env_ids)

    def _move_target(self):
        return
        if self.curriculum_level < 4:
            return
        dt, limit = self.cfg.sim.dt * self.cfg.decimation, 2.8
        self.target_dir_timer -= 1
        expired = (self.target_dir_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
        if len(expired) > 0:
            self.target_vel[expired]       = self._random_vel(len(expired))
            self.target_dir_timer[expired] = self._new_timer(len(expired))
        self.target_pos += self.target_vel * dt
        hit_x = (self.target_pos[:, 0] >  limit) | (self.target_pos[:, 0] < -limit)
        hit_y = (self.target_pos[:, 1] >  limit) | (self.target_pos[:, 1] < -limit)
        self.target_vel[hit_x, 0] *= -1
        self.target_vel[hit_y, 1] *= -1
        self.target_pos[:, 0].clamp_(-limit, limit)
        self.target_pos[:, 1].clamp_(-limit, limit)
        self._write_pair_all(self.target_pos, self.target_vel, "target_cylinder_1", "target_cylinder_2")

    def _randomize_decoy(self, env_ids):
        """Randomize decoy cylinder positions and reset timers for the given env_ids."""
        n = len(env_ids)
        # Always hide first to clear previous state
        self._hide_decoy(env_ids)
        if self.curriculum_level == 9:
            self._dcyl_active[env_ids] = False
            self._dcyl_mode[env_ids]   = 0
            self.decoy_pos[env_ids, 0] = torch.zeros(2, device=self.device)
            self.decoy_vel[env_ids, 0] = torch.zeros(2, device=self.device)
            self._dcyl_timer[env_ids] = (
                torch.rand(n, device=self.device)
                * (DCYL_TIMER_MAX - DCYL_TIMER_MIN) + DCYL_TIMER_MIN
            )
            self._hide_single(env_ids, "decoy_cylinder_1")
            return
        n_decoy = 1
        for i in range(n_decoy):
            avoid = [self.target_pos[env_ids], self.goal_pos[env_ids]]
            for j in range(i):
                avoid.append(self.decoy_pos[env_ids, j])
            xy  = self._random_pos_avoiding(n, avoid_positions=avoid, min_dist_other=self.decoy_min_dist)
            vel = self._random_vel(n)
            self.decoy_pos[env_ids, i] = xy
            self.decoy_vel[env_ids, i] = vel
        decoy_names = ["decoy_cylinder_1", "decoy_cylinder_2", "decoy_cylinder_3"]
        for i in range(n_decoy, 3):
            self.decoy_pos[env_ids, i] = torch.zeros(2, device=self.device)
            self.decoy_vel[env_ids, i] = torch.zeros(2, device=self.device)
            self._hide_single(env_ids, decoy_names[i])
        self.decoy_dir_timer[env_ids] = self._new_timer(n)

    def _setup_replay_task(self, env_ids: torch.Tensor, replay_level: int = -1):
        """Set up environments for curriculum replay to prevent catastrophic forgetting.

        Args:
            env_ids: Environment indices to configure for replay.
            replay_level: Target replay level. Defaults to yaml curriculum.replay_level
                          (or current_level - 1 if not set).
        """
        if replay_level < 0:
            replay_level = int(getattr(C.curriculum, 'replay_level', max(1, self.curriculum_level - 1)))
        if not hasattr(self, '_dbg_setup_count'):
            self._dbg_setup_count = {}
        self._dbg_setup_count[replay_level] = self._dbg_setup_count.get(replay_level, 0) + len(env_ids)
        total_calls = sum(self._dbg_setup_count.values())
        if total_calls % 50 == 0:
            print(f'[DBG setup_replay] cumulative assignments: {dict(self._dbg_setup_count)}')
        if replay_level == 8 and len(env_ids) > 0:
            if not hasattr(self, '_dbg_level8_count'):
                self._dbg_level8_count = 0
            self._dbg_level8_count += 1
            if self._dbg_level8_count <= 5:
                print(f'[DBG level8 replay] call#{self._dbg_level8_count} n={len(env_ids)} '
                      f'curriculum_level={self.curriculum_level}')
        n = len(env_ids)

        if replay_level in [7, 8, 9]:
            # Corridor replay: sample new angle and set up scene
            self._randomize_robot_spawn(env_ids)
            self._init_goal(env_ids)
            saved = self.curriculum_level
            object.__setattr__(self, 'curriculum_level', replay_level)
            self._show_corridor(env_ids)
            if replay_level == 8:
                self._randomize_corridor_cubes(env_ids)
                self._show_corridor_cubes(env_ids)
            else:
                self._hide_corridor_cubes(env_ids)
            self._hide_decoy(env_ids)
            self._dcyl_active[env_ids] = False
            self._dcyl_mode[env_ids]   = 0
            self._dcyl_timer[env_ids]  = (
                torch.rand(len(env_ids), device=self.device)
                * (DCYL_TIMER_MAX - DCYL_TIMER_MIN) + DCYL_TIMER_MIN
            )
            self._hide_obs_cube(env_ids)
            self._hide_pair(env_ids, "target_cylinder_1", "target_cylinder_2")
            self._hide_obs_cylinder(env_ids)
            if replay_level == 8 and hasattr(self, '_dbg_level8_count') and self._dbg_level8_count <= 5:
                cwall_z = self.scene['corridor_wall_left'].data.root_pos_w[env_ids[0], 2].item()
                ccube_z = self.scene['corridor_cube_1'].data.root_pos_w[env_ids[0], 2].item()
                ang_deg = self._corridor_angle[env_ids[0]].item() * 180 / 3.14159
                print(f'[DBG level8 replay] wall_z={cwall_z:.2f}(0.5=visible) '
                      f'cube_z={ccube_z:.2f}(0.25=visible) '
                      f'angle={ang_deg:.1f}deg')
            object.__setattr__(self, 'curriculum_level', saved)
            return
        else:
            # Open-map replay: random spawn from 4 spawn points
            idx = torch.stack(
                [torch.randperm(4, device=self.device)[:1] for _ in range(n)]
            ).squeeze(-1)
            spawn_local = self.spawn_points[idx]
            if not hasattr(self, '_pending_spawn_local'):
                self._pending_spawn_local = torch.zeros((self.num_envs, 2), device=self.device)
            self._pending_spawn_local[env_ids] = spawn_local
            root_state = self.scene["turtlebot3_burger"].data.default_root_state[env_ids].clone()
            root_state[:, 0] = self.scene.env_origins[env_ids, 0] + spawn_local[:, 0]
            root_state[:, 1] = self.scene.env_origins[env_ids, 1] + spawn_local[:, 1]
            root_state[:, 2] = 0.0
            yaw = torch.rand(n, device=self.device) * 2.0 * torch.pi
            root_state[:, 3] = torch.cos(yaw / 2.0)
            root_state[:, 4] = 0.0
            root_state[:, 5] = 0.0
            root_state[:, 6] = torch.sin(yaw / 2.0)
            root_state[:, 7:] = 0.0
            self.scene["turtlebot3_burger"].write_root_state_to_sim(root_state, env_ids=env_ids)

            # Goal: random position 2–3m from spawn
            MAP_LIMIT, MIN_DIST = 2.5, 2.0
            goal = spawn_local.clone()
            unsatisfied = torch.ones(n, dtype=torch.bool, device=self.device)
            for _ in range(100):
                if not unsatisfied.any():
                    break
                nu = unsatisfied.sum()
                angles = torch.rand(nu, device=self.device) * 2 * torch.pi
                dists  = torch.rand(nu, device=self.device) * 1.0 + MIN_DIST
                cand   = spawn_local[unsatisfied] + torch.stack(
                    [dists * torch.cos(angles), dists * torch.sin(angles)], dim=-1
                )
                in_map = (cand[:, 0].abs() <= MAP_LIMIT) & (cand[:, 1].abs() <= MAP_LIMIT)
                idxu   = unsatisfied.nonzero(as_tuple=False).squeeze(-1)
                goal[idxu[in_map]] = cand[in_map]
                unsatisfied[idxu[in_map]] = False
            self.goal_pos[env_ids] = goal
            self.fixed_goal_pos[env_ids] = goal.clone()

            # Scene: configure obstacles for the replay level
            saved = self.curriculum_level
            object.__setattr__(self, 'curriculum_level', replay_level)
            self._randomize_obs_cube(env_ids)
            self._hide_corridor(env_ids)
            self._hide_corridor_cubes(env_ids)
            self._hide_decoy(env_ids)
            # Reset _dcyl_active to prevent _update_corridor_decoy from writing
            self._dcyl_active[env_ids] = False
            self._dcyl_mode[env_ids]   = 0
            self._dcyl_timer[env_ids]  = (
                torch.rand(len(env_ids), device=self.device)
                * (DCYL_TIMER_MAX - DCYL_TIMER_MIN) + DCYL_TIMER_MIN
            )
            self._hide_pair(env_ids, "target_cylinder_1", "target_cylinder_2")
            self._hide_obs_cylinder(env_ids)
            self._show_obs_cube(env_ids)
            object.__setattr__(self, 'curriculum_level', saved)

    def _randomize_corridor_cubes(self, env_ids):
        """Place 3 zigzag cubes in the corridor for level 8.

        Pattern is randomly L-R-L or R-L-R.
        Minimum x gap between cubes: CCUBE_MIN_GAP.
        Spawn area is offset by CCUBE_SPAWN_OFFSET to prevent instant collision.
        """
        n = len(env_ids)
        x_min = -(CORRIDOR_HALF_LEN - CORRIDOR_ZONE_LEN - CORRIDOR_OFFSET) + CCUBE_SPAWN_OFFSET
        x_max =   CORRIDOR_HALF_LEN - CORRIDOR_ZONE_LEN - CORRIDOR_OFFSET
        total = x_max - x_min

        slack = total - 2 * CCUBE_MIN_GAP
        s = slack / 3.0
        r = torch.rand((n, 3), device=self.device)
        x1 = x_min + r[:, 0] * s
        x2 = x1 + CCUBE_MIN_GAP + r[:, 1] * s
        x3 = x2 + CCUBE_MIN_GAP + r[:, 2] * s

        # Randomly select L-R-L or R-L-R pattern per environment
        pattern = torch.rand(n, device=self.device) < 0.5  # True=L-R-L, False=R-L-R
        y1 = torch.where(pattern,
             torch.full((n,), CCUBE_Y_LEFT,  device=self.device),
             torch.full((n,), CCUBE_Y_RIGHT, device=self.device))
        y2 = torch.where(pattern,
             torch.full((n,), CCUBE_Y_RIGHT, device=self.device),
             torch.full((n,), CCUBE_Y_LEFT,  device=self.device))
        y3 = y1.clone()

        if not hasattr(self, '_ccube_pos'):
            self._ccube_pos = torch.zeros((self.num_envs, 3, 2), device=self.device)
        self._ccube_pos[env_ids, 0] = torch.stack([x1, y1], dim=-1)
        self._ccube_pos[env_ids, 1] = torch.stack([x2, y2], dim=-1)
        self._ccube_pos[env_ids, 2] = torch.stack([x3, y3], dim=-1)

    def _show_corridor_cubes(self, env_ids):
        """Write corridor cube positions to sim, applying corridor rotation."""
        if not hasattr(self, '_ccube_pos'):
            self._randomize_corridor_cubes(env_ids)
        names   = ["corridor_cube_1", "corridor_cube_2", "corridor_cube_3"]
        angle   = self._corridor_angle[env_ids]  # (N,)
        quat    = self._yaw_to_quat(angle)        # (N,4)
        origins = self.scene.env_origins[env_ids]
        for i, name in enumerate(names):
            base_xy = self._ccube_pos[env_ids, i]   # (N,2) local frame
            rot_xy  = self._rot2d(base_xy, angle)    # (N,2) world frame
            state   = self.scene[name].data.root_state_w[env_ids].clone()
            state[:, 0] = origins[:, 0] + rot_xy[:, 0]
            state[:, 1] = origins[:, 1] + rot_xy[:, 1]
            state[:, 2] = 0.25
            state[:, 3] = quat[:, 0]
            state[:, 4] = quat[:, 1]
            state[:, 5] = quat[:, 2]
            state[:, 6] = quat[:, 3]
            state[:, 7:] = 0.0
            self.scene[name].write_root_state_to_sim(state, env_ids=env_ids)

    def _hide_corridor_cubes(self, env_ids):
        """Hide all corridor cubes by teleporting them underground."""
        for name in ["corridor_cube_1", "corridor_cube_2", "corridor_cube_3"]:
            self._hide_single(env_ids, name)

    def _rot2d(self, xy: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        """Apply 2D rotation. xy: (N,2), angle: (N,) → (N,2)."""
        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)
        x = xy[:, 0] * cos_a - xy[:, 1] * sin_a
        y = xy[:, 0] * sin_a + xy[:, 1] * cos_a
        return torch.stack([x, y], dim=-1)

    def _yaw_to_quat(self, angle: torch.Tensor) -> torch.Tensor:
        """Convert yaw angle (N,) to quaternion (N,4) in [w, x, y, z] format."""
        half = angle / 2.0
        return torch.stack([
            torch.cos(half),          # w
            torch.zeros_like(half),   # x
            torch.zeros_like(half),   # y
            torch.sin(half),          # z
        ], dim=-1)

    def _show_corridor(self, env_ids):
        """Show 4 corridor walls rotated by the per-episode angle, and hide default walls.

        Used for levels 7 and above.
        """
        n     = len(env_ids)
        angle = self._corridor_angle[env_ids]  # (N,) radians
        quat  = self._yaw_to_quat(angle)       # (N,4)
        origins = self.scene.env_origins[env_ids]

        # Wall definitions in θ=0 (x-axis aligned) local frame
        wall_defs = [
            ("corridor_wall_left",  torch.tensor([[ 0.0,  CORRIDOR_HALF_W + 0.1]], device=self.device).expand(n, -1)),
            ("corridor_wall_right", torch.tensor([[ 0.0, -CORRIDOR_HALF_W - 0.1]], device=self.device).expand(n, -1)),
            ("corridor_wall_front", torch.tensor([[-CORRIDOR_HALF_LEN - 0.1, 0.0]], device=self.device).expand(n, -1)),
            ("corridor_wall_back",  torch.tensor([[ CORRIDOR_HALF_LEN + 0.1, 0.0]], device=self.device).expand(n, -1)),
        ]
        for key, base_xy in wall_defs:
            rot_xy = self._rot2d(base_xy, angle)
            state  = self.scene[key].data.root_state_w[env_ids].clone()
            state[:, 0] = origins[:, 0] + rot_xy[:, 0]
            state[:, 1] = origins[:, 1] + rot_xy[:, 1]
            state[:, 2] = 0.5
            state[:, 3] = quat[:, 0]  # w
            state[:, 4] = quat[:, 1]  # x
            state[:, 5] = quat[:, 2]  # y
            state[:, 6] = quat[:, 3]  # z
            state[:, 7:] = 0.0
            self.scene[key].write_root_state_to_sim(state, env_ids=env_ids)
        for i in range(4):
            self._hide_single(env_ids, f"wall_{i}")

    def _hide_corridor(self, env_ids):
        """Hide corridor walls and restore default box walls."""
        for key in ["corridor_wall_left", "corridor_wall_right",
                    "corridor_wall_front", "corridor_wall_back"]:
            self._hide_single(env_ids, key)
        for i in range(4):
            state = self.scene[f"wall_{i}"].data.root_state_w[env_ids].clone()
            state[:, 2] = self.scene[f"wall_{i}"].data.default_root_state[env_ids, 2]
            state[:, 7:] = 0.0
            self.scene[f"wall_{i}"].write_root_state_to_sim(state, env_ids=env_ids)

    def _show_decoy(self, env_ids):
        """Show decoy_cylinder_1 and hide the unused decoy cylinders."""
        self._write_single_to_sim(env_ids, self.decoy_pos[env_ids, 0], "decoy_cylinder_1", z=0.75)
        self._hide_single(env_ids, "decoy_cylinder_2")
        self._hide_single(env_ids, "decoy_cylinder_3")

    def _hide_decoy(self, env_ids):
        """Hide all decoy cylinders."""
        for name in ["decoy_cylinder_1", "decoy_cylinder_2", "decoy_cylinder_3"]:
            self._hide_single(env_ids, name)

    def _update_corridor_decoy(self):
        """Update decoy_cylinder_1 movement for level 9.

        Mode 1 (goal→spawn, -x direction):
            Triggered when robot corridor_x <= DCYL_ROBOT_X_GOAL (3m).
            Spawns at goal end and moves toward spawn at DCYL_SPEED_GOAL (0.2 m/s).
            Hidden on reaching spawn end.

        Mode 2 (spawn→goal, +x direction):
            Triggered when robot corridor_x <= DCYL_ROBOT_X_SPAWN (-3m).
            Spawns at spawn end and moves toward goal at DCYL_SPEED_SPAWN (0.6 m/s).
            Hidden on reaching goal end.

        Middle zone (-3m to 3m): 50% mode 1 / 50% mode 2.
        x > 3m: no spawn.
        All positions are transformed by the corridor rotation matrix.
        """
        dt       = self.cfg.sim.dt * self.cfg.decimation
        replay_mask = getattr(self, '_replay_envs', torch.zeros(self.num_envs, dtype=torch.bool, device=self.device))

        # Project robot position onto corridor axis
        robot_w  = self.scene["turtlebot3_burger"].data.root_pos_w
        robot_lx = robot_w[:, 0] - self.scene.env_origins[:, 0]
        robot_ly = robot_w[:, 1] - self.scene.env_origins[:, 1]
        ang_all  = self._corridor_angle
        robot_x  = robot_lx * torch.cos(ang_all) + robot_ly * torch.sin(ang_all)   # along corridor
        robot_y  = -robot_lx * torch.sin(ang_all) + robot_ly * torch.cos(ang_all)  # perpendicular
        y_limit  = CORRIDOR_HALF_W - 0.15

        # ── Update moving decoys ──────────────────────────────
        active = self._dcyl_active & ~replay_mask
        if active.any():
            active_ids = active.nonzero(as_tuple=False).squeeze(-1)
            ang = self._corridor_angle[active_ids]

            # Speed sign depends on mode: mode 1 moves in -x, mode 2 in +x
            speed = torch.where(
                self._dcyl_mode[active_ids] == 1,
                torch.full((len(active_ids),), -DCYL_SPEED_GOAL,  device=self.device),
                torch.full((len(active_ids),),  DCYL_SPEED_SPAWN, device=self.device),
            )
            self.decoy_pos[active_ids, 0, 0] = self.decoy_pos[active_ids, 0, 0] + speed * dt * torch.cos(ang)
            self.decoy_pos[active_ids, 0, 1] = self.decoy_pos[active_ids, 0, 1] + speed * dt * torch.sin(ang)

            # Check end-of-corridor termination via axis projection
            proj = (self.decoy_pos[:, 0, 0] * torch.cos(ang_all)
                    + self.decoy_pos[:, 0, 1] * torch.sin(ang_all))
            m1_done = active & (self._dcyl_mode == 1) & (proj <= -(CORRIDOR_HALF_LEN - 0.3))
            m2_done = active & (self._dcyl_mode == 2) & (proj >=  (CORRIDOR_HALF_LEN - 0.3))
            done = m1_done | m2_done

            if done.any():
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                self._dcyl_active[done_ids] = False
                self._dcyl_mode[done_ids]   = 0
                self._dcyl_timer[done_ids]  = (
                    torch.rand(len(done_ids), device=self.device)
                    * (DCYL_TIMER_MAX - DCYL_TIMER_MIN) + DCYL_TIMER_MIN
                )
                self._hide_single(done_ids, "decoy_cylinder_1")

            still_active = self._dcyl_active & ~replay_mask
            if still_active.any():
                sa_ids = still_active.nonzero(as_tuple=False).squeeze(-1)
                self._write_single_to_sim(sa_ids, self.decoy_pos[sa_ids, 0], "decoy_cylinder_1", z=0.75)

        # ── Tick idle timers (excluding replay envs) ──────────
        idle = ~self._dcyl_active & ~replay_mask
        self._dcyl_timer[idle] -= dt

        # ── Attempt spawn ─────────────────────────────────────
        can_spawn = idle & (self._dcyl_timer <= 0) & ~replay_mask
        if not can_spawn.any():
            return

        in_middle = can_spawn & (robot_x >= DCYL_ROBOT_X_SPAWN) & (robot_x <= DCYL_ROBOT_X_GOAL)
        in_spawn  = can_spawn & (robot_x < DCYL_ROBOT_X_SPAWN)
        # robot_x > DCYL_ROBOT_X_GOAL: no spawn — just reset timer
        no_spawn  = can_spawn & (robot_x > DCYL_ROBOT_X_GOAL)

        # Middle zone: 50/50 mode 1 / mode 2
        if in_middle.any():
            ids  = in_middle.nonzero(as_tuple=False).squeeze(-1)
            coin = torch.rand(len(ids), device=self.device) < 0.5
            m1_ids = ids[coin]
            m2_ids = ids[~coin]
            for mode_ids, mode, x_start in [
                (m1_ids, 1,  CORRIDOR_HALF_LEN - 0.3),   # goal end
                (m2_ids, 2, -(CORRIDOR_HALF_LEN - 0.3)), # spawn end
            ]:
                if len(mode_ids) == 0:
                    continue
                ang = self._corridor_angle[mode_ids]
                sy  = robot_y[mode_ids].clamp(-y_limit, y_limit)
                corridor_xy = torch.stack([
                    torch.full((len(mode_ids),), x_start, device=self.device),
                    sy,
                ], dim=-1)
                world_xy = self._rot2d(corridor_xy, ang)
                self.decoy_pos[mode_ids, 0] = world_xy
                self._dcyl_active[mode_ids] = True
                self._dcyl_mode[mode_ids]   = mode
                self._write_single_to_sim(mode_ids, self.decoy_pos[mode_ids, 0], "decoy_cylinder_1", z=0.75)

        # Spawn zone (x < -3m): mode 1 only
        if in_spawn.any():
            ids = in_spawn.nonzero(as_tuple=False).squeeze(-1)
            ang = self._corridor_angle[ids]
            sy  = robot_y[ids].clamp(-y_limit, y_limit)
            corridor_xy = torch.stack([
                torch.full((len(ids),), CORRIDOR_HALF_LEN - 0.3, device=self.device),
                sy,
            ], dim=-1)
            world_xy = self._rot2d(corridor_xy, ang)
            self.decoy_pos[ids, 0] = world_xy
            self._dcyl_active[ids] = True
            self._dcyl_mode[ids]   = 1
            self._write_single_to_sim(ids, self.decoy_pos[ids, 0], "decoy_cylinder_1", z=0.75)

        # Condition not met (x > 3m) → reset timer
        if no_spawn.any():
            ids = no_spawn.nonzero(as_tuple=False).squeeze(-1)
            self._dcyl_timer[ids] = (
                torch.rand(len(ids), device=self.device)
                * (DCYL_TIMER_MAX - DCYL_TIMER_MIN) + DCYL_TIMER_MIN
            )

    def _move_decoy(self):
        # Level 9 decoy is managed by _update_corridor_decoy
        return

    def _randomize_obs_cube(self, env_ids):
        """Randomize obstacle cube positions based on the current curriculum level."""
        n = len(env_ids)
        lv = self.curriculum_level

        def _path_cube(env_ids, n):
            spawn = self._pending_spawn_local[env_ids] if hasattr(self, '_pending_spawn_local') else \
                    FIXED_ROBOT_POS.to(self.device).unsqueeze(0).expand(n, -1)
            goal  = self.goal_pos[env_ids]
            MAP_LIMIT  = 2.5
            MIN_DIST   = 0.5
            best = spawn.clone()
            satisfied = torch.zeros(n, dtype=torch.bool, device=self.device)
            for _ in range(50):
                if satisfied.all():
                    break
                ns = (~satisfied).sum()
                t      = torch.rand(ns, device=self.device) * 0.5 + 0.25
                mid    = spawn[~satisfied] + t.unsqueeze(-1) * (goal[~satisfied] - spawn[~satisfied])
                perp   = torch.stack([-(goal[~satisfied] - spawn[~satisfied])[:, 1],
                                       (goal[~satisfied] - spawn[~satisfied])[:, 0]], dim=-1)
                perp   = F.normalize(perp, dim=-1)
                offset = (torch.rand(ns, device=self.device) - 0.5) * 0.8
                cand   = mid + offset.unsqueeze(-1) * perp
                in_map     = (cand[:, 0].abs() <= MAP_LIMIT) & (cand[:, 1].abs() <= MAP_LIMIT)
                far_spawn  = (cand - spawn[~satisfied]).norm(dim=-1) >= MIN_DIST
                far_goal   = (cand - goal[~satisfied]).norm(dim=-1)  >= MIN_DIST
                valid = in_map & far_spawn & far_goal
                idxu  = (~satisfied).nonzero(as_tuple=False).squeeze(-1)
                best[idxu[valid]] = cand[valid]
                satisfied[idxu[valid]] = True
            return best

        hide = torch.tensor([0.0, 0.0], device=self.device)

        if lv == 4:
            self.obs_cube_pos[env_ids, 0] = _path_cube(env_ids, n)
            self.obs_cube_pos[env_ids, 1] = hide
            self.obs_cube_pos[env_ids, 2] = hide
        elif lv in [5, 6]:
            spawn56 = self._pending_spawn_local[env_ids] if hasattr(self, '_pending_spawn_local') \
                      else FIXED_ROBOT_POS.to(self.device).unsqueeze(0).expand(n, -1)
            for i in range(3):
                avoid = [
                    self.target_pos[env_ids],
                    spawn56,
                    self.goal_pos[env_ids],
                ]
                for d in range(self.decoy_pos.shape[1]):
                    avoid.append(self.decoy_pos[env_ids, d])
                for j in range(i):
                    avoid.append(self.obs_cube_pos[env_ids, j])
                self.obs_cube_pos[env_ids, i] = self._random_pos_avoiding(
                    n, avoid_positions=avoid, min_dist_other=0.6
                )
            self.obs_cube_trigger_dist[env_ids] = (
                torch.rand((n, 3), device=self.device) * 0.5 + 1.0
            )
            if lv == 5:
                hidden_mask = torch.rand((n, 3), device=self.device) < 0.5
            elif lv == 6:
                hidden_mask = torch.zeros((n, 3), dtype=torch.bool, device=self.device)
                hidden_mask[:, 1] = True
                hidden_mask[:, 2] = True
            else:
                hidden_mask = torch.zeros((n, 3), dtype=torch.bool, device=self.device)
                hidden_mask[:, 1] = True
                hidden_mask[:, 2] = True
            self.obs_cube_hidden[env_ids] = hidden_mask
        else:
            self.obs_cube_pos[env_ids, 0] = hide
            self.obs_cube_pos[env_ids, 1] = hide
            self.obs_cube_pos[env_ids, 2] = hide
            self.obs_cube_hidden[env_ids] = False

    def _check_dynamic_cube_spawn(self):
        """Trigger hidden obstacle cubes to appear when the robot gets close enough."""
        if not self.obs_cube_hidden.any():
            return
        robot_w   = self.scene["turtlebot3_burger"].data.root_pos_w
        robot_xy  = robot_w[:, :2] - self.scene.env_origins[:, :2]
        cube_names = ["obstacle_cube", "obstacle_cube_2", "obstacle_cube_3"]
        for i, name in enumerate(cube_names):
            hidden_mask = self.obs_cube_hidden[:, i]
            if not hidden_mask.any():
                continue
            cube_xy = self.obs_cube_pos[:, i, :]
            dist    = (robot_xy - cube_xy).norm(dim=-1)
            trigger = self.obs_cube_trigger_dist[:, i]
            should_spawn = hidden_mask & (dist < trigger)
            if not should_spawn.any():
                continue
            spawn_ids = should_spawn.nonzero(as_tuple=False).squeeze(-1)
            self.obs_cube_hidden[spawn_ids, i] = False
            self._write_single_to_sim(spawn_ids, self.obs_cube_pos[spawn_ids, i], name, z=0.5)

    def _show_obs_cube(self, env_ids):
        """Write obstacle cube positions to sim, respecting hidden flags."""
        lv = self.curriculum_level
        pos0 = self.obs_cube_pos[env_ids, 0].clone()
        if lv in [5, 6, 7]:
            hidden0 = self.obs_cube_hidden[env_ids, 0]
        else:
            hidden0 = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        self._write_single_to_sim(env_ids, pos0, "obstacle_cube", z=0.5)
        if hidden0.any():
            self._hide_single(env_ids[hidden0], "obstacle_cube")
        if lv == 4:
            self._hide_single(env_ids, "obstacle_cube_2")
            self._hide_single(env_ids, "obstacle_cube_3")
        elif lv in [5, 6, 7]:
            pos1 = self.obs_cube_pos[env_ids, 1].clone()
            pos2 = self.obs_cube_pos[env_ids, 2].clone()
            hidden1 = self.obs_cube_hidden[env_ids, 1]
            hidden2 = self.obs_cube_hidden[env_ids, 2]
            self._write_single_to_sim(env_ids, pos1, "obstacle_cube_2", z=0.5)
            self._write_single_to_sim(env_ids, pos2, "obstacle_cube_3", z=0.5)
            if hidden1.any():
                self._hide_single(env_ids[hidden1], "obstacle_cube_2")
            if hidden2.any():
                self._hide_single(env_ids[hidden2], "obstacle_cube_3")
        else:
            self._write_single_to_sim(env_ids, self.obs_cube_pos[env_ids, 1], "obstacle_cube_2", z=0.5)
            self._write_single_to_sim(env_ids, self.obs_cube_pos[env_ids, 2], "obstacle_cube_3", z=0.5)

    def _hide_obs_cube(self, env_ids):
        """Hide all obstacle cubes."""
        self._hide_single(env_ids, "obstacle_cube")
        self._hide_single(env_ids, "obstacle_cube_2")
        self._hide_single(env_ids, "obstacle_cube_3")

    def _randomize_obs_cylinder(self, env_ids):
        """Randomize sine-wave parameters for the obstacle cylinder."""
        n    = len(env_ids)
        axis = torch.randint(0, 2, (n,), device=self.device)
        perp_pos = (torch.rand(n, device=self.device) * 2 - 1) * (MAP_HALF * 0.6)
        base = torch.zeros(n, 2, device=self.device)
        base[:, 0] = perp_pos * (axis == 1).float()
        base[:, 1] = perp_pos * (axis == 0).float()
        self.obs_cyl_base[env_ids]      = base
        self.obs_cyl_amplitude[env_ids] = OBS_CYL_AMPLITUDE
        self.obs_cyl_frequency[env_ids] = torch.rand(n, device=self.device) * 0.05 + 0.1
        self.obs_cyl_phase[env_ids]     = torch.rand(n, device=self.device) * 2 * torch.pi
        self.obs_cyl_axis[env_ids]      = axis

    def _show_obs_cylinder(self, env_ids):
        """Write the obstacle cylinder's current sine-wave position to sim."""
        t      = self.episode_length_buf[env_ids].float() * self.cfg.sim.dt * self.cfg.decimation
        offset = self.obs_cyl_amplitude[env_ids] * torch.sin(
            2 * torch.pi * self.obs_cyl_frequency[env_ids] * t + self.obs_cyl_phase[env_ids]
        )
        xy   = self.obs_cyl_base[env_ids].clone()
        axis = self.obs_cyl_axis[env_ids]
        xy[:, 0] += offset * (axis == 0).float()
        xy[:, 1] += offset * (axis == 1).float()
        self._write_single_to_sim(env_ids, xy, "obstacle_cylinder", z=0.75)

    def _hide_obs_cylinder(self, env_ids):
        """Hide the obstacle cylinder."""
        self._hide_single(env_ids, "obstacle_cylinder")

    def _move_obs_cylinder(self):
        return
        t      = self.episode_length_buf.float() * self.cfg.sim.dt * self.cfg.decimation
        offset = self.obs_cyl_amplitude * torch.sin(
            2 * torch.pi * self.obs_cyl_frequency * t + self.obs_cyl_phase
        )
        xy = self.obs_cyl_base.clone()
        xy[:, 0] += offset * (self.obs_cyl_axis == 0).float()
        xy[:, 1] += offset * (self.obs_cyl_axis == 1).float()
        origins = self.scene.env_origins
        state   = self.scene["obstacle_cylinder"].data.root_state_w.clone()
        state[:, 0] = origins[:, 0] + xy[:, 0]
        state[:, 1] = origins[:, 1] + xy[:, 1]
        state[:, 2] = 0.75
        state[:, 7:] = 0.0
        self.scene["obstacle_cylinder"].write_root_state_to_sim(state)

    def _reset_model_memory(self, env_ids):
        """Reset hidden memory states for registered models on env reset."""
        if not hasattr(self, '_registered_models'):
            return
        for model in self._registered_models:
            if hasattr(model, 'hidden_memory') and model.hidden_memory is not None:
                model.hidden_memory[env_ids] = 0.0

    def step(self, actions):
        obs, reward, terminated, truncated, info = super().step(actions)

        # Check dynamic cube spawns regardless of curriculum level if any are hidden
        if self.curriculum_level in [5, 6] or self.obs_cube_hidden.any():
            self._check_dynamic_cube_spawn()

        if self.curriculum_level == 9:
            self._update_corridor_decoy()

        for name, val in zip(
            self.reward_manager._term_names,
            self.reward_manager._episode_sums.values()
            if hasattr(self.reward_manager, '_episode_sums') else []
        ):
            try:
                self.extras[f"_rew_{name}"] = val.detach()
            except Exception:
                pass

        self.episode_cumulative_reward += reward
        done = terminated | truncated
        self.episode_cumulative_reward[done] = 0.0
        self._move_target()
        self._move_decoy()
        self._move_obs_cylinder()
        self._update_goal_switch()

        gp_buf = getattr(self, '_gp_buffer', None)
        if gp_buf is not None:
            try:
                obs_data  = obs['policy'].detach().cpu()
                goal_data = self.goal_pos.detach().cpu()
                gp_buf['obs'].append(obs_data)
                gp_buf['goal'].append(goal_data)
                gp_buf['count'] += obs_data.shape[0]
            except Exception:
                pass

        return obs, reward, terminated, truncated, info

    def _reset_idx(self, env_ids):
        """Reset the specified environments and record episode outcomes."""
        if getattr(self, '_pending_reward_weight_update', False):
            self._pending_reward_weight_update = False
            self._apply_reward_weights()

        term_mgr       = self.termination_manager
        success_term   = term_mgr.get_term("success")
        collision_term = term_mgr.get_term("collision")
        timeout_term   = term_mgr.get_term("time_out")
        for env_id in env_ids.tolist():
            is_success   = bool(success_term[env_id].item())   if success_term   is not None else False
            is_collision = bool(collision_term[env_id].item()) if collision_term is not None else False
            is_timeout   = bool(timeout_term[env_id].item())   if timeout_term   is not None else False
            if self._replay_envs[env_id]:
                self._new_replay_results.append(int(is_success))
            else:
                self._new_episode_results.append(int(is_success))
                self._new_episode_collisions.append(int(is_collision))
                self._new_episode_timeouts.append(int(is_timeout))
        self.episode_cumulative_reward[env_ids] = 0.0
        super()._reset_idx(env_ids)
        self._reset_model_memory(env_ids)

        if self.curriculum_level >= 2:
            rand_ids   = env_ids
            replay_ids = torch.zeros(0, dtype=torch.long, device=self.device)

            # For levels 7+: maintain replay_ratio by assigning envs to replay as needed
            if self.curriculum_level >= 7 and self._replay_ratio > 0.0:
                current_replay = self._replay_envs.sum().item()
                target_replay  = int(self._replay_ratio * self.num_envs)
                need_replay    = max(0, target_replay - current_replay)
                n_replay = min(len(rand_ids), need_replay)
                perm = torch.randperm(len(rand_ids), device=self.device)
                replay_ids = rand_ids[perm[:n_replay]]
                normal_ids = rand_ids[perm[n_replay:]]
                self._replay_envs[rand_ids] = False
                if len(replay_ids) > 0:
                    self._replay_envs[replay_ids] = True
                    # Multi-level replay support
                    # yaml: curriculum.replay_levels: [{level: 6, ratio: 0.5}, {level: 8, ratio: 0.5}]
                    # Falls back to single replay_level if not set
                    replay_levels_cfg = getattr(C.curriculum, 'replay_levels', None)
                    entries = None
                    if replay_levels_cfg is not None:
                        if isinstance(replay_levels_cfg, list):
                            entries = replay_levels_cfg
                        elif hasattr(replay_levels_cfg, '__iter__'):
                            entries = list(replay_levels_cfg)
                    if entries and len(entries) > 0:
                        def _get(e, key, default):
                            if isinstance(e, dict): return e.get(key, default)
                            return getattr(e, key, default)
                        total_r = sum(float(_get(e, 'ratio', 1.0)) for e in entries)
                        n_ids = len(replay_ids)
                        n_entries = len(entries)
                        if n_ids >= n_entries:
                            # Enough ids: distribute proportionally
                            start = 0
                            for i, entry in enumerate(entries):
                                lv = int(_get(entry, 'level', self.curriculum_level - 1))
                                r  = float(_get(entry, 'ratio', 1.0)) / max(total_r, 1e-6)
                                end = n_ids if i == n_entries - 1 \
                                      else min(start + max(1, int(r * n_ids)), n_ids)
                                sub_ids = replay_ids[start:end]
                                if len(sub_ids) > 0:
                                    self._setup_replay_task(sub_ids, replay_level=lv)
                                start = end
                        else:
                            # Fewer ids than entries: assign round-robin by weighted ratio
                            ratios = [float(_get(e, 'ratio', 1.0)) / max(total_r, 1e-6) for e in entries]
                            levels = [int(_get(e, 'level', self.curriculum_level - 1)) for e in entries]
                            import random as _random
                            weighted = []
                            for idx, (lv, r) in enumerate(zip(levels, ratios)):
                                if r > 0.0:
                                    weighted.extend([idx] * max(1, round(r * 100)))
                            for j, rid in enumerate(replay_ids):
                                pick = weighted[j % len(weighted)]
                                lv = levels[pick]
                                self._setup_replay_task(rid.unsqueeze(0), replay_level=lv)
                    else:
                        self._setup_replay_task(replay_ids)
            else:
                normal_ids = rand_ids

            if len(normal_ids) > 0:
                self._randomize_robot_spawn(normal_ids)
                self._randomize_target(normal_ids)
                if self.curriculum_level == 9:
                    self._randomize_decoy(normal_ids)
                if self.curriculum_level == 8:
                    self._randomize_corridor_cubes(normal_ids)
                self._randomize_obs_cube(normal_ids)

            # replay_ids were fully configured in _setup_replay_task; skip _apply_curriculum for them
            non_replay_ids = env_ids[~torch.isin(env_ids, replay_ids)] if len(replay_ids) > 0 else env_ids
            self._apply_curriculum(non_replay_ids)
        else:
            self._randomize_robot_spawn(env_ids)
            self._randomize_target(env_ids)
            if self.curriculum_level == 9:
                self._randomize_decoy(env_ids)
            if self.curriculum_level == 8:
                self._randomize_corridor_cubes(env_ids)
            self._randomize_obs_cube(env_ids)
            self._apply_curriculum(env_ids)