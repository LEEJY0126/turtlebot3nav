# curriculum.py
# Location: source/workspace/turtlebot3nav/manager/curriculum.py

import os, sys
_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

import torch
from collections import deque
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
from turtlebot3nav.cfg_loader import C


def auto_advance_curriculum(
    env,
    env_ids: torch.Tensor,
    success_threshold:   float = 0.9,
    window_size:         int   = 20,
    max_collision_rate:  float = 0.001,
) -> float:
    """Advance curriculum level when success rate and collision rate thresholds are met.

    Advances when: success_rate >= success_threshold AND collision_rate < max_collision_rate.
    """

    # ── Buffer initialization ─────────────────────────────
    if not hasattr(env, '_curriculum_buffer'):
        env._curriculum_buffer           = deque(maxlen=window_size)
    if not hasattr(env, '_curriculum_collision_buffer'):
        env._curriculum_collision_buffer = deque(maxlen=window_size)
    if not hasattr(env, '_episodes_since_advance'):
        env._episodes_since_advance = window_size
    if not hasattr(env, '_best_success_per_level'):
        env._best_success_per_level = {}
    if not hasattr(env, '_global_episode_count'):
        env._global_episode_count = 0
    if not hasattr(env, '_best_save_episode'):
        env._best_save_episode = {}
    if not hasattr(env, '_curriculum_timeout_buffer'):
        env._curriculum_timeout_buffer = deque(maxlen=window_size)

    # ── Collect new episode results ───────────────────────
    new_results:    list = getattr(env, '_new_episode_results',    [])
    new_collisions: list = getattr(env, '_new_episode_collisions', [])
    new_replays:    list = getattr(env, '_new_replay_results',     [])

    # Replay buffer
    if not hasattr(env, '_replay_success_buffer'):
        env._replay_success_buffer = deque(maxlen=window_size)
    if new_replays:
        env._replay_success_buffer.extend(new_replays)
        if hasattr(env, '_new_replay_results'):
            env._new_replay_results.clear()

    if new_results:
        env._global_episode_count += len(new_results)
        new_timeouts: list = getattr(env, '_new_episode_timeouts', [])
        if env._episodes_since_advance >= window_size:
            env._curriculum_buffer.extend(new_results)
            padded_c = new_collisions + [0] * (len(new_results) - len(new_collisions))
            env._curriculum_collision_buffer.extend(padded_c[:len(new_results)])
            padded_t = new_timeouts + [0] * (len(new_results) - len(new_timeouts))
            env._curriculum_timeout_buffer.extend(padded_t[:len(new_results)])
        else:
            env._episodes_since_advance += len(new_results)

        env._new_episode_results.clear()
        if hasattr(env, '_new_episode_collisions'):
            env._new_episode_collisions.clear()
        if hasattr(env, '_new_episode_timeouts'):
            env._new_episode_timeouts.clear()

    if len(env._curriculum_buffer) < window_size:
        return 0.0

    # ── Reset buffers if level changed externally ─────────
    if not hasattr(env, '_curriculum_last_level'):
        env._curriculum_last_level = env.curriculum_level
    if env.curriculum_level != env._curriculum_last_level:
        env._curriculum_buffer.clear()
        env._curriculum_collision_buffer.clear()
        env._curriculum_timeout_buffer.clear()
        env._episodes_since_advance = window_size
        env._curriculum_last_level  = env.curriculum_level
        print(f"[Curriculum] Buffers reset (level={env.curriculum_level})")
        return 0.0

    # ── Compute success / collision / timeout rates ───────
    success_rate   = sum(env._curriculum_buffer)           / len(env._curriculum_buffer)
    collision_rate = sum(env._curriculum_collision_buffer) / max(len(env._curriculum_collision_buffer), 1)
    timeout_rate   = sum(env._curriculum_timeout_buffer)   / max(len(env._curriculum_timeout_buffer), 1)
    current_level  = env.curriculum_level

    # ── Save best model when success rate improves ────────
    best          = env._best_success_per_level.get(current_level, -1.0)
    last_ep_saved = env._best_save_episode.get(current_level, -window_size)
    global_ep     = env._global_episode_count
    if global_ep % max(window_size, 1) == 0:
        print(
            f"[Curriculum DEBUG] level={current_level} "
            f"success={success_rate:.3f} best={best:.3f} "
            f"global_ep={global_ep} last_saved={last_ep_saved} "
            f"gap={global_ep - last_ep_saved} (need>={window_size})",
            end="\r"
        )
    if success_rate > best and (global_ep - last_ep_saved) >= window_size:
        env._best_success_per_level[current_level] = success_rate
        env._best_save_episode[current_level]      = global_ep
        runner  = getattr(env, '_runner', None)
        log_dir = getattr(env, '_runner_log_dir', None)
        if runner is not None and log_dir is not None:
            import os as _os
            save_path = _os.path.join(log_dir, f"model_best_level{current_level}.pt")
            runner.save(save_path)
            print(f"[Curriculum] Best model saved level{current_level} success={success_rate:.3f} → {save_path}")
            meta_path = _os.path.join(log_dir, "model_metadata.txt")
            meta = {}
            if _os.path.exists(meta_path):
                with open(meta_path, 'r') as _f:
                    for line in _f:
                        line = line.strip()
                        if ' : ' in line:
                            k, v = line.split(' : ', 1)
                            meta[k.strip()] = v.strip()
            meta[f"model_best_level{current_level}.pt"] = (
                f"success={success_rate:.3f} "
                f"collision={collision_rate:.3f} "
                f"timeout={timeout_rate:.3f}"
            )
            with open(meta_path, 'w') as _f:
                for k in sorted(meta.keys()):
                    _f.write(f"{k} : {meta[k]}\n")
            gp = getattr(env, '_goal_predictor', None)
            if gp is not None:
                import torch as _torch
                gp_path = _os.path.join(log_dir, f"goal_predictor_best_level{current_level}.pt")
                _torch.save({
                    'model_state_dict': gp['model'].state_dict(),
                    'step':             gp['step'],
                    'success_rate':     success_rate,
                    'level':            current_level,
                }, gp_path)
                print(f"[Curriculum] GoalPredictor saved → {gp_path}")

    # ── Advance condition ─────────────────────────────────
    ready_success   = success_rate   >= success_threshold
    ready_collision = collision_rate <  max_collision_rate

    if ready_success and ready_collision and current_level < 9:
        env.set_curriculum_level(current_level + 1)
        env._curriculum_buffer.clear()
        env._curriculum_collision_buffer.clear()
        env._curriculum_timeout_buffer.clear()
        env._episodes_since_advance = 0
        print(
            f"[Curriculum] Level {current_level} → {current_level + 1} "
            f"| success={success_rate:.2f} collision={collision_rate:.4f}"
        )
    elif ready_success and not ready_collision:
        print(
            f"[Curriculum] Waiting to advance — success={success_rate:.2f} OK "
            f"but collision={collision_rate:.4f} >= {max_collision_rate}",
            end="\r"
        )

    # ── Log to tensorboard ────────────────────────────────
    env.extras['Curriculum/collision_rate'] = collision_rate
    env.extras['Curriculum/timeout_rate']   = timeout_rate

    # Replay stats
    replay_buf = getattr(env, '_replay_success_buffer', [])
    replay_success = sum(replay_buf) / max(len(replay_buf), 1) if replay_buf else 0.0
    replay_active  = float(getattr(env, '_replay_envs', torch.zeros(1)).float().mean())
    env.extras['Curriculum/replay_success'] = replay_success
    env.extras['Curriculum/replay_active']  = replay_active

    return success_rate


def log_curriculum_level(env, env_ids: torch.Tensor) -> float:
    """Return the current curriculum level for logging."""
    return float(getattr(env, 'curriculum_level', 0))


def log_window_collision_rate(env, env_ids: torch.Tensor) -> float:
    """Return the collision rate over the current sliding window."""
    buf = getattr(env, '_curriculum_collision_buffer', [])
    return sum(buf) / max(len(buf), 1)


def log_window_timeout_rate(env, env_ids: torch.Tensor) -> float:
    """Return the timeout rate over the current sliding window."""
    buf = getattr(env, '_curriculum_timeout_buffer', [])
    return sum(buf) / max(len(buf), 1)


def log_replay_success_rate(env, env_ids: torch.Tensor) -> float:
    """Return the success rate of replay episodes over the current sliding window."""
    buf = getattr(env, '_replay_success_buffer', [])
    return sum(buf) / max(len(buf), 1) if buf else 0.0


@configclass
class CurriculumManagerCfg:
    """Curriculum manager config: advancement logic and logging terms."""

    auto_advance = CurrTerm(
        func=auto_advance_curriculum,
        params={
            "success_threshold":  C.curriculum.success_threshold,
            "window_size":        C.curriculum.window_size,
            "max_collision_rate": C.curriculum.max_collision_rate,
        },
    )

    level = CurrTerm(
        func=log_curriculum_level,
        params={},
    )

    window_collision = CurrTerm(
        func=log_window_collision_rate,
        params={},
    )

    window_timeout = CurrTerm(
        func=log_window_timeout_rate,
        params={},
    )

    replay_active = CurrTerm(
        func=lambda env, env_ids: float(getattr(env, '_replay_envs', __import__('torch').zeros(1)).float().mean()),
        params={},
    )

    replay_success = CurrTerm(
        func=log_replay_success_rate,
        params={},
    )