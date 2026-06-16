# cfg_loader.py
# Location: source/workspace/turtlebot3nav/cfg_loader.py
#
# Reads config.yaml once and exposes it as a typed namespace.
# Import and use directly in all cfg files — no apply functions needed.
#
#   from turtlebot3nav.cfg_loader import C
#   C.env.episode_length_s          # float  60.0
#   C.reward.motion_weight          # float   4.0
#   C.curriculum.score_success_per_level   # list[float]

from __future__ import annotations
import os
import yaml
from types import SimpleNamespace


def _to_ns(obj):
    """Recursively convert dicts to SimpleNamespace. Lists and scalars are passed through."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(item) for item in obj]
    return obj


_YAML_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
with open(_YAML_PATH, encoding="utf-8") as _f:
    C: SimpleNamespace = _to_ns(yaml.safe_load(_f))

# Derived value: compute lidar point count from angular resolution
C.lidar.lidar_dim = int(360.0 / C.lidar.horizontal_res)  # horizontal_res → number of points

# Note: score_success removed — success is determined by termination.reached_goal_term (distance-based)