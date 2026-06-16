# __init__.py

import os
import yaml
import gymnasium as gym

from .env.environment import Turtlebot3EnvCfg, Turtlebot3Env
from .agent.rsl_rl_cfg import Turtlebot3PPORunnerCfg

# ── config.yaml에서 version 읽기 ───────────────────────────
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
with open(_CONFIG_PATH) as f:
    _cfg = yaml.safe_load(f)

_VERSION  = _cfg.get("version", 5)
_PKG_NAME = __name__                        # "turtlebot3_5"
_GYM_ID   = f"Isaac-Navigation-Turtlebot-v{_VERSION}"

# ── Gym 등록 ───────────────────────────────────────────────
gym.register(
    id=_GYM_ID,
    entry_point=f"{_PKG_NAME}.env.environment:Turtlebot3Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":  f"{_PKG_NAME}.env.environment:Turtlebot3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{_PKG_NAME}.agent.rsl_rl_cfg:Turtlebot3PPORunnerCfg",
    },
)

print(f"[INFO] Registered gym env: {_GYM_ID} (package: {_PKG_NAME})")