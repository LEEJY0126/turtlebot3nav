# rsl_rl_cfg.py
# Location: source/workspace/turtlebot3nav/agent/rsl_rl_cfg.py

import os, sys
_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

from turtlebot3nav.cfg_loader import C

import torch
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlPpoAlgorithmCfg,
    RslRlOnPolicyRunnerCfg,
)


# ── Gaussian distribution with log_std clamping ───────────────────────────────
# std_type='scalar': clamp std_param to [exp(-3), exp(1)] = [0.05, 2.72]
# std_type='log'   : clamp log_std_param to [-3, 1]
STD_MIN = 0.0498   # exp(-3)
STD_MAX = 2.7183   # exp(1)


class ClampedGaussianDistribution:
    """Gaussian distribution that clamps std to [0.05, 2.72] (log_std in [-3, 1]).

    Not resolved by RSL-RL via class_name; clamping is applied through
    a forward hook defined in level1_model.py instead.
    """
    pass


# ── Shared algorithm config ───────────────────────────────────────────────────

def _algo() -> RslRlPpoAlgorithmCfg:
    """Return a shared PPO algorithm config populated from yaml."""
    return RslRlPpoAlgorithmCfg(
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        clip_param=0.1,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=C.algorithm.learning_rate,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=C.algorithm.max_grad_norm,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Level 1 — LidarEncoder(64) + PosEncoder(32) + Transformer(d=96)
# ══════════════════════════════════════════════════════════════════════════════

@configclass
class RslRlLevel1ModelCfg(RslRlMLPModelCfg):
    """Model config for Level 1: LidarEncoder(64) + PosEncoder(32) + Transformer(d=96)."""

    class_name: str = "turtlebot3nav.agent.level1_model:Level1Model"

    history_length:         int = C.observation.history_length
    state_dim:              int = 7
    lidar_dim:              int = C.lidar.lidar_dim
    transformer_d_model:    int = 96     # LidarEnc(64) + PosEnc(32)
    transformer_nhead:      int = 4      # 96 / 4 = 24
    transformer_num_layers: int = 2

    hidden_dims:      list[int] = [256, 128]
    activation:       str       = "elu"
    obs_normalization: bool     = False

    stochastic:          bool  = False
    init_noise_std:      float = 1.0
    noise_std_type:      str   = "scalar"
    state_dependent_std: bool  = False

    @configclass
    class GaussianDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
        class_name: str = "GaussianDistribution"
        init_std:   float = 1.0
        std_type:   str   = "log"

    distribution_cfg: GaussianDistributionCfg | None = None


@configclass
class Turtlebot3PPORunnerLevel1Cfg(RslRlOnPolicyRunnerCfg):
    """PPO runner config for Level 1."""

    experiment_name         = "turtlebot3_navigation-v5"
    run_name                = "level1"
    num_steps_per_env:      int   = C.algorithm.num_steps_per_env
    max_iterations:         int   = C.algorithm.max_iterations
    save_interval:          int   = C.algorithm.save_interval
    empirical_normalization: bool = False
    clip_actions:           float = 1.0
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlLevel1ModelCfg(
        distribution_cfg=RslRlLevel1ModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="log",
        )
    )
    critic    = RslRlLevel1ModelCfg(distribution_cfg=None)
    algorithm = _algo()