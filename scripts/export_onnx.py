# export_onnx.py
# Location: source/workspace/turtlebot3nav/scripts/export_onnx.py
#
# Usage:
"""
cd /home/lars/isaaclab/IsaacLab
python3 source/workspace/turtlebot3nav/scripts/export_onnx.py \
  --checkpoint logs/rsl_rl/turtlebot3_navigation-v5/2026-06-02_17-59-34_level1_8end/model_best_level8.pt \
  --output level8.onnx \
  --state_dim 7 \
  --lidar_dim 360 \
  --history_length 10
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import importlib.util as _ilu

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

# ── Direct module loading (bypasses pxr import chain) ────────────────────────

def _load_module(name: str, path: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_agent_dir = os.path.join(WORKSPACE, "turtlebot3nav", "agent")

# Load cfg_loader directly to block the environment.py → scene.py → isaaclab → pxr chain
_cfg_mod = _load_module(
    "turtlebot3nav.cfg_loader",
    os.path.join(WORKSPACE, "turtlebot3nav", "cfg_loader.py")
)
# Register turtlebot3nav package as a stub to prevent __init__.py execution
import types as _types
_pkg_stub = _types.ModuleType("turtlebot3nav")
_pkg_stub.cfg_loader = _cfg_mod
sys.modules.setdefault("turtlebot3nav", _pkg_stub)

_m = _load_module("level1_model", os.path.join(_agent_dir, "level1_model.py"))
Level1Model = _m.Level1Model


# ── ONNX wrapper ──────────────────────────────────────────────────────────────
# Input:  (N, H * (state_dim + lidar_dim))  — flat obs as passed by RSL-RL
# Output: (N, action_dim)

class OnnxWrapper(nn.Module):
    """Wraps Level1Model to accept flat obs and return actions."""

    def __init__(self, model: Level1Model):
        super().__init__()
        self.lidar_encoder    = model.lidar_encoder
        self.pos_encoder      = model.pos_encoder
        self.timestep_encoder = model.timestep_encoder
        self.pos_embedding    = model.pos_embedding
        self.transformer      = model.transformer_encoder
        self.mlp              = model.mlp
        self._H         = model._history_length
        self._state_dim = model._state_dim
        self._lidar_dim = model._lidar_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: flat obs (N, H*(state+lidar)) → actions (N, action_dim)."""
        N = x.shape[0]
        x = x.view(N, self._H, self._state_dim + self._lidar_dim)

        state = x[..., : self._state_dim]   # (N, H, 7)
        lidar = x[..., self._state_dim :]   # (N, H, lidar_dim)

        # Encode
        lidar_enc = self.lidar_encoder(lidar)   # (N, H, 64)
        pos_enc   = self.pos_encoder(state)     # (N, H, 32)

        fused = torch.cat([lidar_enc, pos_enc], dim=-1)   # (N, H, 96)
        fused = self.timestep_encoder(fused)               # (N, H, 96)
        fused = fused + self.pos_embedding                 # (N, H, 96)

        out        = self.transformer(fused)   # (N, H, 96)
        last_token = out[:, -1, :]             # (N, 96)

        return self.mlp(last_token)            # (N, action_dim)


# ── Checkpoint loading ────────────────────────────────────────────────────────

def load_actor_state_dict(pt_path: str) -> dict:
    """Load and return the actor state dict from a checkpoint file."""
    raw = torch.load(pt_path, map_location="cpu")

    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected .pt format: {type(raw)}")

    print(f"[INFO] Checkpoint top-level keys: {list(raw.keys())}")

    for key in ("model_state_dict", "actor_state_dict", "state_dict"):
        if key in raw:
            print(f"[INFO] Using '{key}'")
            return raw[key]

    if any(k.startswith(("lidar_encoder", "pos_encoder", "transformer")) for k in raw):
        print("[INFO] Using raw dict as state_dict")
        return raw

    raise KeyError(
        f"Actor state_dict not found.\n"
        f"Checkpoint keys: {list(raw.keys())}\n"
        f"Use --debug to inspect all keys."
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",      required=True)
    parser.add_argument("--output",          default="level1_model.onnx")
    parser.add_argument("--state_dim",       type=int, default=7)
    parser.add_argument("--lidar_dim",       type=int, default=180)
    parser.add_argument("--history_length",  type=int, default=15)
    parser.add_argument("--action_dim",      type=int, default=2)
    parser.add_argument("--transformer_d_model", type=int, default=96)
    parser.add_argument("--transformer_nhead",   type=int, default=4)
    parser.add_argument("--transformer_num_layers", type=int, default=2)
    parser.add_argument("--opset",           type=int, default=13)
    parser.add_argument("--debug",           action="store_true")
    args = parser.parse_args()

    if args.debug:
        raw = torch.load(args.checkpoint, map_location="cpu")
        print("=== Checkpoint keys ===")
        if isinstance(raw, dict):
            for k, v in raw.items():
                info = v.shape if hasattr(v, "shape") else type(v)
                print(f"  {k}: {info}")
        return

    obs_dim      = args.state_dim + args.lidar_dim
    flat_obs_dim = args.history_length * obs_dim

    # Build model
    dummy_obs        = {"policy": torch.zeros(1, args.history_length, obs_dim)}
    dummy_obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    model = Level1Model(
        obs                    = dummy_obs,
        obs_groups             = dummy_obs_groups,
        obs_set                = "actor",
        output_dim             = args.action_dim,
        history_length         = args.history_length,
        state_dim              = args.state_dim,
        lidar_dim              = args.lidar_dim,
        transformer_d_model    = args.transformer_d_model,
        transformer_nhead      = args.transformer_nhead,
        transformer_num_layers = args.transformer_num_layers,
    )

    # Load weights
    state_dict = load_actor_state_dict(args.checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[WARN] Missing keys ({len(missing)}): {missing[:5]}")
    if unexpected:
        print(f"[WARN] Unexpected keys ({len(unexpected)}): {unexpected[:5]}")

    model.eval()

    # Export to ONNX
    wrapper     = OnnxWrapper(model).eval()
    dummy_input = torch.zeros(1, flat_obs_dim)   # (1, H*(state+lidar))

    torch.onnx.export(
        wrapper,
        dummy_input,
        args.output,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names  = ["obs"],
        output_names = ["action"],
        dynamic_axes = {
            "obs":    {0: "batch_size"},
            "action": {0: "batch_size"},
        },
    )
    print(f"[INFO] ONNX saved     : {args.output}")
    print(f"       Input shape    : (N, {flat_obs_dim})  = N × H({args.history_length}) × (state({args.state_dim})+lidar({args.lidar_dim}))")
    print(f"       Output shape   : (N, {args.action_dim})")


if __name__ == "__main__":
    main()