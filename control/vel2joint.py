import torch
from isaaclab.envs.mdp.actions.joint_actions import JointVelocityAction
from turtlebot3nav.cfg_loader import C


class TurtlebotDifferentialDriveAction(JointVelocityAction):
    """action = [v, w] → 휠 속도 변환 후 vel_limit 으로 clamp."""

    WHEEL_RADIUS     = 0.033   # m
    WHEEL_SEPARATION = 0.160   # m

    def __init__(self, cfg, env):
        self._v_scale   = cfg.scale[0]
        self._w_scale   = cfg.scale[1]
        self._vel_limit = C.robot.velocity_limit   # yaml: robot.velocity_limit
        print(f"[VEL2JOINT] v_scale={self._v_scale}, w_scale={self._w_scale}, vel_limit={self._vel_limit}")
        cfg.scale = 1.0
        super().__init__(cfg, env)

    def apply_actions(self):
        v = self.raw_actions[:, 0] * self._v_scale
        w = self.raw_actions[:, 1] * self._w_scale

        R = self.WHEEL_RADIUS
        L = self.WHEEL_SEPARATION
        v_left  = (v - w * L / 2.0) / R
        v_right = (v + w * L / 2.0) / R

        v_left  = v_left.clamp(-self._vel_limit, self._vel_limit)
        v_right = v_right.clamp(-self._vel_limit, self._vel_limit)

        joint_velocities = torch.stack([v_left, v_right], dim=1)
        self._asset.set_joint_velocity_target(joint_velocities, joint_ids=self._joint_ids)