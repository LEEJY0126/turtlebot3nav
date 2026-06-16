# action.py
# Location: source/workspace/turtlebot3nav/manager/action.py

import os, sys
_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

from turtlebot3nav.cfg_loader import C

from control.vel2joint import TurtlebotDifferentialDriveAction
from isaaclab.envs.mdp.actions.actions_cfg import JointVelocityActionCfg
from isaaclab.utils import configclass


@configclass
class ActionManagerCfg:
    drive = JointVelocityActionCfg(
        class_type=TurtlebotDifferentialDriveAction,
        asset_name="turtlebot3_burger",
        joint_names=["wheel_left_joint", "wheel_right_joint"],
        scale=(C.action.max_linear_speed, C.action.max_angular_speed),  # yaml: action.max_*
    )