# scene.py
# Location: source/workspace/turtlebot3nav/env/scene.py

from __future__ import annotations
import os, sys

_ws = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ws not in sys.path:
    sys.path.insert(0, _ws)

from turtlebot3nav.cfg_loader import C

# Corridor dimensions — yaml: corridor.half_len / half_w / offset
# Computed once at module load since scene.py runs only at sim startup.
_corridor = getattr(C, 'corridor', None)
_CW      = float(getattr(_corridor, 'half_w',   3.0)) if _corridor else 3.0  # corridor half-width
_WALL_Y  = _CW + 0.1                                      # wall center y (half_w + half wall thickness)
_FRONT_Y = _CW * 2 + 0.4                                  # front/back wall y size (inner width + 2×wall thickness)
_CCUBE_Y = _CW / 2                                        # corridor cube y center (half of half-width)
_CCUBE_W = float(getattr(_corridor, 'cube_width', 0.5)) if _corridor else 0.5  # corridor cube y size (yaml: corridor.cube_width)

from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim.spawners.lights import DistantLightCfg
from isaaclab.sim.spawners.shapes import CuboidCfg, CylinderCfg
from isaaclab.sensors import MultiMeshRayCasterCfg, ContactSensorCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import LidarPatternCfg


robot_prim_path = "{ENV_REGEX_NS}/turtlebot3_burger"


def _static_wall(size: tuple) -> CuboidCfg:
    """Return a kinematic cuboid config for static walls."""
    return CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.7)),
    )


@configclass
class Turtlebot3SceneCfg(InteractiveSceneCfg):
    """Scene configuration for the TurtleBot3 navigation environment."""

    # ── Terrain ────────────────────────────────────────────
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
    )

    # ── Walls (6m × 6m room) ──────────────────────────────
    wall_0 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_0",
        spawn=_static_wall((6.0, 0.1, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -3.05, 0.5)),
    )
    wall_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_1",
        spawn=_static_wall((6.0, 0.1, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 3.05, 0.5)),
    )
    wall_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_2",
        spawn=_static_wall((0.1, 6.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.05, 0.0, 0.5)),
    )
    wall_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Wall_3",
        spawn=_static_wall((0.1, 6.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.05, 0.0, 0.5)),
    )

    # ── Target cylinders ──────────────────────────────────
    target_cylinder_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetCylinder1",
        spawn=CylinderCfg(
            radius=0.1, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.75)),
    )
    target_cylinder_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetCylinder2",
        spawn=CylinderCfg(
            radius=0.1, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.0, 0.75)),
    )

    # ── Decoy cylinders ────────────────────────────────────
    decoy_cylinder_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/DecoyCylinder1",
        spawn=CylinderCfg(
            radius=0.1, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 1.0, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.75)),
    )
    decoy_cylinder_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/DecoyCylinder2",
        spawn=CylinderCfg(
            radius=0.1, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 1.0, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.3, 0.0, 0.75)),
    )
    decoy_cylinder_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/DecoyCylinder3",
        spawn=CylinderCfg(
            radius=0.1, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 1.0, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.6, 0.0, 0.75)),
    )

    # ── Level 8 corridor cubes (zigzag obstacles) ─────────
    # Placed at y=±_CCUBE_Y (corridor.half_w / 2), y size = _CCUBE_W (yaml: corridor.cube_width)
    corridor_cube_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorCube1",
        spawn=CuboidCfg(
            size=(0.3, _CCUBE_W, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-2.0, _CCUBE_Y, 0.25)),
    )
    corridor_cube_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorCube2",
        spawn=CuboidCfg(
            size=(0.3, _CCUBE_W, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -_CCUBE_Y, 0.25)),
    )
    corridor_cube_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorCube3",
        spawn=CuboidCfg(
            size=(0.3, _CCUBE_W, 0.5),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.3, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, _CCUBE_Y, 0.25)),
    )

    # ── Level 7+ corridor walls (10m long) ────────────────
    # Inner width: yaml corridor.half_w × 2 | wall center y = _WALL_Y | front/back wall y size = _FRONT_Y
    corridor_wall_left = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorWallLeft",
        spawn=CuboidCfg(
            size=(10.0, 0.2, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, _WALL_Y, 0.5)),
    )
    corridor_wall_right = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorWallRight",
        spawn=CuboidCfg(
            size=(10.0, 0.2, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -_WALL_Y, 0.5)),
    )
    corridor_wall_front = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorWallFront",
        spawn=CuboidCfg(
            size=(0.2, _FRONT_Y, 1.0),   # spawn-side end wall (x = -5)
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-5.1, 0.0, 0.5)),
    )
    corridor_wall_back = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CorridorWallBack",
        spawn=CuboidCfg(
            size=(0.2, _FRONT_Y, 1.0),   # goal-side end wall (x = +5)
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(5.1, 0.0, 0.5)),
    )

    # ── Obstacle cylinder (sine-wave motion) ──────────────
    obstacle_cylinder = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ObstacleCylinder",
        spawn=CylinderCfg(
            radius=0.15, height=1.5,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 1.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.75)),
    )

    # ── Obstacle cubes (3 static obstacles) ───────────────
    obstacle_cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ObstacleCube",
        spawn=CuboidCfg(
            size=(0.5, 0.5, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 1.0, 0.5)),
    )
    obstacle_cube_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ObstacleCube2",
        spawn=CuboidCfg(
            size=(0.5, 0.5, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, -1.0, 0.5)),
    )
    obstacle_cube_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ObstacleCube3",
        spawn=CuboidCfg(
            size=(0.5, 0.5, 1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.8, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-1.0, -1.0, 0.5)),
    )

    # ── Robot ─────────────────────────────────────────────
    turtlebot3_burger = ArticulationCfg(
        prim_path=robot_prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/lars/isaaclab/IsaacLab/source/workspace/turtlebot3nav/world/turtlebot3_burger.usda",
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-2.0, -2.0, 0.0),
        ),
        actuators={
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=["wheel_left_joint", "wheel_right_joint"],
                velocity_limit=C.robot.velocity_limit,
                stiffness=0.0,
                damping=1e5,
            ),
        },
    )

    contact_sensor = ContactSensorCfg(
        prim_path=robot_prim_path + "/base_footprint",
        update_period=0.0,
        history_length=3,
        debug_vis=False,
    )

    # ── Light ──────────────────────────────────────────────
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=DistantLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0)),
    )

    # ── LiDAR ─────────────────────────────────────────────
    lidar_cfg = MultiMeshRayCasterCfg(
        prim_path=robot_prim_path + "/base_footprint/base_link/base_scan",
        debug_vis=C.lidar.debug_vis,
        update_period=C.lidar.update_period,
        pattern_cfg=LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(0.0, 360.0),
            horizontal_res=C.lidar.horizontal_res,
        ),
        mesh_prim_paths=[
            *[MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr=f"{{ENV_REGEX_NS}}/Wall_{i}", track_mesh_transforms=True
            ) for i in range(4)],
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/TargetCylinder1", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/TargetCylinder2", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/DecoyCylinder1", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/DecoyCylinder2", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/ObstacleCylinder", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/ObstacleCube", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/ObstacleCube2", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/ObstacleCube3", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorWallLeft", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorWallRight", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorWallFront", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorWallBack", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorCube1", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorCube2", track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/CorridorCube3", track_mesh_transforms=True,
            ),
        ],
    )