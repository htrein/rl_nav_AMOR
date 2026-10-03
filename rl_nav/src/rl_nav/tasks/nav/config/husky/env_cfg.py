import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg

import rl_nav.tasks.nav.mdp as mdp
from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityActionCfg
from .husky_cfg import HUSKY_CFG


@configclass
class NavPhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=64,
            nconmax=64,
            cone="pyramidal",
            impratio=5,
            integrator="implicitfast",
        ),
        num_substeps=4,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class NavSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(30.0, 30.0)),
    )
    robot: ArticulationCfg = HUSKY_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.SphereCfg(
            radius=0.15,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 2.0, 0.15)),
    )

    lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.4)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=10.0,
        ),
        max_distance=4.0,
        mesh_prim_paths=["/World/ground"],
        debug_vis=False,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


@configclass
class ActionsCfg:
    diff_drive = DifferentialDriveVelocityActionCfg(
        asset_name="robot",
        wheel_left_joint_name=".*left_wheel.*",
        wheel_right_joint_name=".*right_wheel.*",
        wheel_radius=0.165,
        wheel_base=0.54,
        min_linear_velocity=-0.2,
        max_linear_velocity=1.0,
        max_angular_velocity=2.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        target_rel = ObsTerm(func=mdp.target_position_in_robot_frame)
        target_dist_head = ObsTerm(func=mdp.target_distance_and_heading)
        base_vel = ObsTerm(func=mdp.base_lin_ang_vel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)
        lidar = ObsTerm(func=mdp.lidar_distances)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )

    reset_target = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target"),
            "pose_range": {"x": (1.5, 2.5), "y": (-1.5, 1.5)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    progress = RewTerm(func=mdp.progress_toward_target, weight=5.0)
    forward_vel = RewTerm(func=mdp.forward_velocity_reward, weight=1.0)
    target_reached = RewTerm(func=mdp.target_reached_bonus, weight=2.0)
    heading_penalty = RewTerm(func=mdp.heading_alignment_penalty, weight=-0.5)
    spin_penalty = RewTerm(func=mdp.angular_velocity_penalty, weight=-0.1)
    safety_penalty = RewTerm(func=mdp.obstacle_safety_penalty, weight=-1.5)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    alive = RewTerm(func=mdp.is_alive, weight=0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    target_reached = DoneTerm(func=mdp.target_reached, time_out=False)


@configclass
class HuskyNavEnvCfg(ManagerBasedRLEnvCfg):
    scene: NavSceneCfg = NavSceneCfg(num_envs=64, env_spacing=4.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 15
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(4.0, 4.0, 3.5), lookat=(0.0, 0.0, 0.0))
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physics = NavPhysicsCfg()
