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
from isaaclab.sensors import ContactSensorCfg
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
            cone="pyramidal",
            impratio=5,
            integrator="implicitfast",
            iterations=100,
            ls_iterations=50,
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
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 2.0, 0.15)),
    )

    # Paredes laterais delimitando o trecho de corredor confinado (-1.5m a 2.0m em X, largura 2.6m)
    wall_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall_Left",
        spawn=sim_utils.CuboidCfg(
            size=(3.6, 0.15, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.5)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, 1.3, 0.5)),
    )

    wall_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall_Right",
        spawn=sim_utils.CuboidCfg(
            size=(3.6, 0.15, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.5)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.3, -1.3, 0.5)),
    )

    # 4 Obstáculos cilíndricos com posições randomizadas proceduralmente
    obstacle_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_1",
        spawn=sim_utils.CylinderCfg(
            radius=0.22,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.8)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.5, 0.5)),
    )

    obstacle_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_2",
        spawn=sim_utils.CylinderCfg(
            radius=0.22,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.8)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, -0.5, 0.5)),
    )

    obstacle_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_3",
        spawn=sim_utils.CylinderCfg(
            radius=0.22,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.8)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.8, 0.0, 0.5)),
    )

    obstacle_4 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_4",
        spawn=sim_utils.CylinderCfg(
            radius=0.22,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.8)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.8, 1.0, 0.5)),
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

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=False,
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
            "pose_range": {"x": (-1.2, -0.4), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )

    reset_target = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target"),
            "pose_range": {"x": (3.0, 4.2), "y": (-1.8, 1.8)},
            "velocity_range": {},
        },
    )

    reset_obstacle_1 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("obstacle_1"),
            "pose_range": {"x": (0.3, 0.9), "y": (0.25, 0.75)},
            "velocity_range": {},
        },
    )

    reset_obstacle_2 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("obstacle_2"),
            "pose_range": {"x": (0.3, 0.9), "y": (-0.75, -0.25)},
            "velocity_range": {},
        },
    )

    reset_obstacle_3 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("obstacle_3"),
            "pose_range": {"x": (1.4, 2.2), "y": (-0.5, 0.5)},
            "velocity_range": {},
        },
    )

    reset_obstacle_4 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("obstacle_4"),
            "pose_range": {"x": (2.4, 3.4), "y": (-1.6, 1.6)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    progress = RewTerm(func=mdp.progress_toward_target, weight=5.0)
    forward_vel = RewTerm(func=mdp.forward_velocity_reward, weight=1.0)
    target_reached = RewTerm(func=mdp.target_reached_bonus, params={"threshold": 0.35}, weight=5.0)
    heading_penalty = RewTerm(func=mdp.heading_alignment_penalty, weight=-1.5)
    spin_penalty = RewTerm(func=mdp.angular_velocity_penalty, weight=-0.1)
    safety_penalty = RewTerm(func=mdp.obstacle_safety_penalty, params={"safety_margin": 0.80}, weight=-2.0)
    speed_near_obstacle_penalty = RewTerm(
        func=mdp.speed_near_obstacle_penalty,
        params={"safety_margin": 1.0},
        weight=-1.5,
    )
    collision_penalty = RewTerm(
        func=mdp.is_terminated_term,
        params={"term_keys": ["collision", "impact", "root_height"]},
        weight=-125.0,
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    alive = RewTerm(func=mdp.is_alive, weight=0.05)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    target_reached = DoneTerm(func=mdp.target_reached, params={"threshold": 0.35}, time_out=False)
    collision = DoneTerm(func=mdp.obstacle_collision, params={"collision_threshold": 0.52}, time_out=False)
    root_height = DoneTerm(func=mdp.root_height_limits, params={"min_height": 0.12, "max_height": 0.20}, time_out=False)
    impact = DoneTerm(func=mdp.wheel_impact_force, params={"threshold": 600.0}, time_out=False)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(30.0)}, time_out=False)


@configclass
class HuskyNavEnvCfg(ManagerBasedRLEnvCfg):
    scene: NavSceneCfg = NavSceneCfg(num_envs=64, env_spacing=10.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 25
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(4.0, 4.0, 3.5), lookat=(0.0, 0.0, 0.0))
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physics = NavPhysicsCfg()


@configclass
class MOPPOObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        preference = ObsTerm(func=mdp.preference_vector)

    policy: PolicyCfg = PolicyCfg()


@configclass
class MOPPOEventCfg(EventCfg):
    sample_preference = EventTerm(
        func=mdp.sample_preference_vector,
        mode="reset",
        params={"alpha": (1.0, 1.0, 1.0)},
    )


@configclass
class HuskyNavMOPPOEnvCfg(HuskyNavEnvCfg):
    """Configuração de ambiente multiobjetivo MOPPO condicionada ao vetor de preferências w in Delta^K."""

    observations: MOPPOObservationsCfg = MOPPOObservationsCfg()
    events: MOPPOEventCfg = MOPPOEventCfg()
