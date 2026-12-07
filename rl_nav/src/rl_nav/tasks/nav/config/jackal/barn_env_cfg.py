from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Adaptacao procedural do benchmark BARN (300 mundos gerados por automatos
# celulares) para validacao e treinamento paralelizado em GPU no Isaac Lab.
#
# Referencias Oficiais:
# - Perille, D., Truong, A., Xiao, X., & Stone, P., "Benchmarking Metric Ground
#   Navigation", IEEE SSRR 2020.
# - Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", IEEE ICRA 2021.
# ==============================================================================

import math

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

import rl_nav.tasks.nav.mdp as mdp
from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityActionCfg
from rl_nav.tasks.nav.barn_loader import (
    BARN_CYLINDER_HEIGHT,
    BARN_CYLINDER_RADIUS,
    BARN_GOAL_XY,
    BARN_START_XY,
    BARN_TEST_WORLDS,
    BARN_TRAIN_WORLDS,
    MAX_BARN_CYLINDERS,
    NUM_BARN_WORLDS,
    PARKED_Z,
    default_parked_xy,
)

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg

from .env_cfg import (
    ActionsCfg,
    MOPPOObservationsCfg,
    NavPhysicsCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)
from .agents.moppo_cfg import BARN_OBJECTIVE_TERM_MAPPING
from .jackal_cfg import JACKAL_CFG


# Curriculo de dificuldade ate a iteracao 1250 (64 passos por ambiente por iteracao); o treino final tem 3500.
CURRICULUM_STEPS = 80_000
WHEEL_FRICTION_RANGE = (0.5, 1.25)
PAYLOAD_MASS_RANGE_KG = (0.0, 5.0)


@configclass
class BarnPhysicsCfg(NavPhysicsCfg):
    """Configuracao fisica MJWarp dimensionada para arenas BARN com ate 209 cilindros."""

    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            cone="pyramidal",
            impratio=5,
            integrator="implicitfast",
            iterations=100,
            ls_iterations=50,
            nconmax=256,
            njmax=512,
        ),
        default_shape_cfg=NewtonShapeCfg(gap=0.001),
        num_substeps=4,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class BarnNavSceneCfg(InteractiveSceneCfg):
    """Cena procedural para os 300 mundos estaticos do benchmark BARN (escala 1.0x Jackal)."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(200.0, 200.0),
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=0.60,
                dynamic_friction=0.50,
                restitution=0.0,
            ),
        ),
    )

    robot: ArticulationCfg = JACKAL_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(BARN_START_XY[0], BARN_START_XY[1], 0.08),
            rot=(0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)),
            joint_pos={
                "front_left_wheel_joint": 0.0,
                "front_right_wheel_joint": 0.0,
                "rear_left_wheel_joint": 0.0,
                "rear_right_wheel_joint": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
    )

    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.SphereCfg(
            radius=0.20,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 0.2)),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(BARN_GOAL_XY[0], BARN_GOAL_XY[1], 0.20)),
    )

    # Paredes de contencao identicas ao perimetro de cilindros de world_writer.py (BARN)
    wall_back = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall_Back",
        spawn=sim_utils.CuboidCfg(
            size=(4.50, 0.15, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.38, 0.72)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -6.425, 0.5)),
    )

    wall_left = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall_Left",
        spawn=sim_utils.CuboidCfg(
            size=(0.15, 9.60, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.38, 0.72)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-2.175, -1.70, 0.5)),
    )

    wall_right = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall_Right",
        spawn=sim_utils.CuboidCfg(
            size=(0.15, 9.60, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.38, 0.72)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.175, -1.70, 0.5)),
    )

    lidar = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.40)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-135.0, 135.0),
            horizontal_res=270.0 / 719.0,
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

    def __post_init__(self) -> None:
        super().__post_init__()
        cyl_spawn = sim_utils.CylinderCfg(
            radius=BARN_CYLINDER_RADIUS,
            height=BARN_CYLINDER_HEIGHT,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.65, 0.20, 0.20)),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        )
        for i in range(MAX_BARN_CYLINDERS):
            px, py = default_parked_xy(i)
            setattr(
                self,
                f"barn_cyl_{i}",
                AssetBaseCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/BarnCyl_{i}",
                    spawn=cyl_spawn,
                    init_state=AssetBaseCfg.InitialStateCfg(pos=(px, py, PARKED_Z)),
                ),
            )


@configclass
class BarnEventCfg:
    """Eventos de reset para posicionamento no BARN e carga dos cilindros."""

    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.8, 0.8), "y": (-0.2, 1.0), "yaw": (-0.35, 0.35)},
            "velocity_range": {},
        },
    )

    reset_target = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("target"),
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0)},
            "velocity_range": {},
        },
    )

    reset_barn_obstacles = EventTerm(
        func=mdp.reset_barn_world,
        mode="reset",
        params={
            "world_ids": BARN_TRAIN_WORLDS,
            "curriculum_steps": CURRICULUM_STEPS,
        },
    )

    # Randomizacao da dinamica (Peng et al., ICRA 2018: massa e atrito): atrito das rodas na faixa usada pelo
    # legged_gym (Rudin et al., CoRL 2021) e carga extra na base dentro do payload do Jackal.
    wheel_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*wheel.*"),
            "static_friction_range": WHEEL_FRICTION_RANGE,
            "dynamic_friction_range": WHEEL_FRICTION_RANGE,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    payload_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": PAYLOAD_MASS_RANGE_KG,
            "operation": "add",
        },
    )


@configclass
class BarnMOPPOEventCfg(BarnEventCfg):
    sample_preference = EventTerm(
        func=mdp.sample_preference_vector,
        mode="reset",
        params={
            "alpha": (1.0, 1.0, 1.0),
            "sampling_mode": "dirichlet",
        },
    )


@configclass
class BarnObservationsCfg(ObservationsCfg):
    """Observacoes com historico da ultima acao, objetivo local online (move_base) e critico assimetrico."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        lidar = ObsTerm(func=mdp.lidar_distances, params={"max_range": 2.0})
        last_action = ObsTerm(func=mdp.last_action)
        local_goal = ObsTerm(func=mdp.online_local_goal_in_robot_frame)
        commanded_twist = ObsTerm(func=mdp.commanded_twist_history)

    @configclass
    class CriticCfg(ObsGroup):
        privileged_path = ObsTerm(func=mdp.privileged_reference_path_critic_features)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class BarnMOPPOObservationsCfg(BarnObservationsCfg):
    """Observacoes BARN condicionadas pelo vetor de preferencia de Pareto w."""

    @configclass
    class PolicyCfg(BarnObservationsCfg.PolicyCfg):
        preference = ObsTerm(func=mdp.preference_vector)

    policy: PolicyCfg = PolicyCfg()


@configclass
class BarnRewardsCfg(RewardsCfg):
    """Termos de recompensa calibrados para passagens estreitas e contorno real do Clearpath Jackal no BARN."""

    progress = RewTerm(func=mdp.local_goal_progress, weight=8.0)
    forward_vel = RewTerm(func=mdp.local_goal_forward_velocity, weight=1.5)
    heading_penalty = RewTerm(func=mdp.local_goal_heading_penalty, weight=-1.5)
    target_reached = RewTerm(func=mdp.target_reached_bonus, params={"threshold": 0.35}, weight=150.0)
    # Pesos relativos de r_smooth do robo no AMOR (Alegre et al., SIGGRAPH 2025, Tab. 1): 1,5 e 0,45.
    command_rate = RewTerm(func=mdp.command_rate_l2, weight=-1.5)
    command_second_difference = RewTerm(func=mdp.command_second_difference_l2, weight=-0.45)
    # Suavidade herdada de RewardsCfg, substituida pelos dois termos acima (o RewardManager ignora termos None).
    spin_penalty = None
    action_rate = None
    safety_penalty = RewTerm(
        func=mdp.action_conditioned_safety_penalty,
        params={"safety_margin": 0.25, "horizon_s": 0.8, "num_samples": 4},
        weight=-0.8,
    )
    collision_penalty = RewTerm(
        func=mdp.failure_terminated,
        weight=-120.0,
    )
    speed_near_obstacle_penalty = RewTerm(
        func=mdp.excess_speed_near_obstacle_penalty,
        params={"safety_margin": 0.45, "min_safe_speed": 0.25, "max_safe_speed": 1.0, "critical_clearance": 0.05},
        weight=-3.0,
    )
    stagnation_penalty = RewTerm(
        func=mdp.StagnationPenalty,
        params={"window_steps": 75, "min_displacement": 0.12},
        weight=-0.50,
    )
    alive = RewTerm(func=mdp.is_alive, weight=-0.15)


@configclass
class BarnTerminationsCfg(TerminationsCfg):
    """Terminacoes calibradas para a geometria fisica retangular do Clearpath Jackal (0.43 m x 0.508 m) no BARN."""

    # 0,35 m e escolha propria; o run.py oficial do BARN considera chegada a 1 m do alvo.
    target_reached = DoneTerm(func=mdp.target_reached, params={"threshold": 0.35}, time_out=False)
    collision = DoneTerm(
        func=mdp.obstacle_collision,
        params={"collision_threshold": 0.00, "use_footprint_clearance": True},
        time_out=False,
    )


@configclass
class BarnActionsCfg(ActionsCfg):
    """Acoes de navegacao no envelope cinematico realista do Clearpath Jackal no BARN (RL puro)."""

    diff_drive = DifferentialDriveVelocityActionCfg(
        asset_name="robot",
        wheel_left_joint_name=".*left_wheel.*",
        wheel_right_joint_name=".*right_wheel.*",
        wheel_radius=0.098,
        wheel_base=0.3755,
        min_linear_velocity=0.0,
        # Sem fonte oficial para 1,0 m/s: o jackal_navigation usa 0,5 m/s e a especificacao do Jackal e 2,0 m/s
        # (ver DIARIO_TREINOS e as limitacoes no README).
        max_linear_velocity=1.0,
        max_angular_velocity=1.5,
        max_linear_acceleration=1.5,
        max_angular_acceleration=2.5,
        enable_dwa_filter=False,
        enable_recovery=False,
        recovery_stall_thresh_s=0.5,
        recovery_backup_duration_s=1.8,
        recovery_backup_vel=-0.25,
    )


@configclass
class JackalBarnEnvCfg(ManagerBasedRLEnvCfg):
    """Ambiente de navegacao Clearpath Jackal no benchmark BARN (300 mundos)."""

    scene: BarnNavSceneCfg = BarnNavSceneCfg(num_envs=128, env_spacing=18.0)
    observations: BarnObservationsCfg = BarnObservationsCfg()
    actions: BarnActionsCfg = BarnActionsCfg()
    events: BarnEventCfg = BarnEventCfg()
    rewards: BarnRewardsCfg = BarnRewardsCfg()
    terminations: BarnTerminationsCfg = BarnTerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 50.0
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.0, -7.5, 6.5), lookat=(0.0, 1.0, 0.0))
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physics = BarnPhysicsCfg()


@configclass
class JackalBarnMOPPOEnvCfg(JackalBarnEnvCfg):
    """Ambiente multiobjetivo MOPPO para o Clearpath Jackal no benchmark BARN."""

    observations: BarnMOPPOObservationsCfg = BarnMOPPOObservationsCfg()
    events: BarnMOPPOEventCfg = BarnMOPPOEventCfg()


@configclass
class JackalBarnPPOEnvCfg(JackalBarnEnvCfg):
    """Baseline PPO: recompensa vetorial do MOPPO escalarizada com pesos medios fixos w_i = 1/m.

    E a comparacao do AMOR (Alegre et al., SIGGRAPH 2025, Sec. 7.2). Cada termo recebe seu peso vezes a
    media, entre os objetivos, da escala previa com que entra em cada um (zero onde nao entra).
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        mapping = BARN_OBJECTIVE_TERM_MAPPING
        for name in self.rewards.__dict__:
            term = getattr(self.rewards, name)
            if not isinstance(term, RewTerm):
                continue
            scales = [objective_terms.get(name, 0.0) for objective_terms in mapping.values()]
            if not any(scales):
                raise ValueError(
                    f"Termo de recompensa '{name}' nao entra em nenhum objetivo de BARN_OBJECTIVE_TERM_MAPPING."
                )
            term.weight *= sum(scales) / len(mapping)
