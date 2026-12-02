from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import RayCaster

# Raio inscrito do footprint de navegacao oficial do Jackal (jackal/jackal, jackal_navigation/params/
# costmap_common_params.yaml): meia-largura 0.165 m + footprint_padding 0.1 m. No costmap_2d do ROS, celulas
# a menos do raio inscrito de um obstaculo sao colisao certa e nao podem estar no caminho do centro do robo.
JACKAL_NAV_INSCRIBED_RADIUS_M = 0.265


def target_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Posição relativa do alvo no referencial do robô (x: frente, y: esquerda)."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
    pos_diff_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, pos_diff_w)
    return torch.nan_to_num(pos_diff_b[:, :2], nan=0.0)


def target_distance_and_heading(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Distância euclidiana e ângulo de orientação relativa (heading error em radianos)."""
    rel_pos_b = target_position_in_robot_frame(env, robot_cfg, target_cfg)
    distance = torch.norm(rel_pos_b, dim=-1, keepdim=True)
    heading = torch.atan2(rel_pos_b[:, 1:2], rel_pos_b[:, 0:1])
    return torch.nan_to_num(torch.cat([distance, heading], dim=-1), nan=0.0)


def lidar_distances(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize: bool = True,
    step: int = 1,
    max_range: float | None = None,
    subtract_footprint: bool = False,
    half_length: float = 0.254,
    half_width: float = 0.215,
) -> torch.Tensor:
    """Leituras de distância dos raios do LiDAR, normalizadas para [0, 1].

    Quando subtract_footprint=True, converte cada alcance radial r_i na folga euclidiana
    ate a borda retangular do chassi.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    ray_hits = sensor.data.ray_hits_w.torch if hasattr(sensor.data.ray_hits_w, "torch") else sensor.data.ray_hits_w
    pos = sensor.data.pos_w.torch if hasattr(sensor.data.pos_w, "torch") else sensor.data.pos_w
    diff = ray_hits - pos.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    effective_max = float(max_range) if max_range is not None else sensor.cfg.max_distance
    dist = torch.nan_to_num(dist, nan=effective_max, posinf=effective_max)

    if subtract_footprint and hasattr(env.scene, "keys") and robot_cfg.name in env.scene.keys():
        from rl_nav.tasks.nav.mdp.clearance import _footprint_clearance_from_body_hits

        robot: Articulation = env.scene[robot_cfg.name]
        r_pos = robot.data.root_pos_w.torch if hasattr(robot.data.root_pos_w, "torch") else robot.data.root_pos_w
        r_quat = robot.data.root_quat_w.torch if hasattr(robot.data.root_quat_w, "torch") else robot.data.root_quat_w
        yaw = math_utils.euler_xyz_from_quat(r_quat)[2]
        dx = ray_hits[..., 0] - r_pos[:, 0:1]
        dy = ray_hits[..., 1] - r_pos[:, 1:2]
        cos_yaw = torch.cos(yaw).unsqueeze(-1)
        sin_yaw = torch.sin(yaw).unsqueeze(-1)
        x_b = cos_yaw * dx + sin_yaw * dy
        y_b = -sin_yaw * dx + cos_yaw * dy

        valid_hit = dist < (sensor.cfg.max_distance - 0.05)
        clearance = _footprint_clearance_from_body_hits(x_b, y_b, half_length, half_width)
        dist = torch.where(valid_hit, torch.clamp(clearance, min=0.0), dist)

    dist = torch.clamp(dist, min=0.0, max=effective_max)
    if step > 1:
        dist = dist[:, ::step]
    if normalize:
        dist = dist / effective_max
    return torch.nan_to_num(dist, nan=1.0)


def base_lin_ang_vel(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocidade linear frontal e velocidade angular de guinada (yaw) no referencial do robô."""
    robot: Articulation = env.scene[robot_cfg.name]
    lin_vel_x = robot.data.root_lin_vel_b.torch[:, 0:1]
    ang_vel_z = robot.data.root_ang_vel_b.torch[:, 2:3]
    return torch.nan_to_num(torch.cat([lin_vel_x, ang_vel_z], dim=-1), nan=0.0)


def joint_vel_rel(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocidade relativa das juntas das rodas protegida contra NaNs."""
    robot: Articulation = env.scene[robot_cfg.name]
    j_vel = robot.data.joint_vel.torch[:, robot_cfg.joint_ids] - robot.data.default_joint_vel.torch[:, robot_cfg.joint_ids]
    return torch.nan_to_num(j_vel, nan=0.0)


def commanded_twist_history(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Comandos (v, omega) aplicados em t e t-1, normalizados pelos limites do controlador (N, 4).

    A recompensa de suavidade de segunda diferenca depende desses dois comandos; sem eles na observacao
    ela dependeria de um estado que a politica nao ve.
    """
    from rl_nav.tasks.nav.mdp.actions import diff_drive_term

    term = diff_drive_term(env)
    if term is None:
        # No ambiente da HLP o termo diferencial e criado depois do ObservationManager, que chama esta
        # funcao uma vez na construcao para medir a dimensao.
        return torch.zeros(env.num_envs, 4, device=env.device)
    scale = torch.tensor([term.v_max, term.w_max], device=env.device)
    return torch.cat([term.processed_actions / scale, term.prev_commands[:, 0] / scale], dim=-1)


def preference_vector(
    env: ManagerBasedRLEnv,
    num_objectives: int = 3,
) -> torch.Tensor:
    """Vetor de preferências de Pareto w in Delta^K (Alegre et al., SIGGRAPH 2025).

    Retorna o vetor de ponderação ativo para cada ambiente vetorizado.
    Caso não tenha sido amostrado previamente, inicializa com pesos uniformes (1/K).
    """
    if not hasattr(env, "preference_vector"):
        return torch.full(
            (env.num_envs, num_objectives),
            1.0 / num_objectives,
            device=env.device,
            dtype=torch.float32,
        )
    return env.preference_vector


def online_local_goal_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    origin_xy: tuple[float, float] = (-2.5, -7.0),
    grid_size: tuple[int, int] = (140, 50),
    resolution_m: float = 0.10,
    inflation_radius_m: float = JACKAL_NAV_INSCRIBED_RADIUS_M,
    horizon_steps: tuple[int, ...] = (5, 10, 15),
    reward_waypoint_index: int = 1,
    replan_period_steps: int = 5,
) -> torch.Tensor:
    """Objetivo local no frame do robo extraido de um costmap 2D construido so pelo LiDAR.

    Segue o arranjo do APPLR (Xu et al., ICRA 2021, Sec. IV-A): o caminho global e calculado
    por Dijkstra sobre o costmap do move_base e o objetivo local fica a cerca de 1 m a frente
    nesse caminho. Alem desse ponto, a observacao traz outros waypoints do mesmo caminho
    (``horizon_steps`` celulas de 0.10 m: ~0.5, 1.0 e 1.5 m) para antecipar curvas, como em
    Pokle et al. (ICRA 2019). As recompensas usam o waypoint ``reward_waypoint_index`` (1 m).
    Retorna (N, 2 * len(horizon_steps)) no frame do robo. O mapa comeca vazio a cada episodio
    (zerado em ``reset_barn_world``) e acumula apenas impactos observados; nenhuma posicao
    ground-truth de obstaculo e usada.

    Como no move_base (parametro ``planner_frequency``), o caminho global e recalculado periodicamente:
    a cada ``replan_period_steps`` chamadas (5 Hz a 25 Hz, escolha propria; a configuracao da Clearpath usa 20 Hz).
    O objetivo local e extraido a cada passo do campo mais recente.
    """
    from rl_nav.tasks.nav.planner import cell_to_xy, descend, distance_field, inflate, mark_hits, xy_to_cell

    num_envs = env.num_envs
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]

    height, width = grid_size
    occ = getattr(env, "_barn_costmap_occupancy", None)
    if not isinstance(occ, torch.Tensor) or occ.shape != (num_envs, height, width):
        occ = torch.zeros((num_envs, height, width), dtype=torch.bool, device=env.device)
        env._barn_costmap_occupancy = occ

    origins = env.scene.env_origins[:, :2]
    ray_hits = sensor.data.ray_hits_w.torch if hasattr(sensor.data.ray_hits_w, "torch") else sensor.data.ray_hits_w
    sensor_pos = sensor.data.pos_w.torch if hasattr(sensor.data.pos_w, "torch") else sensor.data.pos_w
    hits_local = ray_hits[..., :2] - origins.unsqueeze(1)
    ranges = torch.norm(ray_hits - sensor_pos.unsqueeze(1), dim=-1)
    valid = torch.nan_to_num(ranges, nan=math.inf) < (sensor.cfg.max_distance - 0.05)

    mark_hits(occ, hits_local, valid, origin_xy, resolution_m)

    target_pos_local = target.data.root_pos_w.torch[:, :2] - origins
    robot_pos_local = robot.data.root_pos_w.torch[:, :2] - origins
    goal_cells = xy_to_cell(target_pos_local, origin_xy, resolution_m)
    start_cells = xy_to_cell(robot_pos_local, origin_xy, resolution_m)

    dist = getattr(env, "_barn_costmap_dist", None)
    stale = getattr(env, "_barn_costmap_stale", None)
    if not isinstance(dist, torch.Tensor) or dist.shape != occ.shape:
        dist = torch.full(occ.shape, math.inf, device=env.device)
        env._barn_costmap_dist = dist
    if not isinstance(stale, torch.Tensor) or stale.shape != (num_envs,):
        stale = torch.ones(num_envs, dtype=torch.bool, device=env.device)
        env._barn_costmap_stale = stale

    def replan(mask: torch.Tensor) -> None:
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        lethal = inflate(occ[ids], radius_m=inflation_radius_m, resolution_m=resolution_m)
        dist[ids] = distance_field(lethal, goal_cells[ids], resolution_m=resolution_m, start_cells=start_cells[ids])
        stale[ids] = False

    calls = getattr(env, "_barn_costmap_calls", 0)
    if calls % replan_period_steps == 0:
        replan(torch.ones_like(stale))
    env._barn_costmap_calls = calls + 1

    # Ate o primeiro replanejamento apos o reset o mapa esta vazio, e nesse caso o caminho de
    # Dijkstra ate o alvo e a reta; os ambientes sem plano seguem a reta por no maximo 0.16 s.
    no_plan = stale.clone()
    env_idx = torch.arange(num_envs, device=env.device)
    start_row = start_cells[:, 0].clamp(0, height - 1)
    start_col = start_cells[:, 1].clamp(0, width - 1)
    unreachable = torch.isinf(dist[env_idx, start_row, start_col]) & ~no_plan
    if unreachable.any():
        replan(unreachable)
        unreachable = torch.isinf(dist[env_idx, start_row, start_col]) & ~no_plan
    if unreachable.any():
        # Equivale ao clear_costmap_recovery do move_base: descarta o mapa acumulado e
        # mantem apenas a varredura atual quando o robo fica sem caminho ate o alvo.
        occ[unreachable] = False
        mark_hits(occ, hits_local, valid, origin_xy, resolution_m)
        replan(unreachable)
        unreachable = torch.isinf(dist[env_idx, start_row, start_col]) & ~no_plan

    use_straight_line = (unreachable | no_plan).unsqueeze(-1)
    to_target = target_pos_local - robot_pos_local
    target_dir = to_target / torch.norm(to_target, dim=-1, keepdim=True).clamp(min=1e-3)
    zeros = torch.zeros((num_envs, 1), device=env.device)
    cells = start_cells
    previous_steps = 0
    waypoints_local, waypoints_b = [], []
    for steps in horizon_steps:
        cells = descend(dist, cells, num_steps=steps - previous_steps)
        previous_steps = steps
        straight = robot_pos_local + target_dir * (steps * resolution_m)
        waypoint_local = torch.where(use_straight_line, straight, cell_to_xy(cells, origin_xy, resolution_m))
        diff_w = torch.cat([waypoint_local - robot_pos_local, zeros], dim=-1)
        waypoints_local.append(waypoint_local)
        waypoints_b.append(torch.nan_to_num(math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, diff_w)[:, :2], nan=0.0))

    env._barn_cached_local_goal = waypoints_b[reward_waypoint_index]
    env._barn_cached_local_goal_w = waypoints_local[reward_waypoint_index]
    return torch.cat(waypoints_b, dim=-1)


def privileged_reference_path_critic_features(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Features do caminho A* de referência do dataset BARN para o crítico assimétrico (Pinto et al., RSS 2018).

    Retorna tensor (num_envs, 5) com:
    - [0]: Distância restante ao longo do caminho ótimo até a chegada (normalizada por 10 m).
    - [1:3]: Vetor tangente da rota ótima no ponto mais próximo expresso no frame do robô [tx_b, ty_b].
    - [3:5]: Vetor de deslocamento lateral em relação ao ponto mais próximo da rota [dx_b, dy_b].
    """
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors

    dataset = load_barn_dataset_tensors(device=env.device)
    robot: Articulation = env.scene[robot_cfg.name]
    num_envs = env.num_envs

    world_ids = getattr(env, "barn_world_ids", None)
    if not isinstance(world_ids, torch.Tensor):
        world_ids = torch.zeros(num_envs, device=env.device, dtype=torch.long)

    paths = dataset.reference_paths_local[world_ids]
    arclength = dataset.reference_path_arclength[world_ids]
    optimal_length = dataset.optimal_path_lengths[world_ids]

    p_robot = (robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]).unsqueeze(1)
    diff = paths - p_robot
    dist_sq = torch.sum(diff * diff, dim=-1)
    closest_idx = torch.argmin(dist_sq, dim=-1)

    env_idx = torch.arange(num_envs, device=env.device)
    s_closest = arclength[env_idx, closest_idx]
    remaining_dist = torch.clamp((optimal_length - s_closest) / 10.0, min=0.0, max=2.0).unsqueeze(-1)

    closest_diff_xy = diff[env_idx, closest_idx]
    closest_diff_w = torch.cat([closest_diff_xy, torch.zeros((num_envs, 1), device=env.device)], dim=-1)
    offset_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, closest_diff_w)[:, :2]

    next_idx = torch.clamp(closest_idx + 1, max=paths.shape[1] - 1)
    tangent_xy = paths[env_idx, next_idx] - paths[env_idx, closest_idx]
    tangent_norm = torch.norm(tangent_xy, dim=-1, keepdim=True).clamp(min=1e-4)
    tangent_unit = tangent_xy / tangent_norm
    tangent_w = torch.cat([tangent_unit, torch.zeros((num_envs, 1), device=env.device)], dim=-1)
    tangent_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, tangent_w)[:, :2]

    features = torch.cat([remaining_dist, tangent_b, offset_b], dim=-1)
    return torch.nan_to_num(features, nan=0.0)

