from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import RayCaster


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
    ate a borda retangular do chassi (Zhang et al., DRL-DCLP, IEEE RA-L 2025).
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
    inflation_radius_m: float = 0.24,
    lookahead_steps: int = 4,
    adaptive_lookahead: bool = True,
    min_lookahead_steps: int = 2,
    max_lookahead_steps: int = 5,
    clearance_low_m: float = 0.10,
    clearance_high_m: float = 0.40,
    anticipate_bottlenecks: bool = True,
    anticipation_horizon_steps: int = 6,
    robot_half_width_m: float = 0.215,
) -> torch.Tensor:
    """Calcula o objetivo local navegavel no frame do robo ao longo da rota de referencia do BARN.

    Inspirado no planejador global/local DWA + A* do APPLR (Xiao et al., ICRA 2021):
    o mapa de custos infla os obstaculos pela geometria fisica do chassi (0.43 m de largura),
    recalculando a rota global online caso o caminho fique obstruido ou o veiculo estagne,
    extraindo o carrot point com lookahead adaptativo e antecipacao de estrangulamentos.
    """
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors

    num_envs = env.num_envs
    robot: Articulation = env.scene[robot_cfg.name]
    dataset = load_barn_dataset_tensors(device=env.device)

    world_ids = getattr(env, "barn_world_ids", None)
    if not isinstance(world_ids, torch.Tensor):
        world_ids = torch.zeros(num_envs, device=env.device, dtype=torch.long)

    active_paths = getattr(env, "_active_global_paths", None)
    cached_world_ids = getattr(env, "_active_world_ids", None)
    if (
        not isinstance(active_paths, torch.Tensor)
        or not isinstance(cached_world_ids, torch.Tensor)
        or not torch.equal(cached_world_ids, world_ids)
        or active_paths.shape != dataset.reference_paths_local[world_ids].shape
    ):
        env._active_global_paths = dataset.reference_paths_local[world_ids].clone()
        env._active_path_clearance = dataset.reference_path_clearance[world_ids].clone()
        env._active_world_ids = world_ids.clone()
        env._barn_stall_duration_s = torch.zeros(num_envs, device=env.device)
        env._barn_replan_timer_s = torch.zeros(num_envs, device=env.device)
    elif not isinstance(getattr(env, "_barn_stall_duration_s", None), torch.Tensor):
        env._barn_stall_duration_s = torch.zeros(num_envs, device=env.device)

    paths = env._active_global_paths
    robot_pos_local = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]

    # Localiza o indice mais proximo na rota A* e desvio lateral
    diff_path = paths - robot_pos_local.unsqueeze(1)
    dist_sq = torch.sum(diff_path * diff_path, dim=-1)
    closest_idx = torch.argmin(dist_sq, dim=-1)
    min_dist_to_path = torch.sqrt(torch.gather(dist_sq, 1, closest_idx.unsqueeze(1)).squeeze(1))

    # Replanejamento Global Dinamico (A* Online) com frequencia 1 Hz (APPLR / move_base)
    step_dt_val = getattr(env, "step_dt", 0.04)
    dt = float(step_dt_val) if isinstance(step_dt_val, (int, float)) else 0.04
    root_lin_vel = getattr(getattr(robot.data, "root_lin_vel_w", None), "torch", None)
    if isinstance(root_lin_vel, torch.Tensor):
        lin_vel = torch.norm(root_lin_vel[:, :2], dim=-1)
    else:
        lin_vel = torch.zeros(num_envs, device=env.device)

    is_stalled = (lin_vel < 0.05) & (robot_pos_local[:, 1] < 5.5) & (robot_pos_local[:, 1] > -3.2)
    env._barn_stall_duration_s = torch.where(
        is_stalled, env._barn_stall_duration_s + dt, torch.zeros_like(env._barn_stall_duration_s)
    )

    if not isinstance(getattr(env, "_barn_replan_timer_s", None), torch.Tensor):
        env._barn_replan_timer_s = torch.zeros(num_envs, device=env.device)
    env._barn_replan_timer_s += dt

    need_replan = (
        (env._barn_replan_timer_s >= 1.0)
        & ((min_dist_to_path > 0.35) | (env._barn_stall_duration_s > 0.5))
        & (robot_pos_local[:, 1] < 5.8)
        & (robot_pos_local[:, 1] > -3.2)
    )

    replan_envs = torch.where(need_replan)[0]
    if len(replan_envs) > 0:
        from rl_nav.tasks.nav.planner import plan_astar_2d

        for e in replan_envs.tolist():
            w_id = int(world_ids[e].item())
            n_cyl = int(dataset.cylinder_counts[w_id].item())
            cyls = dataset.cylinder_positions_local[w_id, :n_cyl, :2].cpu().numpy()
            r_pos = (float(robot_pos_local[e, 0].item()), float(robot_pos_local[e, 1].item()))
            new_path_np = plan_astar_2d(cyls, r_pos, (0.0, 6.5), inflation_radius=inflation_radius_m)
            if new_path_np is not None and len(new_path_np) >= 2:
                print(f"[REPLAN] Mundo {w_id} replanejou a partir de ({r_pos[0]:.2f}, {r_pos[1]:.2f}) -> {len(new_path_np)} pontos")
                new_p_tensor = torch.tensor(new_path_np, device=env.device, dtype=torch.float32)
                max_pts = paths.shape[1]
                if len(new_p_tensor) < max_pts:
                    pad = new_p_tensor[-1:].repeat(max_pts - len(new_p_tensor), 1)
                    resampled_p = torch.cat([new_p_tensor, pad], dim=0)
                else:
                    sub_idx = torch.linspace(0, len(new_p_tensor) - 1, max_pts, device=env.device).long()
                    resampled_p = new_p_tensor[sub_idx]
                paths[e] = resampled_p

                if hasattr(env, "_active_path_clearance") and isinstance(env._active_path_clearance, torch.Tensor):
                    cyl_t = dataset.cylinder_positions_local[w_id, :n_cyl, :2]
                    if n_cyl > 0:
                        d_cyl = torch.min(torch.norm(resampled_p.unsqueeze(1) - cyl_t.unsqueeze(0), dim=-1) - 0.075, dim=1).values
                    else:
                        d_cyl = torch.full((max_pts,), 10.0, device=env.device)
                    d_wall = 1.75 - torch.abs(resampled_p[:, 0])
                    env._active_path_clearance[e] = torch.minimum(d_cyl, d_wall)

            env._barn_replan_timer_s[e] = 0.0
            env._barn_stall_duration_s[e] = 0.0

        diff_path = paths - robot_pos_local.unsqueeze(1)
        dist_sq = torch.sum(diff_path * diff_path, dim=-1)
        closest_idx = torch.argmin(dist_sq, dim=-1)

    # Determina o avanco (lookahead) em passos da rota com antecipacao de gargalos
    if adaptive_lookahead:
        clearance_list = []
        if hasattr(env.scene, "sensors") and sensor_cfg.name in env.scene.sensors:
            from rl_nav.tasks.nav.mdp.clearance import compute_directional_clearances

            sensor = env.scene.sensors[sensor_cfg.name]
            d_ahead, d_side = compute_directional_clearances(sensor, robot)
            clearance_list.append(torch.minimum(d_ahead, d_side))

        if anticipate_bottlenecks:
            if hasattr(env, "_active_path_clearance") and isinstance(env._active_path_clearance, torch.Tensor):
                path_clr = env._active_path_clearance
            elif hasattr(dataset, "reference_path_clearance"):
                path_clr = dataset.reference_path_clearance[world_ids]
            else:
                path_clr = None

            if path_clr is not None:
                max_p_idx = path_clr.shape[1] - 1
                horizon_offsets = torch.arange(
                    anticipation_horizon_steps + 1, device=env.device, dtype=torch.long
                ).unsqueeze(0)
                eval_indices = torch.clamp(closest_idx.unsqueeze(1) + horizon_offsets, max=max_p_idx)
                path_clr_ahead = torch.gather(path_clr, 1, eval_indices)
                min_path_clr = torch.min(path_clr_ahead, dim=-1).values
                net_path_clr = torch.clamp(min_path_clr - robot_half_width_m, min=0.0)
                clearance_list.append(net_path_clr)

        if len(clearance_list) > 0:
            effective_clearance = torch.stack(clearance_list, dim=-1).min(dim=-1).values
        else:
            effective_clearance = torch.full((num_envs,), clearance_high_m, device=env.device)

        ratio = ((effective_clearance - clearance_low_m) / (clearance_high_m - clearance_low_m)).clamp(0.0, 1.0)

        # Antecipacao de curvatura da rota (reduz lookahead antes de curvas fechadas para a rede desacelerar naturalmente)
        if paths is not None and paths.shape[1] > 2:
            max_p_idx = paths.shape[1] - 1
            horizon_offsets = torch.arange(
                anticipation_horizon_steps + 1, device=env.device, dtype=torch.long
            ).unsqueeze(0)
            eval_indices = torch.clamp(closest_idx.unsqueeze(1) + horizon_offsets, max=max_p_idx)
            eval_pts = paths.gather(1, eval_indices.unsqueeze(-1).expand(-1, -1, 2))
            seg_vectors = eval_pts[:, 1:] - eval_pts[:, :-1]
            seg_headings = torch.atan2(seg_vectors[..., 1], seg_vectors[..., 0])
            d_heading = math_utils.wrap_to_pi(seg_headings - seg_headings[:, :1]).abs()
            max_turn = torch.max(d_heading, dim=-1).values
            turn_ratio = torch.clamp(1.0 - (max_turn - 0.35) / 0.8, min=0.0, max=1.0)
            ratio = torch.minimum(ratio, turn_ratio)

        step_advance = torch.round(min_lookahead_steps + ratio * (max_lookahead_steps - min_lookahead_steps)).long()
    else:
        step_advance = torch.full((num_envs,), lookahead_steps, device=env.device, dtype=torch.long)

    max_idx = paths.shape[1] - 1
    target_idx = torch.clamp(closest_idx + step_advance, max=max_idx)

    env_idx = torch.arange(num_envs, device=env.device)
    ref_waypoint = paths[env_idx, target_idx]

    diff_w = torch.cat([ref_waypoint - robot_pos_local, torch.zeros((num_envs, 1), device=env.device)], dim=-1)
    waypoint_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, diff_w)[:, :2]
    res = torch.nan_to_num(waypoint_b, nan=0.0)
    env._barn_cached_local_goal = res
    env._barn_cached_local_goal_w = ref_waypoint
    return res


def local_path_horizon_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    horizon_steps: tuple[int, ...] = (2, 4, 6),
) -> torch.Tensor:
    """Horizonte multi-waypoint egocentrico ao longo da rota global A* (Pokle et al., ICRA 2019; Kastner et al., IROS 2022).

    Retorna tensor (num_envs, 2 * len(horizon_steps)) contendo as coordenadas [x_1, y_1, ..., x_H, y_H]
    dos H waypoints futuros expressos no referencial do robo.
    """
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors

    num_envs = env.num_envs
    robot: Articulation = env.scene[robot_cfg.name]
    dataset = load_barn_dataset_tensors(device=env.device)

    world_ids = getattr(env, "barn_world_ids", None)
    if not isinstance(world_ids, torch.Tensor):
        world_ids = torch.zeros(num_envs, device=env.device, dtype=torch.long)

    active_paths = getattr(env, "_active_global_paths", None)
    if isinstance(active_paths, torch.Tensor) and active_paths.shape == dataset.reference_paths_local[world_ids].shape:
        paths = active_paths
    else:
        paths = dataset.reference_paths_local[world_ids]

    robot_pos_local = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    diff_path = paths - robot_pos_local.unsqueeze(1)
    dist_sq = torch.sum(diff_path * diff_path, dim=-1)
    closest_idx = torch.argmin(dist_sq, dim=-1)

    max_idx = paths.shape[1] - 1
    env_idx = torch.arange(num_envs, device=env.device)
    r_quat = robot.data.root_quat_w.torch

    horizon_b = []
    for step_offset in horizon_steps:
        wp_idx = torch.clamp(closest_idx + int(step_offset), max=max_idx)
        wp_local = paths[env_idx, wp_idx]
        diff_w = torch.cat([wp_local - robot_pos_local, torch.zeros((num_envs, 1), device=env.device)], dim=-1)
        wp_b = math_utils.quat_apply_inverse(r_quat, diff_w)[:, :2]
        horizon_b.append(wp_b)

    res = torch.cat(horizon_b, dim=-1)
    return torch.nan_to_num(res, nan=0.0)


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

    if (
        hasattr(env, "_active_global_paths")
        and env._active_global_paths is not None
        and env._active_global_paths.shape == dataset.reference_paths_local[world_ids].shape
    ):
        paths = env._active_global_paths
    else:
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

