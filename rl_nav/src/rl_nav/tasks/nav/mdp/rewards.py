from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUIÇÃO E ORIGEM DOS TERMOS MATEMÁTICOS:
# Os termos analíticos de progresso vetorial, penalidade de desalinhamento (heading)
# e penalidade de rotação pura (spin) foram adaptados da formulação de navegação
# desenvolvida pelo Robotic Systems Lab (RSL) da ETH Zurich.
#
# Referências:
# - RSL Nav-Suite / ANYmal Navigation (ETH Zurich): https://github.com/leggedrobotics
# - Miki et al., "Learning robust autonomous navigation on challenging terrain",
#   Science Robotics 2022.
# ==============================================================================

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import RayCaster
from isaaclab.managers import SceneEntityCfg


def progress_toward_target(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Recompensa por avanço real em direção à meta: proj_v = v_robot . unit_vec(target - robot). Zero se parado."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
    dist = torch.norm(pos_diff_w, dim=-1, keepdim=True) + 1e-6
    unit_to_target = pos_diff_w / dist
    lin_vel_w = robot.data.root_lin_vel_w.torch[:, :2]
    res = torch.sum(lin_vel_w * unit_to_target, dim=-1)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def target_distance_exp(
    env: ManagerBasedRLEnv,
    std: float = 2.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Recompensa contínua baseada na proximidade euclidiana ao alvo: exp(-d / std)."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2], dim=-1)
    res = torch.exp(-dist / std)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def target_reached_bonus(
    env: ManagerBasedRLEnv,
    threshold: float = 0.35,
    bonus: float = 20.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Bônus significativo por alcançar a vizinhança da meta."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2], dim=-1)
    res = torch.where(dist < threshold, bonus, 0.0)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def heading_alignment_penalty(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Penalidade quando o robô não aponta para o alvo: 1 - cos(theta). Zero quando perfeitamente alinhado."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
    pos_diff_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, pos_diff_w)
    heading_angle = torch.atan2(pos_diff_b[:, 1], pos_diff_b[:, 0])
    res = 1.0 - torch.cos(heading_angle)
    return torch.nan_to_num(res, nan=1.0, posinf=1.0, neginf=0.0)


def forward_velocity_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Incentiva velocidade linear quando a dianteira estiver apontada para a meta: v_x * clamp(cos(theta), min=0)."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
    pos_diff_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, pos_diff_w)
    heading_angle = torch.atan2(pos_diff_b[:, 1], pos_diff_b[:, 0])
    alignment = torch.clamp(torch.cos(heading_angle), min=0.0)
    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)
    res = lin_vel_x * alignment
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def angular_velocity_penalty(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penaliza giros excessivos no próprio eixo."""
    robot: Articulation = env.scene[robot_cfg.name]
    ang_vel_z = robot.data.root_ang_vel_b.torch[:, 2]
    res = torch.square(ang_vel_z)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def obstacle_safety_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 0.80,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
) -> torch.Tensor:
    """Penalidade proporcional à aproximação perigosa de obstáculos detectados pelo LiDAR."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)
    penetration = torch.clamp(safety_margin - min_dist, min=0.0)
    res = torch.square(penetration / safety_margin)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def speed_near_obstacle_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalidade pela velocidade linear frontal ao transitar proximo a obstaculos (DWA / ISO 3691-4).

    Modula a penalidade proporcionalmente a velocidade frontal positiva do robo e a
    proximidade de qualquer obstaculo dentro da margem de desaceleracao.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)

    proximity = torch.clamp(1.0 - min_dist / safety_margin, min=0.0, max=1.0)
    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)

    res = lin_vel_x * proximity
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)

