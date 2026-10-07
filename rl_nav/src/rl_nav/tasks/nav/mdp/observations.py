from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from typing import TYPE_CHECKING
if TYPE_CHECKING:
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
    normalize: bool = True,
) -> torch.Tensor:
    """Leituras de distância dos raios do LiDAR, normalizadas para [0, 1]."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    max_d = sensor.cfg.max_distance
    dist = torch.nan_to_num(dist, nan=max_d, posinf=max_d)
    dist = torch.clamp(dist, min=0.0, max=max_d)
    if normalize:
        dist = dist / max_d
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
