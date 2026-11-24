from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor, RayCaster


FAILURE_TERMS = ("collision", "impact", "root_height", "bad_orientation")


def episode_outcome(termination_manager) -> tuple[torch.Tensor, torch.Tensor]:
    """Classifica o passo atual em (sucesso, falha), mutuamente exclusivos.

    Sucesso tem prioridade quando o alvo e alcancado no mesmo passo de um termo de falha.
    Capotamento (``bad_orientation``) conta como falha, nao como timeout.
    """
    success = termination_manager.get_term("target_reached").clone()
    failure = torch.zeros_like(success)
    for name in FAILURE_TERMS:
        if name in termination_manager.active_terms:
            failure |= termination_manager.get_term(name)
    return success, failure & ~success


def target_reached(
    env: ManagerBasedRLEnv,
    threshold: float = 0.35,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Termina o episódio com sucesso quando o robô alcança o raio da meta."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2], dim=-1)
    return dist < threshold


def obstacle_collision(
    env: ManagerBasedRLEnv,
    collision_threshold: float = 0.52,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    use_footprint_clearance: bool = False,
) -> torch.Tensor:
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    if use_footprint_clearance:
        from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint

        robot: Articulation = env.scene[robot_cfg.name]
        min_clearance = compute_lidar_clearance_to_footprint(sensor, robot)
        return min_clearance <= collision_threshold

    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)
    return min_dist < collision_threshold


def root_height_limits(
    env: ManagerBasedRLEnv,
    min_height: float = 0.12,
    max_height: float = 0.20,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Termina se o robô ultrapassar a faixa de elevação segura (ex: escalando obstáculo ou caindo)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w.torch[:, 2]
    return (z < min_height) | (z > max_height)


def wheel_impact_force(
    env: ManagerBasedRLEnv,
    threshold: float = 600.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Termina se as forças de impacto laterais (plano horizontal X-Y) nas rodas excederem o limiar de colisão."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    h_force = torch.norm(sensor.data.net_forces_w.torch[..., :2], dim=-1)
    return torch.any(h_force > threshold, dim=-1)

