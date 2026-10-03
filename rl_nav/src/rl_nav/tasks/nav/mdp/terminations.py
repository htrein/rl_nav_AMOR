from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

from isaaclab.assets import Articulation, RigidObject
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg


def target_reached(
    env: ManagerBasedRLEnv,
    threshold: float = 0.25,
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
    collision_threshold: float = 0.12,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
) -> torch.Tensor:
    """Termina o episódio em falha se o obstáculo estiver mais próximo que o raio do robô."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)
    return min_dist < collision_threshold
