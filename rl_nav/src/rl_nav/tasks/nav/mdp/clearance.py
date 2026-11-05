from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Folga minima (clearance) analitica entre o retangulo do chassi do Clearpath
# Jackal (508 mm x 430 mm) e os impactos do sensor LiDAR calculada via Signed
# Distance Function (SDF) 2D.
#
# Referencias:
# - Clearpath Robotics, "Jackal UGV User Manual", especificacoes tecnicas de
#   dimensao: comprimento 508 mm (meio-comprimento = 0.254 m), largura 430 mm
#   (meia-largura = 0.215 m).
# - Quilez, I., "2D distance functions", signed distance to a box:
#   d = length(max(abs(p) - b, 0.0)) + min(max(abs(p).x - b.x, abs(p).y - b.y), 0.0).
# ==============================================================================

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import RayCaster

JACKAL_HALF_LENGTH_M = 0.254
JACKAL_HALF_WIDTH_M = 0.215


def _footprint_clearance_from_body_hits(
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    half_length: float,
    half_width: float,
) -> torch.Tensor:
    dx = torch.abs(x_b) - half_length
    dy = torch.abs(y_b) - half_width
    clamped_d = torch.clamp(torch.stack([dx, dy], dim=-1), min=0.0)
    outside = torch.norm(clamped_d, dim=-1)
    inside = torch.clamp(torch.maximum(dx, dy), max=0.0)
    return outside + inside


def compute_lidar_clearance_to_footprint(
    sensor: RayCaster,
    robot: Articulation,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
) -> torch.Tensor:
    """Calcula a menor folga euclidiana dos impactos de LiDAR ate o retangulo do chassi.

    Retorna tensor shape (num_envs,) com a folga em metros. Valores <= 0 indicam penetracao
    ou contato com a carcaça fisica do robo. Raios sem retorno valido sao ignorados.
    """
    ray_hits_w = sensor.data.ray_hits_w.torch if hasattr(sensor.data.ray_hits_w, "torch") else sensor.data.ray_hits_w
    pos_w = sensor.data.pos_w.torch if hasattr(sensor.data.pos_w, "torch") else sensor.data.pos_w
    sensor_pos_w = pos_w.unsqueeze(1)
    ray_range = torch.norm(ray_hits_w - sensor_pos_w, dim=-1)
    valid = ray_range < (sensor.cfg.max_distance - 0.05)

    num_envs, num_rays, _ = ray_hits_w.shape
    r_pos = robot.data.root_pos_w.torch if hasattr(robot.data.root_pos_w, "torch") else robot.data.root_pos_w
    robot_pos_w = r_pos[:, :3].unsqueeze(1)
    diff_w = ray_hits_w - robot_pos_w

    r_quat = robot.data.root_quat_w.torch if hasattr(robot.data.root_quat_w, "torch") else robot.data.root_quat_w
    robot_quat_w = r_quat.unsqueeze(1).expand(-1, num_rays, -1).contiguous()
    diff_b = math_utils.quat_apply_inverse(robot_quat_w.view(-1, 4), diff_w.view(-1, 3)).view(num_envs, num_rays, 3)

    x_b = diff_b[..., 0]
    y_b = diff_b[..., 1]
    clearance = _footprint_clearance_from_body_hits(x_b, y_b, half_length, half_width)

    clearance = torch.where(valid, clearance, torch.full_like(clearance, float("inf")))
    min_clearance, _ = torch.min(clearance, dim=-1)
    return min_clearance


def compute_projected_footprint_clearance(
    sensor: RayCaster,
    robot: Articulation,
    linear_vel: torch.Tensor,
    angular_vel: torch.Tensor,
    horizon_s: float = 1.0,
    num_samples: int = 5,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
) -> torch.Tensor:
    """Folga minima da pegada retangular ao longo do arco (v, omega) comandado.

    Integra o modelo de uniciclo a twist constante para K = num_samples poses futuras,
    separadas por horizon_s / num_samples, e calcula a folga da pegada contra os impactos
    atuais do LiDAR (mundo estatico). Retorna (num_envs, K + 1), incluindo a pose atual.

    A folga e avaliada para cada pose futura sem exigir a desaceleracao de frenagem
    a_b do controlador oficial: o horizonte curto e a comparacao contra a pose atual
    capturam o risco de aproximacao e de varredura da pegada sem inventar esse parametro.
    """
    ray_hits_w = sensor.data.ray_hits_w.torch
    sensor_pos_w = sensor.data.pos_w.torch.unsqueeze(1)
    ray_range = torch.norm(ray_hits_w - sensor_pos_w, dim=-1)
    valid = ray_range < (sensor.cfg.max_distance - 0.05)

    hits_xy = ray_hits_w[..., :2]
    robot_pos = robot.data.root_pos_w.torch[:, :2]
    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w.torch)[2]

    dt = horizon_s / num_samples
    pos_x, pos_y = robot_pos[:, 0], robot_pos[:, 1]
    clearances = []

    for sample_idx in range(num_samples + 1):
        if sample_idx > 0:
            delta_yaw = angular_vel * dt
            small_turn = angular_vel.abs() < 1e-6
            safe_w = torch.where(small_turn, torch.ones_like(angular_vel), angular_vel)
            x_arc = (linear_vel / safe_w) * (torch.sin(yaw + delta_yaw) - torch.sin(yaw))
            y_arc = (linear_vel / safe_w) * (torch.cos(yaw) - torch.cos(yaw + delta_yaw))
            x_line = linear_vel * dt * torch.cos(yaw)
            y_line = linear_vel * dt * torch.sin(yaw)
            pos_x = pos_x + torch.where(small_turn, x_line, x_arc)
            pos_y = pos_y + torch.where(small_turn, y_line, y_arc)
            yaw = yaw + delta_yaw

        dx = hits_xy[..., 0] - pos_x.unsqueeze(-1)
        dy = hits_xy[..., 1] - pos_y.unsqueeze(-1)
        cos_yaw = torch.cos(yaw).unsqueeze(-1)
        sin_yaw = torch.sin(yaw).unsqueeze(-1)
        x_b = cos_yaw * dx + sin_yaw * dy
        y_b = -sin_yaw * dx + cos_yaw * dy

        clearance = _footprint_clearance_from_body_hits(x_b, y_b, half_length, half_width)
        clearance = torch.where(valid, clearance, torch.full_like(clearance, float("inf")))
        min_clearance, _ = torch.min(clearance, dim=-1)
        clearances.append(min_clearance)

    return torch.stack(clearances, dim=-1)


def compute_directional_clearances(
    sensor: RayCaster,
    robot: Articulation,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula as folgas direcionais frontal e lateral do robo a partir do LiDAR.

    Retorna tupla (d_ahead, d_side) com tensores de shape (num_envs,):
    - d_ahead: distancia livre em metros diretamente a frente do parachoque frontal
      no corredor de largura do veiculo. Retorna inf se desimpedido.
    - d_side: menor folga em metros das paredes laterais ate as bordas esquerda e direita
      do chassi. Retorna inf se desimpedido.
    """
    ray_hits_w = sensor.data.ray_hits_w.torch if hasattr(sensor.data.ray_hits_w, "torch") else sensor.data.ray_hits_w
    pos_w = sensor.data.pos_w.torch if hasattr(sensor.data.pos_w, "torch") else sensor.data.pos_w
    sensor_pos_w = pos_w.unsqueeze(1)
    ray_range = torch.norm(ray_hits_w - sensor_pos_w, dim=-1)
    valid = ray_range < (sensor.cfg.max_distance - 0.05)

    num_envs, num_rays, _ = ray_hits_w.shape
    r_pos = robot.data.root_pos_w.torch if hasattr(robot.data.root_pos_w, "torch") else robot.data.root_pos_w
    robot_pos_w = r_pos[:, :3].unsqueeze(1)
    diff_w = ray_hits_w - robot_pos_w

    r_quat = robot.data.root_quat_w.torch if hasattr(robot.data.root_quat_w, "torch") else robot.data.root_quat_w
    robot_quat_w = r_quat.unsqueeze(1).expand(-1, num_rays, -1).contiguous()
    diff_b = math_utils.quat_apply_inverse(robot_quat_w.view(-1, 4), diff_w.view(-1, 3)).view(num_envs, num_rays, 3)

    x_b = diff_b[..., 0]
    y_b = diff_b[..., 1]

    # Pontos a frente no corredor frontal do robo
    is_ahead = valid & (x_b > half_length) & (torch.abs(y_b) <= half_width)
    ahead_dist = torch.where(is_ahead, x_b - half_length, torch.full_like(x_b, float("inf")))
    d_ahead, _ = torch.min(ahead_dist, dim=-1)

    # Pontos nas laterais do chassi
    is_side = valid & (torch.abs(x_b) <= (half_length + 0.05)) & (torch.abs(y_b) > half_width)
    side_dist = torch.where(is_side, torch.abs(y_b) - half_width, torch.full_like(y_b, float("inf")))
    d_side, _ = torch.min(side_dist, dim=-1)

    return d_ahead, d_side
