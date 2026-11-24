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
    ray_hits_w = sensor.data.ray_hits_w.torch if hasattr(sensor.data.ray_hits_w, "torch") else sensor.data.ray_hits_w
    pos_w = sensor.data.pos_w.torch if hasattr(sensor.data.pos_w, "torch") else sensor.data.pos_w
    sensor_pos_w = pos_w.unsqueeze(1)
    ray_range = torch.norm(ray_hits_w - sensor_pos_w, dim=-1)
    valid = ray_range < (sensor.cfg.max_distance - 0.05)

    hits_xy = ray_hits_w[..., :2]
    r_pos = robot.data.root_pos_w.torch if hasattr(robot.data.root_pos_w, "torch") else robot.data.root_pos_w
    robot_pos = r_pos[:, :2]
    r_quat = robot.data.root_quat_w.torch if hasattr(robot.data.root_quat_w, "torch") else robot.data.root_quat_w
    yaw = math_utils.euler_xyz_from_quat(r_quat)[2]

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


def compute_lateral_clearances(
    sensor: RayCaster,
    robot: Articulation,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
    return_rear: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Calcula as folgas direcionais frontal, lateral esquerda, lateral direita e opcionalmente traseira.

    Retorna tupla (d_ahead, d_left, d_right) ou (d_ahead, d_left, d_right, d_rear) com tensores de shape (num_envs,).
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
    is_ahead = valid & (x_b > half_length) & (torch.abs(y_b) <= (half_width + 0.03))
    ahead_dist = torch.where(is_ahead, x_b - half_length, torch.full_like(x_b, float("inf")))
    d_ahead, _ = torch.min(ahead_dist, dim=-1)

    # Pontos nas laterais do chassi
    in_side_x = valid & (torch.abs(x_b) <= (half_length + 0.05))

    is_left = in_side_x & (y_b > half_width)
    left_dist = torch.where(is_left, y_b - half_width, torch.full_like(y_b, float("inf")))
    d_left, _ = torch.min(left_dist, dim=-1)

    is_right = in_side_x & (y_b < -half_width)
    right_dist = torch.where(is_right, -y_b - half_width, torch.full_like(y_b, float("inf")))
    d_right, _ = torch.min(right_dist, dim=-1)

    if return_rear:
        is_rear = valid & (x_b < -half_length) & (torch.abs(y_b) <= (half_width + 0.03))
        rear_dist = torch.where(is_rear, -x_b - half_length, torch.full_like(x_b, float("inf")))
        d_rear, _ = torch.min(rear_dist, dim=-1)
        return d_ahead, d_left, d_right, d_rear

    return d_ahead, d_left, d_right


def compute_directional_clearances(
    sensor: RayCaster,
    robot: Articulation,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcula as folgas direcionais frontal e lateral do robo a partir do LiDAR.

    Retorna tupla (d_ahead, d_side) com tensores de shape (num_envs,):
    - d_ahead: distancia livre em metros diretamente a frente do parachoque frontal.
    - d_side: menor folga em metros das paredes laterais ate as bordas do chassi.
    """
    d_ahead, d_left, d_right = compute_lateral_clearances(sensor, robot, half_length, half_width)
    d_side = torch.minimum(d_left, d_right)
    return d_ahead, d_side


def filter_admissible_velocities_dwa(
    v_cmd: torch.Tensor,
    w_cmd: torch.Tensor,
    sensor: RayCaster,
    robot: Articulation,
    d_margin: float = 0.03,
    max_lin_acc: float = 2.5,
    crawl_vel: float = 0.40,
    crawl_dist_thresh: float = 0.12,
    tight_w_max: float = 0.35,
    half_length: float = JACKAL_HALF_LENGTH_M,
    half_width: float = JACKAL_HALF_WIDTH_M,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filtra velocidades comandadas (v, w) para o subespaco de velocidades admissiveis (DWA).

    Embasamento Teorico:
    - Fox, Burgard & Thrun (1997), 'The Dynamic Window Approach to Collision Avoidance',
      IEEE Robotics & Automation Magazine: subespaco V_a com frenagem maxima sob a_max.
    - Xiao et al. (APPLR, ICRA 2021): garantia analitica de descarte de trajetorias em colisao.
    """
    d_ahead, d_left, d_right, d_rear = compute_lateral_clearances(
        sensor, robot, half_length, half_width, return_rear=True
    )
    d_side = torch.minimum(d_left, d_right)

    # 1. Distancia de frenagem frontal sob desaceleracao max_lin_acc (Fox et al. 1997)
    free_ahead = torch.clamp(d_ahead - d_margin, min=0.0)
    v_stop = torch.sqrt(2.0 * max_lin_acc * free_ahead)
    v = torch.where(v_cmd > 0.0, torch.minimum(v_cmd, v_stop), v_cmd)

    # 1b. Distancia de frenagem traseira sob desaceleracao max_lin_acc para marcha a re
    free_rear = torch.clamp(d_rear - d_margin, min=0.0)
    v_stop_rear = -torch.sqrt(2.0 * max_lin_acc * free_rear)
    v = torch.where(v < 0.0, torch.maximum(v, v_stop_rear), v)

    # 2. Velocidade de navegacao cuidadosa em passagens estreitas
    is_tight = d_side < crawl_dist_thresh
    v_crawl_target = crawl_vel * torch.clamp(d_side / max(crawl_dist_thresh, 1e-4), min=0.40, max=1.0)
    v = torch.where(is_tight & (v > v_crawl_target), v_crawl_target, v)

    # 3. Supressao de varredura de cantos em alta velocidade angular
    w = w_cmd.clone()
    w_ratio = torch.clamp(d_side / max(crawl_dist_thresh, 1e-4), min=0.0, max=1.0)
    w_limit = tight_w_max + (2.0 - tight_w_max) * w_ratio
    w = torch.clamp(w, min=-w_limit, max=w_limit)

    # 4. Repulsao lateral assimetrica para paredes criticas (< 0.06 m)
    crit_dist = 0.06
    left_crit = d_left < crit_dist
    right_crit = d_right < crit_dist

    bias_left = (crit_dist - d_left) / crit_dist
    w_left_adj = torch.minimum(w, torch.zeros_like(w)) - 0.20 * bias_left
    w = torch.where(left_crit & ~right_crit, w_left_adj, w)

    bias_right = (crit_dist - d_right) / crit_dist
    w_right_adj = torch.maximum(w, torch.zeros_like(w)) + 0.20 * bias_right
    w = torch.where(right_crit & ~left_crit, w_right_adj, w)

    # 5. Garantia de parada em contato iminente (d_ahead <= d_margin a frente; d_rear <= d_margin atras)
    v = torch.where((d_ahead <= d_margin) & (v > 0.0), torch.zeros_like(v), v)
    v = torch.where((d_rear <= d_margin) & (v < 0.0), torch.zeros_like(v), v)

    return v, w
