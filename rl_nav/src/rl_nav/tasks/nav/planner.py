from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Planejador global online em grade, vetorizado em GPU, equivalente ao par
# costmap_2d + planejador global do move_base usado pelo APPLR no BARN: o mapa
# comeca vazio, e preenchido apenas com o que o LiDAR observa, os obstaculos
# sao inflados pelo raio inscrito do robo e o caminho e recalculado sobre o
# mapa parcial.
#
# Referencias:
# - Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", ICRA 2021 (objetivo local extraido do caminho global).
# - ROS costmap_2d, camada de inflacao: celulas a menos do raio inscrito de um
#   obstaculo sao tratadas como intransponiveis pelo planejador global.
#   http://wiki.ros.org/costmap_2d/hydro/inflation
# - Dijkstra, E. W., "A note on two problems in connexion with graphs",
#   Numerische Mathematik, 1959 (campo de distancia por propagacao de frente).
# ==============================================================================

import math

import torch
import torch.nn.functional as F

_NEIGHBOR_OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
_CONVERGENCE_CHECK_INTERVAL = 25


def xy_to_cell(xy: torch.Tensor, origin_xy: tuple[float, float], resolution_m: float) -> torch.Tensor:
    """Converte coordenadas (..., 2) em metros para indices de celula (..., 2) no formato (linha=y, coluna=x)."""
    col = torch.floor((xy[..., 0] - origin_xy[0]) / resolution_m)
    row = torch.floor((xy[..., 1] - origin_xy[1]) / resolution_m)
    return torch.stack([row, col], dim=-1).long()


def cell_to_xy(cells: torch.Tensor, origin_xy: tuple[float, float], resolution_m: float) -> torch.Tensor:
    """Converte indices de celula (..., 2) no formato (linha, coluna) para o centro da celula em metros."""
    x = origin_xy[0] + (cells[..., 1].float() + 0.5) * resolution_m
    y = origin_xy[1] + (cells[..., 0].float() + 0.5) * resolution_m
    return torch.stack([x, y], dim=-1)


def mark_hits(
    occupancy: torch.Tensor,
    hits_xy: torch.Tensor,
    valid: torch.Tensor,
    origin_xy: tuple[float, float],
    resolution_m: float,
) -> None:
    """Marca como ocupadas, in-place, as celulas atingidas pelos raios validos.

    occupancy: (E, H, W) bool. hits_xy: (E, B, 2) no frame da grade. valid: (E, B) bool.
    """
    num_envs, height, width = occupancy.shape
    cells = xy_to_cell(hits_xy, origin_xy, resolution_m)
    inside = (cells[..., 0] >= 0) & (cells[..., 0] < height) & (cells[..., 1] >= 0) & (cells[..., 1] < width)
    keep = valid & inside
    env_idx = torch.arange(num_envs, device=occupancy.device).unsqueeze(1).expand_as(keep)
    flat = env_idx[keep] * (height * width) + cells[..., 0][keep] * width + cells[..., 1][keep]
    occupancy.view(-1)[flat] = True


def inflate(occupancy: torch.Tensor, radius_m: float, resolution_m: float) -> torch.Tensor:
    """Retorna as celulas a ate radius_m de alguma celula ocupada (disco discreto)."""
    radius_cells = math.ceil(radius_m / resolution_m)
    offsets = torch.arange(-radius_cells, radius_cells + 1, device=occupancy.device, dtype=torch.float32)
    disk = (offsets.view(-1, 1) ** 2 + offsets.view(1, -1) ** 2) * resolution_m**2 <= radius_m**2
    kernel = disk.float().view(1, 1, *disk.shape)
    inflated = F.conv2d(occupancy.float().unsqueeze(1), kernel, padding=radius_cells)
    return inflated.squeeze(1) > 0.0


def distance_field(
    lethal: torch.Tensor,
    goal_cells: torch.Tensor,
    resolution_m: float,
    start_cells: torch.Tensor | None = None,
) -> torch.Tensor:
    """Distancia ate o alvo por propagacao de frente em vizinhanca-8 (Dijkstra em grade).

    Passos ortogonais custam ``resolution_m`` e diagonais ``sqrt(2) * resolution_m``. Com custo
    uniforme a metrica seria a de Chebyshev, cheia de empates que desviam a descida em diagonal.
    Celulas letais e celulas sem caminho ate o alvo ficam com +inf.
    """
    num_envs, height, width = lethal.shape
    env_idx = torch.arange(num_envs, device=lethal.device)
    goal_row = goal_cells[:, 0].clamp(0, height - 1)
    goal_col = goal_cells[:, 1].clamp(0, width - 1)

    lethal = lethal.clone()
    lethal[env_idx, goal_row, goal_col] = False
    if start_cells is not None:
        start_row = start_cells[:, 0].clamp(0, height - 1)
        start_col = start_cells[:, 1].clamp(0, width - 1)
        lethal[env_idx, start_row, start_col] = False
    dist = torch.full((num_envs, 1, height, width), math.inf, device=lethal.device)
    dist[env_idx, 0, goal_row, goal_col] = 0.0
    lethal = lethal.unsqueeze(1)

    diagonal_cost = math.sqrt(2.0) * resolution_m
    max_iterations = 2 * (height + width)
    for iteration in range(1, max_iterations + 1):
        padded = F.pad(dist, (1, 1, 1, 1), value=math.inf)
        orthogonal = torch.minimum(
            torch.minimum(padded[..., :-2, 1:-1], padded[..., 2:, 1:-1]),
            torch.minimum(padded[..., 1:-1, :-2], padded[..., 1:-1, 2:]),
        )
        diagonal = torch.minimum(
            torch.minimum(padded[..., :-2, :-2], padded[..., :-2, 2:]),
            torch.minimum(padded[..., 2:, :-2], padded[..., 2:, 2:]),
        )
        neighbor_cost = torch.minimum(orthogonal + resolution_m, diagonal + diagonal_cost)
        updated = torch.minimum(dist, neighbor_cost).masked_fill(lethal, math.inf)
        if iteration % _CONVERGENCE_CHECK_INTERVAL == 0 and torch.equal(updated, dist):
            break
        dist = updated
    return dist.squeeze(1)


def descend(dist: torch.Tensor, start_cells: torch.Tensor, num_steps: int | torch.Tensor) -> torch.Tensor:
    """Segue o gradiente do campo de distancia a partir de start_cells por num_steps celulas."""
    num_envs, height, width = dist.shape
    env_idx = torch.arange(num_envs, device=dist.device).unsqueeze(1)
    offsets = torch.tensor(_NEIGHBOR_OFFSETS, device=dist.device)
    cells = start_cells.clone()
    cells[:, 0] = cells[:, 0].clamp(0, height - 1)
    cells[:, 1] = cells[:, 1].clamp(0, width - 1)

    if isinstance(num_steps, int):
        step_limits = torch.full((num_envs,), num_steps, device=dist.device, dtype=torch.long)
        max_steps = num_steps
    else:
        step_limits = num_steps.to(device=dist.device, dtype=torch.long)
        max_steps = int(step_limits.max().item())

    for step_idx in range(max_steps):
        mask = step_idx < step_limits
        if not mask.any():
            break
        neighbors = cells.unsqueeze(1) + offsets
        neighbors[..., 0] = neighbors[..., 0].clamp(0, height - 1)
        neighbors[..., 1] = neighbors[..., 1].clamp(0, width - 1)
        values = dist[env_idx, neighbors[..., 0], neighbors[..., 1]]
        best = values.argmin(dim=1)
        next_cells = neighbors[torch.arange(num_envs, device=dist.device), best]
        cells = torch.where(mask.unsqueeze(1), next_cells, cells)
    return cells
