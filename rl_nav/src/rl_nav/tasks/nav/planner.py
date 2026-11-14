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

import heapq
import math

import numpy as np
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
    """Distancia ate o alvo por propagacao de frente em vizinhanca-8 (custo uniforme por passo).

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

    max_iterations = 2 * (height + width)
    for iteration in range(1, max_iterations + 1):
        neighbor_min = -F.max_pool2d(-dist, kernel_size=3, stride=1, padding=1)
        updated = torch.minimum(dist, neighbor_min + resolution_m).masked_fill(lethal, math.inf)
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


def plan_astar_2d(
    cylinders_xy: np.ndarray,
    start_xy: tuple[float, float] | np.ndarray,
    goal_xy: tuple[float, float] | np.ndarray,
    inflation_radius: float = 0.24,
    resolution_m: float = 0.05,
    min_inflation_radius: float = 0.215,
    arena_x_bounds: tuple[float, float] = (-2.25, 2.25),
    arena_y_bounds: tuple[float, float] = (-3.5, 6.5),
    cylinder_radius: float = 0.075,
) -> np.ndarray | None:
    """Planejador global A* online em grade 2D com inflacao ajustavel (APPLR).

    Infla os obstaculos do BARN pelo raio de inflacao especificado, fechando passagens
    inferiores a largura do chassi do robo e contornando gargalos inviaveis.
    """
    planner = AStarPlanner2D(
        resolution_m=resolution_m,
        arena_x_bounds=arena_x_bounds,
        arena_y_bounds=arena_y_bounds,
        cylinder_radius=cylinder_radius,
    )
    return planner.plan(
        cylinders_xy=cylinders_xy,
        start_xy=start_xy,
        goal_xy=goal_xy,
        inflation_radius=inflation_radius,
        min_inflation_radius=min_inflation_radius,
    )


class AStarPlanner2D:
    """Gerenciador de planejamento A* com mapa de custos 2D inflado e suavizacao."""

    def __init__(
        self,
        resolution_m: float = 0.05,
        arena_x_bounds: tuple[float, float] = (-2.25, 2.25),
        arena_y_bounds: tuple[float, float] = (-3.5, 6.5),
        cylinder_radius: float = 0.075,
    ):
        self.res = resolution_m
        self.x_min, self.x_max = arena_x_bounds
        self.y_min, self.y_max = arena_y_bounds
        self.cylinder_radius = cylinder_radius

        self.nx = int(np.round((self.x_max - self.x_min) / self.res))
        self.ny = int(np.round((self.y_max - self.y_min) / self.res))

        self.xs = np.linspace(self.x_min + self.res / 2.0, self.x_max - self.res / 2.0, self.nx)
        self.ys = np.linspace(self.y_min + self.res / 2.0, self.y_max - self.res / 2.0, self.ny)
        self.X, self.Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.grid_pts = np.stack([self.X.ravel(), self.Y.ravel()], axis=1)

        self._actions = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
        self._costs = [1.0, 1.0, 1.0, 1.0, 1.41421356, 1.41421356, 1.41421356, 1.41421356]

    def _build_lethal_mask(self, cylinders_xy: np.ndarray, inflation_radius: float) -> np.ndarray:
        lethal = np.zeros((self.nx, self.ny), dtype=bool)
        lethal[self.X < self.x_min + inflation_radius] = True
        lethal[self.X > self.x_max - inflation_radius] = True

        if len(cylinders_xy) > 0:
            threshold = self.cylinder_radius + inflation_radius
            for c in cylinders_xy:
                d = np.linalg.norm(self.grid_pts - c, axis=1)
                lethal.ravel()[d < threshold] = True
        return lethal

    def plan(
        self,
        cylinders_xy: np.ndarray,
        start_xy: tuple[float, float] | np.ndarray,
        goal_xy: tuple[float, float] | np.ndarray,
        inflation_radius: float = 0.24,
        min_inflation_radius: float = 0.215,
    ) -> np.ndarray | None:
        curr_r = inflation_radius
        while curr_r >= min_inflation_radius - 1e-4:
            path = self._search(cylinders_xy, start_xy, goal_xy, curr_r)
            if path is not None:
                return path
            curr_r -= 0.01
        return None

    def _search(
        self,
        cylinders_xy: np.ndarray,
        start_xy: tuple[float, float] | np.ndarray,
        goal_xy: tuple[float, float] | np.ndarray,
        inflation_radius: float,
    ) -> np.ndarray | None:
        lethal = self._build_lethal_mask(cylinders_xy, inflation_radius)

        sx = int(np.clip(np.round((start_xy[0] - self.x_min) / self.res - 0.5), 0, self.nx - 1))
        sy = int(np.clip(np.round((start_xy[1] - self.y_min) / self.res - 0.5), 0, self.ny - 1))
        gx = int(np.clip(np.round((goal_xy[0] - self.x_min) / self.res - 0.5), 0, self.nx - 1))
        gy = int(np.clip(np.round((goal_xy[1] - self.y_min) / self.res - 0.5), 0, self.ny - 1))

        # Libera ponto de partida imediato caso o robo ja esteja dentro da margem
        lethal[sx, sy] = False

        open_set: list[tuple[float, tuple[int, int]]] = []
        heapq.heappush(open_set, (0.0, (sx, sy)))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}

        while open_set:
            _, current = heapq.heappop(open_set)
            if abs(current[0] - gx) <= 1 and abs(current[1] - gy) <= 1:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()

                raw_path = np.array([[self.xs[p[0]], self.ys[p[1]]] for p in path])
                full_path = np.vstack([start_xy, raw_path, goal_xy])

                # Subamostragem para eliminar redundancias discretas
                sub_idx = np.arange(0, len(full_path), 3)
                if sub_idx[-1] != len(full_path) - 1:
                    sub_idx = np.append(sub_idx, len(full_path) - 1)
                sub_path = full_path[sub_idx]

                from rl_nav.tasks.nav.barn_loader import smooth_reference_path_elastic_band

                return smooth_reference_path_elastic_band(sub_path, cylinders_xy)

            for (dx, dy), step_cost in zip(self._actions, self._costs):
                nx_c = current[0] + dx
                ny_c = current[1] + dy
                if 0 <= nx_c < self.nx and 0 <= ny_c < self.ny:
                    if lethal[nx_c, ny_c]:
                        continue
                    tentative_g = g_score[current] + step_cost * self.res
                    neighbor = (nx_c, ny_c)
                    if tentative_g < g_score.get(neighbor, 1e9):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        h = np.hypot((nx_c - gx) * self.res, (ny_c - gy) * self.res)
                        heapq.heappush(open_set, (tentative_g + h, neighbor))
        return None



