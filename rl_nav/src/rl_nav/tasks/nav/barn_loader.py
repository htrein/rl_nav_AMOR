from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Carregador procedural e conversor geometrico do dataset BARN (Benchmark for
# Autonomous Robot Navigation) da University of Texas at Austin.
#
# Referencias Oficiais:
# - Perille, D., Truong, A., Xiao, X., & Stone, P., "Benchmarking Metric Ground
#   Navigation", IEEE International Symposium on Safety, Security, and Rescue
#   Robotics (SSRR), 2020.
# - Repositório de geracao dos mundos: https://github.com/dperille/jackal-map-creation
#   (arquivos gen_world_ca.py e world_writer.py).
# - Repositório oficial de competicao: https://github.com/Daffan/the-barn-challenge
#   (arquivo run.py).
# ==============================================================================

import math
import os
import re
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

BARN_DATASET_URL = "https://www.cs.utexas.edu/~xiao/BARN/BARN_dataset.zip"
BARN_DATASET_DIR_ENV = "RL_NAV_BARN_DATASET_DIR"
NUM_BARN_WORLDS = 300
# A dificuldade dos mundos do BARN cresce com o indice como tendencia (Spearman entre -0,58 e
# -0,60 com as metricas de Perille et al.), entao um teste contiguo como 250..299 ficaria
# concentrado nos mais dificeis.
# Como no APPLR (Xu et al., ICRA 2021, Sec. IV-A), os 50 mundos de teste sao sorteados:
# numpy.random.default_rng(0).permutation(300)[:50], fixados aqui para reprodutibilidade.
BARN_TEST_WORLDS = (
    0, 5, 17, 31, 33, 36, 39, 41, 44, 47, 70, 71, 75, 84, 90, 103, 106, 107, 116, 119,
    128, 132, 140, 148, 149, 150, 155, 161, 162, 168, 185, 195, 199, 205, 206, 208, 209, 210, 215, 218,
    229, 233, 255, 266, 272, 277, 282, 286, 291, 294,
)
BARN_TRAIN_WORLDS = tuple(w for w in range(NUM_BARN_WORLDS) if w not in BARN_TEST_WORLDS)


def select_barn_worlds(split: str, world_start: int | None = None, world_end: int | None = None) -> list[int]:
    """Mundos da divisao 'test', 'train' ou 'all', ou o intervalo [world_start, world_end) se informado."""
    if world_start is not None or world_end is not None:
        start = 0 if world_start is None else world_start
        end = NUM_BARN_WORLDS if world_end is None else world_end
        if not 0 <= start < end <= NUM_BARN_WORLDS:
            raise ValueError(f"Intervalo de mundos invalido: [{start}, {end}); use 0 <= inicio < fim <= {NUM_BARN_WORLDS}.")
        return list(range(start, end))
    splits = {"test": BARN_TEST_WORLDS, "train": BARN_TRAIN_WORLDS, "all": tuple(range(NUM_BARN_WORLDS))}
    return list(splits[split])
BARN_GRID_SIZE = 30
BARN_CYLINDER_RADIUS = 0.075
BARN_CYLINDER_HEIGHT = 1.0
BARN_CELL_SIZE = BARN_CYLINDER_RADIUS * 2.0  # 0.15 m
BARN_CONTAIN_WALL_LENGTH = 5.0
MAX_BARN_CYLINDERS = 209

# Translacao rigida (dx, dy) do referencial Gazebo original do BARN para centralizar
# a arena de navegacao em (0.0, 0.0) no frame local de cada ambiente do Isaac Lab.
# No Gazebo original: x in [-4.50, 0.00] (centro -2.25), y in [0.00, 13.00] (centro 6.50).
BARN_ORIGIN_SHIFT_X = 2.25
BARN_ORIGIN_SHIFT_Y = -6.50

# Posicoes canônicas de partida e chegada de run.py (Daffan/the-barn-challenge)
# Original Gazebo: INIT = (-2.25, 3.0, pi/2), GOAL = (-2.25, 13.0)
BARN_START_XY = (0.0, 3.0 + BARN_ORIGIN_SHIFT_Y)  # (0.0, -3.50)
BARN_START_YAW = math.pi / 2.0
BARN_GOAL_XY = (0.0, 13.0 + BARN_ORIGIN_SHIFT_Y)  # (0.0, +6.50)

# Coordenadas de estacionamento aereo (z = 5.0 m) para cilindros inativos no pool fixo
PARKED_Z = 5.0
ACTIVE_CYLINDER_Z = 0.51


@dataclass(frozen=True)
class BarnDatasetTensors:
    """Tensores pre-computados para os 300 mundos estaticos do benchmark BARN."""

    cylinder_positions_local: torch.Tensor  # (300, MAX_BARN_CYLINDERS, 3)
    cylinder_counts: torch.Tensor           # (300,)
    optimal_path_lengths: torch.Tensor      # (300,)
    # Caminho A* no frame local, completado repetindo o ultimo ponto ate o maior comprimento.
    reference_paths_local: torch.Tensor     # (300, P, 2)
    reference_path_arclength: torch.Tensor  # (300, P)
    reference_path_clearance: torch.Tensor  # (300, P) folga minima lateral/obstaculos em cada waypoint


def resolve_barn_dataset_dir(custom_dir: str | None = None, auto_download: bool = True) -> str:
    """Localiza ou baixa automaticamente o dataset oficial BARN (300 mundos)."""
    if custom_dir is not None:
        grid_0_custom = os.path.join(custom_dir, "grid_files", "grid_0.npy")
        if os.path.isfile(grid_0_custom):
            return custom_dir
        if not auto_download:
            raise FileNotFoundError(f"Dataset BARN nao encontrado em '{custom_dir}'.")
        target_root = custom_dir
        dataset_dir = os.path.join(target_root, "BARN_dataset")
    elif os.environ.get(BARN_DATASET_DIR_ENV):
        # Dataset alternativo no formato do BARN (ex.: a arena heterogenea de avaliacao); sem download.
        return resolve_barn_dataset_dir(os.environ[BARN_DATASET_DIR_ENV], auto_download=False)
    else:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        rl_nav_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
        target_root = os.path.join(rl_nav_root, "assets", "data", "barn")
        dataset_dir = os.path.join(target_root, "BARN_dataset")

    grid_0 = os.path.join(dataset_dir, "grid_files", "grid_0.npy")
    if os.path.isfile(grid_0):
        return dataset_dir

    if not auto_download:
        raise FileNotFoundError(f"Dataset BARN nao encontrado em '{dataset_dir}'.")

    os.makedirs(target_root, exist_ok=True)
    zip_path = os.path.join(target_root, "BARN_dataset.zip")
    urllib.request.urlretrieve(BARN_DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_root)
    os.remove(zip_path)
    return dataset_dir


def is_interior_surrounded(grid: np.ndarray, row: int, col: int) -> bool:
    """Reproduz WorldWriter._neighbors_filled de dperille/jackal-map-creation.

    Retorna True se todas as 8 celulas vizinhas de (row, col) estiverem preenchidas,
    permitindo omitir cilindros internos inacessiveis ao robo e ao LiDAR.
    """
    rows, cols = grid.shape
    if row <= 0 or row >= rows - 1 or col <= 0 or col >= cols - 1:
        return False
    return bool(np.all(grid[row - 1 : row + 2, col - 1 : col + 2] == 1))


def compute_barn_field_origin() -> tuple[float, float]:
    """Calcula as coordenadas (r_upper, c_field) identicas ao WorldWriter original."""
    r_shift = -(BARN_GRID_SIZE - 1) * BARN_CELL_SIZE
    r_lower = -BARN_CYLINDER_RADIUS
    r_upper = r_shift - BARN_CYLINDER_RADIUS

    c_lower = BARN_CYLINDER_RADIUS
    c_upper = BARN_CYLINDER_RADIUS + BARN_CONTAIN_WALL_LENGTH
    c_coord = c_lower + BARN_CELL_SIZE
    while c_coord <= c_upper:
        c_coord += BARN_CELL_SIZE
    return r_upper, c_coord


def extract_interior_cylinder_xy(
    grid: np.ndarray,
    centered: bool = True,
) -> np.ndarray:
    """Extrai as coordenadas (x, y) dos cilindros internos (1 <= r <= 28) de um grid 30x30.

    As linhas r = 0 e r = 29 sao sempre 100% preenchidas nos 300 mundos do BARN e
    correspondem as paredes laterais retas representadas por cuboides estaticos.
    """
    r_upper, c_field = compute_barn_field_origin()
    shift_x = BARN_ORIGIN_SHIFT_X if centered else 0.0
    shift_y = BARN_ORIGIN_SHIFT_Y if centered else 0.0

    coords = []
    for r in range(1, BARN_GRID_SIZE - 1):
        for c in range(BARN_GRID_SIZE):
            if grid[r, c] == 1 and not is_interior_surrounded(grid, r, c):
                gx = r_upper + r * BARN_CELL_SIZE + shift_x
                gy = c_field + c * BARN_CELL_SIZE + shift_y
                coords.append((gx, gy))

    if not coords:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(coords, dtype=np.float32)


def path_coord_to_gazebo_coord(row: float, col: float) -> tuple[float, float]:
    """Converte indices do caminho A* (path_*.npy) para metros (run.py do BARN Challenge)."""
    r_shift = -BARN_CYLINDER_RADIUS - (BARN_GRID_SIZE * BARN_CELL_SIZE)
    c_shift = BARN_CYLINDER_RADIUS + BARN_CONTAIN_WALL_LENGTH
    gazebo_x = row * BARN_CELL_SIZE + r_shift
    gazebo_y = col * BARN_CELL_SIZE + c_shift
    return gazebo_x, gazebo_y


def reference_path_gazebo_xy(path_array: np.ndarray) -> np.ndarray:
    """Caminho A* do dataset em metros (frame Gazebo), com partida e chegada de run.py nas pontas."""
    init_gazebo = (-2.25, 3.0)
    goal_gazebo = (-2.25, 13.0)
    pts = [path_coord_to_gazebo_coord(float(p[0]), float(p[1])) for p in path_array]
    pts.insert(0, init_gazebo)
    pts.append(goal_gazebo)
    return np.asarray(pts, dtype=np.float64)


def compute_optimal_path_length(path_array: np.ndarray) -> float:
    """Calcula o comprimento do caminho A* de referencia identico a run.py do BARN."""
    pts_np = reference_path_gazebo_xy(path_array)
    diffs = pts_np[1:] - pts_np[:-1]
    return float(np.sum(np.linalg.norm(diffs, axis=-1)))


def compute_barn_navigation_metric(
    success: bool,
    actual_time_s: float,
    optimal_path_length_m: float,
    max_speed_m_s: float = 2.0,
) -> float:
    """Metrica do BARN Challenge na regra atual (3a edicao, Xiao et al., IEEE RAM 2024, Sec. II-A; run.py oficial).

    S_BARN = 1_success * T_opt / clip(T_actual, 2 * T_opt, 8 * T_opt), com T_opt = L* / v_max e
    v_max = 2 m/s. O maximo e 0.5; as duas primeiras edicoes usavam 4 * T_opt (maximo 0.25).
    """
    if not success or optimal_path_length_m <= 0.0:
        return 0.0
    optimal_time = optimal_path_length_m / max_speed_m_s
    clipped_time = float(np.clip(actual_time_s, 2.0 * optimal_time, 8.0 * optimal_time))
    return float(optimal_time / clipped_time)


def compute_applr_traversal_time(
    success: bool,
    actual_time_s: float,
    max_time_s: float = 50.0,
    penalty_s: float = 20.0,
) -> float:
    """Tempo de travessia do APPLR (Xu et al., ICRA 2021, Sec. IV-B).

    Sucesso conta o tempo do episodio (limitado a max_time_s); falha conta max_time_s + penalty_s (50 s + 20 s).
    """
    if success:
        return float(min(actual_time_s, max_time_s))
    return float(max_time_s + penalty_s)


def default_parked_xy(slot_idx: int) -> tuple[float, float]:
    """Gera posicao estacionada sem sobreposicao para o cilindro slot_idx."""
    col = slot_idx % 30
    row = slot_idx // 30
    return (col * 0.25 - 3.625, -8.0 - row * 0.25)


_BARN_SHAPE_RE = re.compile(r"/env_(\d+)/BarnCyl_(\d+)/")


def resolve_barn_shape_indices(
    shape_labels: Sequence[str],
    num_envs: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Mapeia os rotulos de geometria do Newton para indices (num_envs, MAX_BARN_CYLINDERS)."""
    indices = np.full((num_envs, MAX_BARN_CYLINDERS), -1, dtype=np.int64)
    for shape_idx, label in enumerate(shape_labels):
        match = _BARN_SHAPE_RE.search(label)
        if match is not None:
            env_idx = int(match.group(1))
            cyl_idx = int(match.group(2))
            if 0 <= env_idx < num_envs and 0 <= cyl_idx < MAX_BARN_CYLINDERS:
                indices[env_idx, cyl_idx] = shape_idx
    if np.any(indices < 0):
        missing = int(np.sum(indices < 0))
        raise RuntimeError(f"Nao foi possivel localizar {missing} formas BarnCyl no modelo Newton.")
    return torch.tensor(indices, device=device, dtype=torch.long)


_CACHED_DATASET: dict[tuple[str, str], BarnDatasetTensors] = {}


def smooth_reference_path_elastic_band(
    path_xy: np.ndarray,
    cylinders_xy: np.ndarray,
    clearance_radius_m: float = 0.52,
    num_iters: int = 20,
    k_internal: float = 0.35,
    k_repel: float = 0.45,
) -> np.ndarray:
    """Suaviza a rota A* em grade via Elastic Bands (Quinlan & Khatib, IEEE ICRA 1993).

    Elimina quinas em escada de 90 graus da grade 4-conectada e afasta os waypoints
    da casca dos cilindros (raio do cilindro 0.075m + semidiagonal do Jackal 0.333m + margem),
    mantendo os extremos de partida e chegada fixos. Nao altera o comprimento otimo L*
    usado na metrica oficial S_BARN.
    """
    if len(path_xy) <= 2:
        return path_xy
    pts = path_xy.copy()
    has_cyls = len(cylinders_xy) > 0

    for _ in range(num_iters):
        # Forca elastica interna de contracao (suavizacao Laplaciana)
        midpoints = 0.5 * (pts[:-2] + pts[2:])
        f_int = k_internal * (midpoints - pts[1:-1])

        f_rep = np.zeros_like(f_int)
        if has_cyls:
            # Vetor de cada cilindro (M, 2) para cada waypoint interno (N-2, 2) -> (N-2, M, 2)
            diff = pts[1:-1, None, :] - cylinders_xy[None, :, :]
            dist = np.linalg.norm(diff, axis=-1)
            mask = (dist < clearance_radius_m) & (dist > 1e-5)
            if np.any(mask):
                penetration = np.where(mask, clearance_radius_m - dist, 0.0)
                unit_dir = diff / np.maximum(dist[..., None], 1e-5)
                f_rep = k_repel * np.sum(penetration[..., None] * unit_dir, axis=1)

        pts[1:-1] += f_int + f_rep
        pts[1:-1, 0] = np.clip(pts[1:-1, 0], -1.75, 1.75)

    return pts


def load_barn_dataset_tensors(
    device: str | torch.device = "cpu",
    dataset_dir: str | None = None,
) -> BarnDatasetTensors:
    """Carrega e memoriza os 300 mundos BARN em tensores PyTorch no dispositivo alvo."""
    resolved_dir = resolve_barn_dataset_dir(dataset_dir, auto_download=True)
    device_str = str(torch.device(device))
    cache_key = (resolved_dir, device_str)
    if cache_key in _CACHED_DATASET:
        return _CACHED_DATASET[cache_key]

    positions = np.zeros((NUM_BARN_WORLDS, MAX_BARN_CYLINDERS, 3), dtype=np.float32)
    counts = np.zeros((NUM_BARN_WORLDS,), dtype=np.int32)
    path_lengths = np.zeros((NUM_BARN_WORLDS,), dtype=np.float32)
    reference_paths: list[np.ndarray] = []

    for slot in range(MAX_BARN_CYLINDERS):
        px, py = default_parked_xy(slot)
        positions[:, slot, 0] = px
        positions[:, slot, 1] = py
        positions[:, slot, 2] = PARKED_Z

    for world_idx in range(NUM_BARN_WORLDS):
        grid_path = os.path.join(resolved_dir, "grid_files", f"grid_{world_idx}.npy")
        path_file = os.path.join(resolved_dir, "path_files", f"path_{world_idx}.npy")

        grid = np.load(grid_path)
        xy = extract_interior_cylinder_xy(grid, centered=True)
        n_cyl = min(len(xy), MAX_BARN_CYLINDERS)
        counts[world_idx] = n_cyl
        if n_cyl > 0:
            positions[world_idx, :n_cyl, :2] = xy[:n_cyl]
            positions[world_idx, :n_cyl, 2] = ACTIVE_CYLINDER_Z

        # Sem arquivo de caminho, a referencia degenera na reta partida -> chegada (10 m).
        path_arr = np.load(path_file) if os.path.isfile(path_file) else np.zeros((0, 2))
        path_lengths[world_idx] = compute_optimal_path_length(path_arr)

        inflated_path_file = os.path.join(resolved_dir, "inflated_paths", f"path_{world_idx}.npy")
        if os.path.isfile(inflated_path_file):
            path_xy = np.load(inflated_path_file)
        else:
            path_xy = reference_path_gazebo_xy(path_arr)
            path_xy[:, 0] += BARN_ORIGIN_SHIFT_X
            path_xy[:, 1] += BARN_ORIGIN_SHIFT_Y
            path_xy = smooth_reference_path_elastic_band(path_xy, xy[:n_cyl])
        reference_paths.append(path_xy)

    max_points = max(len(p) for p in reference_paths)
    padded_paths = np.stack([np.concatenate([p, np.repeat(p[-1:], max_points - len(p), axis=0)]) for p in reference_paths])
    segment_lengths = np.linalg.norm(np.diff(padded_paths, axis=1), axis=-1)
    arclength = np.concatenate([np.zeros((NUM_BARN_WORLDS, 1)), np.cumsum(segment_lengths, axis=1)], axis=1)

    cyl_pos_tensor = torch.tensor(positions, device=device, dtype=torch.float32)
    paths_tensor = torch.tensor(padded_paths, device=device, dtype=torch.float32)
    counts_tensor = torch.tensor(counts, device=device, dtype=torch.int32)

    diff = paths_tensor.unsqueeze(2) - cyl_pos_tensor[:, :, :2].unsqueeze(1)
    dist = torch.norm(diff, dim=-1) - BARN_CYLINDER_RADIUS
    k_idx = torch.arange(positions.shape[1], device=device).unsqueeze(0)
    valid_mask = k_idx < counts_tensor.unsqueeze(1)
    dist = torch.where(valid_mask.unsqueeze(1), dist, torch.tensor(1e6, device=device))
    min_cyl_dist = torch.min(dist, dim=-1).values
    wall_dist = 1.75 - torch.abs(paths_tensor[:, :, 0])
    clearance_tensor = torch.minimum(min_cyl_dist, wall_dist)

    tensors = BarnDatasetTensors(
        cylinder_positions_local=cyl_pos_tensor,
        cylinder_counts=counts_tensor,
        optimal_path_lengths=torch.tensor(path_lengths, device=device, dtype=torch.float32),
        reference_paths_local=paths_tensor,
        reference_path_arclength=torch.tensor(arclength, device=device, dtype=torch.float32),
        reference_path_clearance=clearance_tensor,
    )
    _CACHED_DATASET[cache_key] = tensors
    return tensors
