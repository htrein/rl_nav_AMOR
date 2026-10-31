from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Testes unitarios para o carregador procedural e eventos do benchmark BARN."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from rl_nav.tasks.nav.barn_loader import (
    ACTIVE_CYLINDER_Z,
    BARN_GRID_SIZE,
    BARN_TEST_WORLDS,
    BARN_TRAIN_WORLDS,
    MAX_BARN_CYLINDERS,
    NUM_BARN_WORLDS,
    PARKED_Z,
    compute_applr_traversal_time,
    compute_barn_navigation_metric,
    compute_optimal_path_length,
    extract_interior_cylinder_xy,
    is_interior_surrounded,
    load_barn_dataset_tensors,
    resolve_barn_dataset_dir,
    resolve_barn_shape_indices,
)
from rl_nav.tasks.nav.mdp.events import reset_barn_world


def test_is_interior_surrounded_culling():
    """Verifica que cilindros completamente cercados por 8 vizinhos sao omitidos."""
    grid = np.zeros((BARN_GRID_SIZE, BARN_GRID_SIZE), dtype=np.int64)
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[10:13, 10:13] = 1

    assert is_interior_surrounded(grid, 11, 11) is True
    assert is_interior_surrounded(grid, 10, 10) is False
    assert is_interior_surrounded(grid, 0, 15) is False

    xy = extract_interior_cylinder_xy(grid, centered=True)
    # Bloco 3x3 possui 9 celulas preenchidas, sendo 1 central cercada -> 8 cilindros de superficie
    assert xy.shape == (8, 2)


def test_extract_empty_interior_grid():
    """Caso de borda: grid sem obstaculos internos retorna array vazio (0, 2)."""
    grid = np.zeros((BARN_GRID_SIZE, BARN_GRID_SIZE), dtype=np.int64)
    grid[0, :] = 1
    grid[-1, :] = 1
    xy = extract_interior_cylinder_xy(grid, centered=True)
    assert xy.shape == (0, 2)


def test_resolve_barn_dataset_missing_raises():
    """Caso de erro: diretorio inexistente com auto_download=False deve lancar FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        resolve_barn_dataset_dir(custom_dir="/tmp/non_existent_barn_dir_xyz", auto_download=False)


def test_barn_navigation_metric_formula():
    """Valida a formula oficial S_BARN do ICRA BARN Challenge (run.py)."""
    # L* = 10.0m, v_max = 2.0 m/s -> T_opt = 5.0s; faixa clipada [10.0s, 40.0s]
    assert np.isclose(compute_barn_navigation_metric(True, 8.0, 10.0), 0.50)
    assert np.isclose(compute_barn_navigation_metric(True, 20.0, 10.0), 0.25)
    assert np.isclose(compute_barn_navigation_metric(True, 50.0, 10.0), 0.125)
    assert compute_barn_navigation_metric(False, 12.0, 10.0) == 0.0
    assert compute_barn_navigation_metric(True, 12.0, 0.0) == 0.0


def test_load_barn_dataset_tensors_and_reset_event():
    """Valida carregamento dos 300 mundos BARN e atualizacao em lote no evento reset_barn_world."""
    tensors = load_barn_dataset_tensors(device="cpu")
    assert tensors.cylinder_positions_local.shape == (NUM_BARN_WORLDS, MAX_BARN_CYLINDERS, 3)
    assert tensors.cylinder_counts.shape == (NUM_BARN_WORLDS,)
    assert tensors.optimal_path_lengths.shape == (NUM_BARN_WORLDS,)
    assert int(tensors.cylinder_counts[0].item()) == 53
    assert int(tensors.cylinder_counts.max().item()) == MAX_BARN_CYLINDERS
    assert bool(torch.all(tensors.optimal_path_lengths > 9.0))

    # Verifica que cilindros ativos de world_0 estao em ACTIVE_CYLINDER_Z e inativos em PARKED_Z
    w0_z = tensors.cylinder_positions_local[0, :, 2]
    assert torch.allclose(w0_z[:53], torch.full((53,), ACTIVE_CYLINDER_Z))
    assert torch.allclose(w0_z[53:], torch.full((MAX_BARN_CYLINDERS - 53,), PARKED_Z))

    # Simula chamada de reset_barn_world com MockEnv e shape_transform estatico
    num_envs = 4
    labels = [
        f"/World/envs/env_{e}/BarnCyl_{c}/geometry/mesh"
        for e in range(num_envs)
        for c in range(MAX_BARN_CYLINDERS)
    ]
    shape_indices = resolve_barn_shape_indices(labels, num_envs=num_envs, device="cpu")
    assert shape_indices.shape == (num_envs, MAX_BARN_CYLINDERS)

    env = MagicMock()
    env.num_envs = num_envs
    env.device = "cpu"
    env.fixed_barn_world_ids = torch.tensor([0, 50, 100, 250], dtype=torch.long)
    env.scene.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)
    env._barn_shape_indices = shape_indices
    env._barn_shape_transform = torch.zeros((num_envs * MAX_BARN_CYLINDERS, 7), dtype=torch.float32)
    env._barn_shape_transform[:, 6] = 1.0

    reset_barn_world(env, slice(None))
    assert torch.equal(env.barn_world_ids, torch.tensor([0, 50, 100, 250]))
    env0_poses = env._barn_shape_transform[shape_indices[0]]
    assert env0_poses.shape == (MAX_BARN_CYLINDERS, 7)
    assert torch.allclose(env0_poses[:53, 2], torch.full((53,), ACTIVE_CYLINDER_Z))
    assert torch.allclose(env0_poses[53:, 2], torch.full((MAX_BARN_CYLINDERS - 53,), PARKED_Z))


def test_compute_optimal_path_length():
    """Valida calculo do comprimento de caminho A* a partir de coordenadas de celula."""
    path_arr = np.array([[15, 0], [15, 29]], dtype=np.int64)
    length = compute_optimal_path_length(path_arr)
    assert length > 9.5


def test_applr_metrics_and_splits():
    """Valida a divisao 250 treino / 50 teste e o calculo de tempo penalizado do APPLR."""
    assert BARN_TRAIN_WORLDS == (0, 249)
    assert BARN_TEST_WORLDS == (250, 299)
    assert (BARN_TRAIN_WORLDS[1] - BARN_TRAIN_WORLDS[0] + 1) == 250
    assert (BARN_TEST_WORLDS[1] - BARN_TEST_WORLDS[0] + 1) == 50

    # Sucesso: tempo efetivo
    assert compute_applr_traversal_time(True, actual_time_s=23.4) == 23.4
    # Sucesso limitado a 50s
    assert compute_applr_traversal_time(True, actual_time_s=55.0) == 50.0
    # Falha (colisao ou timeout): penalidade de 50s + 20s = 70s
    assert compute_applr_traversal_time(False, actual_time_s=15.0) == 70.0
    assert compute_applr_traversal_time(False, actual_time_s=50.0) == 70.0

