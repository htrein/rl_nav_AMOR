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
    """Valida a formula S_BARN da 3a edicao do BARN Challenge (run.py oficial)."""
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
    """Valida a divisao aleatoria 250 treino / 50 teste e o calculo de tempo penalizado do APPLR."""
    assert len(BARN_TEST_WORLDS) == 50 and len(BARN_TRAIN_WORLDS) == 250
    assert set(BARN_TEST_WORLDS).isdisjoint(BARN_TRAIN_WORLDS)
    assert set(BARN_TEST_WORLDS) | set(BARN_TRAIN_WORLDS) == set(range(300))
    assert list(BARN_TEST_WORLDS) == sorted(int(w) for w in np.random.default_rng(0).permutation(300)[:50])
    # O teste cobre todas as faixas de dificuldade, nao so os ultimos (mais dificeis) mundos.
    assert all(any(a <= w < a + 100 for w in BARN_TEST_WORLDS) for a in (0, 100, 200))

    # Sucesso: tempo efetivo
    assert compute_applr_traversal_time(True, actual_time_s=23.4) == 23.4
    # Sucesso limitado a 50s
    assert compute_applr_traversal_time(True, actual_time_s=55.0) == 50.0
    # Falha (colisao ou timeout): penalidade de 50s + 20s = 70s
    assert compute_applr_traversal_time(False, actual_time_s=15.0) == 70.0
    assert compute_applr_traversal_time(False, actual_time_s=50.0) == 70.0


def test_differential_drive_velocity_action_mapping():
    """Valida o mapeamento de acoes e cinematica inversa de acionamento diferencial."""
    from rl_nav.tasks.nav.mdp.actions import (
        DifferentialDriveVelocityAction,
        DifferentialDriveVelocityActionCfg,
    )

    cfg = DifferentialDriveVelocityActionCfg(
        asset_name="robot",
        wheel_left_joint_name=".*left_wheel.*",
        wheel_right_joint_name=".*right_wheel.*",
        wheel_radius=0.098,
        wheel_base=0.3755,
        min_linear_velocity=-0.1,
        max_linear_velocity=0.75,
        max_angular_velocity=1.8,
    )
    env = MagicMock()
    env.num_envs = 2
    env.device = "cpu"

    action_term = DifferentialDriveVelocityAction.__new__(DifferentialDriveVelocityAction)
    action_term.cfg = cfg
    action_term._env = env
    action_term.v_min = cfg.min_linear_velocity
    action_term.v_max = cfg.max_linear_velocity
    action_term.w_max = cfg.max_angular_velocity
    action_term.R = cfg.wheel_radius
    action_term.L = cfg.wheel_base
    action_term.num_left_wheels = 2
    action_term.num_right_wheels = 2
    action_term._raw_actions = torch.zeros((2, 2), dtype=torch.float32)
    action_term._processed_actions = torch.zeros((2, 2), dtype=torch.float32)
    action_term.prev_commands = torch.zeros((2, 2, 2), dtype=torch.float32)
    action_term._wheel_vel_targets = torch.zeros((2, 4), dtype=torch.float32)

    # Acao maxima [1.0, 0.0] -> v = 0.75, w = 0.0
    actions = torch.tensor([[1.0, 0.0], [-1.0, 0.5]], dtype=torch.float32)
    action_term.process_actions(actions)

    assert torch.isclose(action_term.processed_actions[0, 0], torch.tensor(0.75))
    assert torch.isclose(action_term.processed_actions[0, 1], torch.tensor(0.0))
    # Acao [-1.0, 0.5] -> v = -0.1, w = 0.9
    assert torch.isclose(action_term.processed_actions[1, 0], torch.tensor(-0.1))
    assert torch.isclose(action_term.processed_actions[1, 1], torch.tensor(0.9))


def test_lidar_distances_capping_and_step():
    """Valida o truncamento de alcance (max_range) e subamostragem por step em lidar_distances."""
    from rl_nav.tasks.nav.mdp.observations import lidar_distances

    env = MagicMock()
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    # Simula 2 robos com 720 raios a distancia uniforme 3.0m da origem
    angles = torch.linspace(-torch.pi * 0.75, torch.pi * 0.75, 720)
    ray_hits = torch.stack([3.0 * torch.cos(angles), 3.0 * torch.sin(angles), torch.zeros(720)], dim=-1)
    sensor.data.ray_hits_w = ray_hits.unsqueeze(0).expand(2, -1, -1)
    sensor.data.pos_w = torch.zeros((2, 3))
    env.scene.sensors = {"lidar": sensor}

    obs_uncapped = lidar_distances(env, normalize=True)
    obs_capped = lidar_distances(env, max_range=2.0, normalize=True)

    assert obs_uncapped.shape == (2, 720)
    assert obs_capped.shape == (2, 720)
    # Sem cap: 3.0m / 4.0m = 0.75
    assert torch.allclose(obs_uncapped, torch.full((2, 720), 0.75))
    # Com cap de 2.0m: clamped em 2.0m -> 2.0m / 2.0m = 1.0
    assert torch.allclose(obs_capped, torch.full((2, 720), 1.0))


def test_lidar_distances_subtract_footprint():
    """Valida a conversao de raios do LiDAR para folga ate a borda retangular do chassi."""
    from rl_nav.tasks.nav.mdp.observations import lidar_distances

    env = MagicMock()
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    # 3 raios: frente (0.50m, 0.0m), esquerda (0.0m, 0.35m) e sem retorno (3.99m, 0.0m)
    ray_hits = torch.tensor([[[0.50, 0.0, 0.0], [0.0, 0.35, 0.0], [3.99, 0.0, 0.0]]], dtype=torch.float32)
    sensor.data.ray_hits_w = ray_hits
    sensor.data.pos_w = torch.zeros((1, 3))
    env.scene.sensors = {"lidar": sensor}

    robot = MagicMock()
    robot.data.root_pos_w = torch.zeros((1, 3))
    robot.data.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    env.scene.keys.return_value = ["robot"]
    env.scene.__getitem__.side_effect = lambda k: robot if k == "robot" else None

    obs = lidar_distances(env, max_range=2.0, normalize=False, subtract_footprint=True)
    assert obs.shape == (1, 3)
    # Frente: 0.50 - 0.254 = 0.246 m
    assert torch.isclose(obs[0, 0], torch.tensor(0.50 - 0.254), atol=1e-4)
    # Lateral esquerda: 0.35 - 0.215 = 0.135 m
    assert torch.isclose(obs[0, 1], torch.tensor(0.35 - 0.215), atol=1e-4)
    # Raio sem impacto valido (>= max_distance - 0.05) truncado em max_range = 2.0 m
    assert torch.isclose(obs[0, 2], torch.tensor(2.0), atol=1e-4)


def test_directional_clearances_180_rays():
    """Valida calculo de folga direcional frontal e lateral com resolucao de 180 raios."""
    from rl_nav.tasks.nav.mdp.clearance import compute_directional_clearances

    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    robot = MagicMock()

    # Robo na origem virado para +X (quat identidade: x=0, y=0, z=0, w=1)
    robot.data.root_pos_w = torch.zeros((1, 3))
    robot.data.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    # 180 raios uniformemente espacados em [-pi, pi]
    angles = torch.linspace(-torch.pi, torch.pi, 180)
    hits = torch.zeros((1, 180, 3))
    hits[0, :, 0] = 3.99 * torch.cos(angles)
    hits[0, :, 1] = 3.99 * torch.sin(angles)

    idx_front = int(torch.argmin(torch.abs(angles)))
    hits[0, idx_front] = torch.tensor([0.50, 0.0, 0.0])

    idx_side = int(torch.argmin(torch.abs(angles - (torch.pi / 2.0))))
    hits[0, idx_side] = torch.tensor([0.0, 0.35, 0.0])

    sensor.data.ray_hits_w = hits
    sensor.data.pos_w = torch.zeros((1, 3))

    d_ahead, d_side = compute_directional_clearances(sensor, robot)

    assert torch.isclose(d_ahead[0], torch.tensor(0.50 - 0.254), atol=1e-3)
    assert torch.isclose(d_side[0], torch.tensor(0.35 - 0.215), atol=1e-3)


def test_barn_scene_lidar_resolution():
    """Valida configuracao oficial do LiDAR BARN/APPLR: 270 graus de FOV e 720 raios."""
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnNavSceneCfg

    scene_cfg = BarnNavSceneCfg()
    assert scene_cfg.lidar.pattern_cfg.horizontal_fov_range == (-135.0, 135.0)
    rays, origins = scene_cfg.lidar.pattern_cfg.func(scene_cfg.lidar.pattern_cfg, device="cpu")
    assert rays.shape == (720, 3)


def test_smooth_reference_path_elastic_band():
    """Valida que a suavizacao por Elastic Bands preserva extremos e afasta waypoints de cilindros proximos."""
    from rl_nav.tasks.nav.barn_loader import smooth_reference_path_elastic_band

    path_xy = np.array([
        [0.0, -3.5],
        [-0.22, 2.50],
        [-0.68, 2.92],
        [0.0, 6.50],
    ], dtype=np.float64)
    cylinders_xy = np.array([[-0.68, 2.58]], dtype=np.float32)

    smoothed = smooth_reference_path_elastic_band(path_xy, cylinders_xy, clearance_radius_m=0.52, num_iters=20)
    assert smoothed.shape == path_xy.shape
    assert np.allclose(smoothed[0], path_xy[0])
    assert np.allclose(smoothed[-1], path_xy[-1])
    # O waypoint que estava em (-0.68, 2.92) colado ao cilindro (-0.68, 2.58) deve ser afastado para a direita (x > -0.50)
    dist_before = np.linalg.norm(path_xy[2] - cylinders_xy[0])
    dist_after = np.linalg.norm(smoothed[2] - cylinders_xy[0])
    assert dist_after > dist_before
    assert smoothed[2, 0] > -0.50


def test_dwa_filter_frontal_braking():
    """Valida que o filtro DWA desacelera v sob proximidade de obstaculo frontal (Fox et al. 1997)."""
    from rl_nav.tasks.nav.mdp.clearance import filter_admissible_velocities_dwa

    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    robot = MagicMock()

    robot.data.root_pos_w = torch.zeros((1, 3))
    robot.data.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    # Obstaculo a 0.35m a frente (folga = 0.35 - 0.254 = 0.096m)
    hits = torch.full((1, 10, 3), 3.99)
    hits[0, 0] = torch.tensor([0.35, 0.0, 0.0])
    sensor.data.ray_hits_w = hits
    sensor.data.pos_w = torch.zeros((1, 3))

    v_cmd = torch.tensor([1.5])
    w_cmd = torch.tensor([0.0])

    v_filt, w_filt = filter_admissible_velocities_dwa(v_cmd, w_cmd, sensor, robot, d_margin=0.03, max_lin_acc=2.5)

    # v_safe = sqrt(2 * 2.5 * (0.096 - 0.03)) = sqrt(5.0 * 0.066) = sqrt(0.33) ~ 0.574 m/s
    assert v_filt[0] < 0.65
    assert v_filt[0] > 0.50
    assert torch.isclose(w_filt[0], torch.tensor(0.0))


def test_dwa_filter_tight_corridor_and_asymmetric_repulsion():
    """Valida reducao de velocidade e supressao de varredura angular proximo a parede lateral."""
    from rl_nav.tasks.nav.mdp.clearance import filter_admissible_velocities_dwa

    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    robot = MagicMock()

    robot.data.root_pos_w = torch.zeros((1, 3))
    robot.data.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    # Obstaculo a esquerda a 0.245m do centro (folga = 0.245 - 0.215 = 0.030m)
    hits = torch.full((1, 10, 3), 3.99)
    hits[0, 0] = torch.tensor([0.0, 0.245, 0.0])
    sensor.data.ray_hits_w = hits
    sensor.data.pos_w = torch.zeros((1, 3))

    # Comando tenta acelerar a 1.2 m/s e virar para a esquerda a +1.0 rad/s (em direcao a parede)
    v_cmd = torch.tensor([1.2])
    w_cmd = torch.tensor([1.0])

    v_filt, w_filt = filter_admissible_velocities_dwa(v_cmd, w_cmd, sensor, robot)

    # v_filt deve ser reduzido para velocidade de crawling (<= 0.40 m/s)
    assert v_filt[0] <= 0.40
    # w_filt virando para esquerda (positivo) deve ser suprimido e corrigido para longe da parede (w < 0)
    assert w_filt[0] < 0.0


def test_recovery_behavior_backup_on_stall():
    """Valida disparo de marcha a re quando o robo estagna proximo a um obstaculo frontal."""
    from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityAction, DifferentialDriveVelocityActionCfg

    cfg = DifferentialDriveVelocityActionCfg(
        asset_name="robot",
        wheel_left_joint_name="left",
        wheel_right_joint_name="right",
        wheel_radius=0.098,
        wheel_base=0.3755,
        min_linear_velocity=0.10,
        max_linear_velocity=2.0,
        max_angular_velocity=2.0,
        max_linear_acceleration=2.5,
        enable_dwa_filter=True,
        enable_recovery=True,
        recovery_stall_thresh_s=0.2,
        recovery_backup_duration_s=0.8,
        recovery_backup_vel=-0.25,
    )

    env = MagicMock()
    env.device = "cpu"
    env.num_envs = 1
    env.step_dt = 0.05
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    # Obstaculo a 0.28m a frente (folga frontal = 0.28 - 0.254 = 0.026m <= d_margin)
    hits = torch.full((1, 10, 3), 3.99)
    hits[0, 0] = torch.tensor([0.28, 0.0, 0.0])
    sensor.data.ray_hits_w = hits
    sensor.data.pos_w = torch.zeros((1, 3))
    env.scene.sensors = {"lidar": sensor}

    robot = MagicMock()
    robot.device = "cpu"
    robot.num_envs = 1
    robot.find_joints = MagicMock(side_effect=[([0], ["left"]), ([1], ["right"])])
    robot.data.root_pos_w = torch.zeros((1, 3))
    robot.data.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    env.scene.__getitem__.return_value = robot

    action_term = DifferentialDriveVelocityAction(cfg, env)

    # Inicialmente comanda avanço
    actions = torch.tensor([[1.0, 0.0]])

    # Passos de estagnacao (< stall_thresh)
    for _ in range(3):
        action_term.process_actions(actions)
        # v deve ser 0.0 devido a parada de seguranca frontal
        assert action_term.processed_actions[0, 0] >= 0.0

    # Passos suficientes para exceder o stall_thresh (0.2s = 4 passos de 0.05s)
    for _ in range(3):
        action_term.process_actions(actions)

    # Apos estagnacao exceder stall_thresh, a marcha a re deve estar engatada (v < 0)
    assert action_term.processed_actions[0, 0] < 0.0
    assert torch.isclose(action_term.processed_actions[0, 0], torch.tensor(-0.25), atol=0.05)


def test_symmetric_linear_braking_rate_limiter():
    """Garante frenagem linear simetrica (sem multiplicador 3x que causava stoppie no Jackal)."""
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnActionsCfg
    from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityAction, DifferentialDriveVelocityActionCfg

    barn_cfg = BarnActionsCfg().diff_drive
    assert barn_cfg.max_linear_velocity == 1.0
    assert barn_cfg.max_angular_velocity == 1.5
    assert barn_cfg.max_linear_acceleration == 1.5
    assert barn_cfg.max_angular_acceleration == 2.5
    assert barn_cfg.enable_dwa_filter is False
    assert barn_cfg.enable_recovery is False

    cfg = DifferentialDriveVelocityActionCfg(
        asset_name="robot",
        wheel_left_joint_name="left",
        wheel_right_joint_name="right",
        wheel_radius=0.098,
        wheel_base=0.3755,
        min_linear_velocity=-0.20,
        max_linear_velocity=1.0,
        max_angular_velocity=1.5,
        max_linear_acceleration=1.5,
        max_angular_acceleration=2.5,
        enable_dwa_filter=False,
        enable_recovery=False,
    )

    env = MagicMock()
    env.device = "cpu"
    env.num_envs = 1
    env.step_dt = 0.04
    robot = MagicMock()
    robot.device = "cpu"
    robot.num_envs = 1
    robot.find_joints = MagicMock(side_effect=[([0], ["left"]), ([1], ["right"])])
    env.scene.__getitem__.return_value = robot

    action_term = DifferentialDriveVelocityAction(cfg, env)
    action_term._processed_actions[0, 0] = 1.0
    action_term._processed_actions[0, 1] = 1.5

    # Comando de frenagem total e inversao angular no mesmo passo
    action_term.process_actions(torch.tensor([[-1.0, -1.0]]))

    # max_dv = 1.5 * 0.04 = 0.06 m/s (antes era 3x = 0.18 m/s)
    # max_dw = 2.5 * 0.04 = 0.10 rad/s
    assert torch.isclose(action_term.processed_actions[0, 0], torch.tensor(0.94), atol=1e-5)
    assert torch.isclose(action_term.processed_actions[0, 1], torch.tensor(1.40), atol=1e-5)


def test_select_barn_worlds():
    from rl_nav.tasks.nav.barn_loader import select_barn_worlds

    assert select_barn_worlds("test") == list(BARN_TEST_WORLDS)
    assert select_barn_worlds("test", world_start=200, world_end=201) == [200]
    with pytest.raises(ValueError):
        select_barn_worlds("test", world_start=10, world_end=10)


def test_curriculum_pool_grows_from_easiest_worlds():
    from rl_nav.tasks.nav.mdp.events import curriculum_pool_size

    assert curriculum_pool_size(250, step=0, curriculum_steps=1000, start_fraction=1 / 3) == 84
    assert curriculum_pool_size(250, step=500, curriculum_steps=1000, start_fraction=1 / 3) == 167
    assert curriculum_pool_size(250, step=5000, curriculum_steps=1000, start_fraction=1 / 3) == 250
    assert curriculum_pool_size(250, step=0, curriculum_steps=0, start_fraction=1 / 3) == 250


def test_hlp_trains_without_curriculum():
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import JackalBarnMOPPOEnvCfg
    from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg

    assert JackalBarnMOPPOEnvCfg().events.reset_barn_obstacles.params["curriculum_steps"] > 0
    assert JackalBarnHLPEnvCfg().events.reset_barn_obstacles.params["curriculum_steps"] == 0


def test_hlp_utility_includes_llp_safety_cost():
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnRewardsCfg
    from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import HLP_SAFETY_COST_SCALE, JackalBarnHLPEnvCfg

    llp = BarnRewardsCfg()
    hlp = JackalBarnHLPEnvCfg().rewards
    for name in ("safety_penalty", "speed_near_obstacle_penalty"):
        assert getattr(hlp, name).func is getattr(llp, name).func
        assert getattr(hlp, name).params == getattr(llp, name).params
        assert getattr(hlp, name).weight == HLP_SAFETY_COST_SCALE * getattr(llp, name).weight


def test_failure_penalty_counts_failures_but_not_success_or_timeout():
    from types import SimpleNamespace

    from rl_nav.tasks.nav.mdp.rewards import failure_terminated

    terms = {
        "target_reached": torch.tensor([False, True, False, False]),
        "collision": torch.tensor([True, True, False, False]),
        "impact": torch.tensor([False, False, True, False]),
    }
    manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)
    env = SimpleNamespace(termination_manager=manager)
    assert failure_terminated(env).tolist() == [1.0, 0.0, 1.0, 0.0]


def test_hlp_uses_fixed_learning_rate():
    from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg

    algorithm = JackalBarnHLPPPORunnerCfg().algorithm
    assert algorithm.schedule == "fixed"
    assert algorithm.learning_rate == 3.0e-4
