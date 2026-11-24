from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from unittest.mock import MagicMock

import torch

from rl_nav.tasks.nav.mdp.clearance import (
    JACKAL_HALF_LENGTH_M,
    JACKAL_HALF_WIDTH_M,
    compute_lidar_clearance_to_footprint,
)
from rl_nav.tasks.nav.mdp.observations import (
    local_path_horizon_in_robot_frame,
    online_local_goal_in_robot_frame,
    privileged_reference_path_critic_features,
)
from rl_nav.tasks.nav.planner import (
    AStarPlanner2D,
    cell_to_xy,
    descend,
    distance_field,
    inflate,
    mark_hits,
    plan_astar_2d,
    xy_to_cell,
)


def test_planner_xy_and_cell_transforms():
    """Valida conversao bidirecional entre coordenadas do mundo (m) e indices da grade (row, col)."""
    origin = (-2.5, -7.0)
    res = 0.10

    # Ponto (-2.45, -6.95) deve mapear na celula (row=0, col=0)
    xy = torch.tensor([[-2.45, -6.95], [0.05, 0.05]], dtype=torch.float32)
    cells = xy_to_cell(xy, origin, res)
    assert cells[0, 0].item() == 0 and cells[0, 1].item() == 0
    assert cells[1, 0].item() == 70 and cells[1, 1].item() == 25

    # Reversao cell_to_xy retorna o centro da celula
    center = cell_to_xy(cells[:1], origin, res)
    assert torch.allclose(center, torch.tensor([[-2.45, -6.95]], dtype=torch.float32), atol=1e-5)


def test_planner_mark_hits_and_inflate():
    """Valida marcacao de ocupacao por LiDAR e inflacao pelo raio do robo."""
    num_envs = 2
    h, w = 40, 40
    origin = (-2.0, -2.0)
    res = 0.10

    occ = torch.zeros((num_envs, h, w), dtype=torch.bool)
    hits = torch.tensor(
        [
            [[0.0, 0.0], [5.0, 5.0]],  # hit dentro da grade e hit fora da grade
            [[-1.0, -1.0], [0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor([[True, True], [True, False]], dtype=torch.bool)

    mark_hits(occ, hits, valid, origin, res)

    # Celula central em (0.0, 0.0) -> col = 20, row = 20
    assert occ[0, 20, 20].item() is True
    # Hit fora da grade (5.0, 5.0) nao marca
    assert occ.sum().item() == 2

    # Inflacao por raio 0.22 m (~2 celulas de raio)
    inflated = inflate(occ, radius_m=0.22, resolution_m=res)
    assert inflated[0, 20, 20].item() is True
    assert inflated[0, 22, 20].item() is True
    assert inflated[0, 25, 20].item() is False


def test_planner_distance_field_and_descend():
    """Valida geracao de campo de distancias e descida de gradiente contornando obstaculo."""
    h, w = 30, 30
    res = 0.10

    # Parede obstaculo bloqueando o caminho direto row 15, cols 10..20
    lethal = torch.zeros((1, h, w), dtype=torch.bool)
    lethal[0, 15, 10:21] = True

    # Alvo na linha 25, coluna 15; partida na linha 5, coluna 15
    goal_cells = torch.tensor([[25, 15]], dtype=torch.long)
    start_cells = torch.tensor([[5, 15]], dtype=torch.long)

    dist = distance_field(lethal, goal_cells, res)
    assert dist[0, 25, 15].item() == 0.0
    assert not math.isinf(dist[0, 5, 15].item())
    assert math.isinf(dist[0, 15, 15].item())  # celula letal inatingivel

    # Caminho desce gradiente
    waypoint_cells = descend(dist, start_cells, num_steps=8)
    assert waypoint_cells[0, 0].item() > start_cells[0, 0].item()


def test_footprint_clearance_sdf_jackal():
    """Valida o calculo analitico de folga (SDF) com a carcaça retangular do Clearpath Jackal."""
    num_envs = 1
    num_rays = 4

    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    sensor.data.pos_w.torch = torch.zeros((num_envs, 3), dtype=torch.float32)

    robot = MagicMock()
    robot.data.root_pos_w.torch = torch.zeros((num_envs, 3), dtype=torch.float32)
    # Robo alinhado ao eixo X global (sem rotacao: quat = [1, 0, 0, 0])
    robot.data.root_quat_w.torch = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    # 4 feixes:
    # 0: Frente (x = 0.254 + 0.10 = 0.354, y = 0.0) -> folga exata 0.10 m
    # 1: Lateral (x = 0.0, y = 0.215 + 0.20 = 0.415) -> folga exata 0.20 m
    # 2: Quina (x = 0.254 + 0.03, y = 0.215 + 0.04) -> folga sqrt(0.03^2 + 0.04^2) = 0.05 m
    # 3: Ponto dentro da carcaça (x = 0.10, y = 0.10) -> penetracao negativa
    sensor.data.ray_hits_w.torch = torch.tensor(
        [[
            [JACKAL_HALF_LENGTH_M + 0.10, 0.0, 0.0],
            [0.0, JACKAL_HALF_WIDTH_M + 0.20, 0.0],
            [JACKAL_HALF_LENGTH_M + 0.03, JACKAL_HALF_WIDTH_M + 0.04, 0.0],
            [0.10, 0.10, 0.0],
        ]],
        dtype=torch.float32,
    )

    clearance = compute_lidar_clearance_to_footprint(sensor, robot)
    # Menor folga entre todos os raios e a penetracao negativa no raio 3
    assert clearance.item() < 0.0

    # Testando apenas com o raio da quina
    sensor.data.ray_hits_w.torch = torch.tensor(
        [[[JACKAL_HALF_LENGTH_M + 0.03, JACKAL_HALF_WIDTH_M + 0.04, 0.0]]],
        dtype=torch.float32,
    )
    clearance_corner = compute_lidar_clearance_to_footprint(sensor, robot)
    assert torch.isclose(clearance_corner, torch.tensor([0.05]), atol=1e-4)


def test_observations_online_local_goal_and_privileged_critic():
    """Valida geracao de objetivo local online para ator e features privilegiadas para o critico."""
    num_envs = 2

    # Mock do ambiente
    env = MagicMock()
    env.num_envs = num_envs
    env.device = "cpu"
    env.scene.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)

    robot = MagicMock()
    robot.data.root_pos_w.torch = torch.tensor([[0.0, -3.5, 0.08], [0.0, -3.5, 0.08]], dtype=torch.float32)
    robot.data.root_quat_w.torch = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    target = MagicMock()
    target.data.root_pos_w.torch = torch.tensor([[0.0, 6.5, 0.2], [0.0, 6.5, 0.2]], dtype=torch.float32)

    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    sensor.data.pos_w.torch = torch.tensor([[0.0, -3.5, 0.4], [0.0, -3.5, 0.4]], dtype=torch.float32)
    # Feixes que nao atingem obstaculos proximos (alcance maximo)
    sensor.data.ray_hits_w.torch = torch.full((num_envs, 90, 3), 4.0, dtype=torch.float32)

    env.scene = MagicMock()
    env.scene.__getitem__.side_effect = lambda k: {"robot": robot, "target": target}[k]
    env.scene.sensors = {"lidar": sensor}
    env.scene.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)
    env.barn_world_ids = torch.tensor([0, 1], dtype=torch.long)


    # 1. Objetivo local online (ator)
    local_goal = online_local_goal_in_robot_frame(env)
    assert local_goal.shape == (num_envs, 2)
    assert not torch.isnan(local_goal).any()
    # Em mapa limpo, deve apontar para frente (y positivo no frame global = x ou y relativo dependendo do heading)
    assert torch.norm(local_goal, dim=-1).min().item() > 0.5

    # 2. Features privilegiadas da rota de referencia (critico)
    critic_feat = privileged_reference_path_critic_features(env)
    assert critic_feat.shape == (num_envs, 5)
    assert not torch.isnan(critic_feat).any()
    # Distancia restante deve ser positiva
    assert bool(torch.all(critic_feat[:, 0] > 0.5))

    # 3. Horizonte multi-waypoint egocentrico (3 waypoints = 6 dimensoes)
    horizon_feat = local_path_horizon_in_robot_frame(env, horizon_steps=(2, 4, 6))
    assert horizon_feat.shape == (num_envs, 6)
    assert not torch.isnan(horizon_feat).any()
    d1 = torch.norm(horizon_feat[:, 0:2], dim=-1)
    d2 = torch.norm(horizon_feat[:, 2:4], dim=-1)
    d3 = torch.norm(horizon_feat[:, 4:6], dim=-1)
    assert bool(torch.all((d1 < d2) & (d2 < d3)))


def test_local_goal_rewards():
    """Valida o cálculo das recompensas analíticas guiadas pelo objetivo local online."""
    from rl_nav.tasks.nav.mdp.rewards import (
        local_goal_forward_velocity,
        local_goal_heading_penalty,
        local_goal_progress,
    )

    env = MagicMock()
    env.num_envs = 2
    # Local goal: [1.0, 0.0] (em frente) para env 0, [0.0, 1.0] (90 deg lateral) para env 1
    env._barn_cached_local_goal = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    robot = MagicMock()
    # Robô movendo para frente com vx = 0.5 m/s
    robot.data.root_lin_vel_b.torch = torch.tensor([[0.5, 0.0], [0.5, 0.0]], dtype=torch.float32)
    env.scene.__getitem__.side_effect = lambda k: robot

    prog = local_goal_progress(env)
    assert torch.isclose(prog[0], torch.tensor(0.5), atol=1e-3)
    assert torch.isclose(prog[1], torch.tensor(0.0), atol=1e-3)

    heading = local_goal_heading_penalty(env)
    assert torch.isclose(heading[0], torch.tensor(0.0), atol=1e-3)
    assert torch.isclose(heading[1], torch.tensor(1.0), atol=1e-3)

    fwd_vel = local_goal_forward_velocity(env)
    assert torch.isclose(fwd_vel[0], torch.tensor(0.5), atol=1e-3)
    assert torch.isclose(fwd_vel[1], torch.tensor(0.0), atol=1e-3)


def test_planner_descend_tensor_step_limits():
    """Valida descida de gradiente com limites per-env (lookahead adaptativo)."""
    h, w = 30, 30
    res = 0.10
    lethal = torch.zeros((2, h, w), dtype=torch.bool)
    goal_cells = torch.tensor([[25, 15], [25, 15]], dtype=torch.long)
    start_cells = torch.tensor([[5, 15], [5, 15]], dtype=torch.long)

    dist = distance_field(lethal, goal_cells, res)
    # env 0 desce 4 passos, env 1 desce 10 passos
    step_limits = torch.tensor([4, 10], dtype=torch.long)
    waypoints = descend(dist, start_cells, num_steps=step_limits)

    # env 1 deve ter avancado mais celulas em direcao ao objetivo (row 25) que env 0
    assert waypoints[0, 0].item() == 5 + 4
    assert waypoints[1, 0].item() == 5 + 10


def test_bottleneck_anticipation_contracts_lookahead():
    """Valida que um afunilamento a frente na rota contrai o lookahead antes de entrar no gargalo."""
    num_envs = 2
    env = MagicMock()
    env.num_envs = num_envs
    env.device = "cpu"
    env.scene = MagicMock()
    env.scene.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)

    robot = MagicMock()
    # Robo na entrada do labirinto (y = -2.5)
    robot.data.root_pos_w.torch = torch.tensor([[0.0, -2.5, 0.08], [0.0, -2.5, 0.08]], dtype=torch.float32)
    robot.data.root_quat_w.torch = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    # Sensor LiDAR sem obstaculos proximos (clearance amplo)
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    sensor.data.pos_w.torch = torch.tensor([[0.0, -2.5, 0.4], [0.0, -2.5, 0.4]], dtype=torch.float32)
    sensor.data.ray_hits_w.torch = torch.full((num_envs, 90, 3), 4.0, dtype=torch.float32)

    env.scene.__getitem__.side_effect = lambda k: robot
    env.scene.sensors = {"lidar": sensor}
    env.barn_world_ids = torch.tensor([0, 1], dtype=torch.long)

    # Sem antecipacao (ou clearance livre): lookahead maximo
    goal_normal = online_local_goal_in_robot_frame(
        env,
        adaptive_lookahead=False,
        lookahead_steps=5,
    )

    # Com antecipacao ativa e forçando clearance minimo estreito
    # Para isolar o teste, chamamos com lookahead minimo = 2 e maximo = 5
    goal_contracted = online_local_goal_in_robot_frame(
        env,
        adaptive_lookahead=True,
        min_lookahead_steps=2,
        max_lookahead_steps=5,
        anticipate_bottlenecks=True,
        robot_half_width_m=1.0,  # folga liquida vira 0 -> forca lookahead minimo
    )

    dist_normal = torch.norm(goal_normal, dim=-1)
    dist_contracted = torch.norm(goal_contracted, dim=-1)

    # Distancia do carrot point contraido deve ser significativamente menor que no lookahead normal
    assert bool(torch.all(dist_contracted < dist_normal))


def test_astar_planner_2d_inflated_clearance():
    """Valida geracao de rota A* com inflacao garantindo folga minima superior a largura do robo."""
    import numpy as np

    # Dois cilindros com vao estreito de 0.35 m (impassivel para Jackal com largura 0.43 m)
    # Cilindro A em (-0.25, 0.0), Cilindro B em (0.25, 0.0). Vao central = 0.50 - 2*0.075 = 0.35 m
    cylinders = np.array([[-0.25, 0.0], [0.25, 0.0]], dtype=np.float32)

    start = (0.0, -2.0)
    goal = (0.0, 2.0)

    # Com inflacao adequada (0.24 m), o A* nao deve passar pelo meio dos dois cilindros,
    # devendo contornar por fora (|x| > 0.40)
    path = plan_astar_2d(cylinders, start, goal, inflation_radius=0.24)
    assert path is not None
    assert len(path) >= 2

    # Verifica que em y proximo de 0, a rota contorna por fora
    mid_points = path[(path[:, 1] >= -0.3) & (path[:, 1] <= 0.3)]
    if len(mid_points) > 0:
        assert np.max(np.abs(mid_points[:, 0])) > 0.35

    # Valida folga minima de todos os pontos aos cilindros
    dists = np.min([np.min(np.linalg.norm(cylinders - pt, axis=1) - 0.075) for pt in path])
    assert dists >= 0.20


def test_astar_planner_dynamic_replan_from_arbitrary_pose():
    """Valida replanejamento online dinamico a partir de pose intermediaria desviada."""
    import numpy as np

    cylinders = np.array([[0.0, 1.0]], dtype=np.float32)
    robot_current_pose = (-0.8, 0.5)
    goal = (0.0, 6.5)

    planner = AStarPlanner2D()
    replan_path = planner.plan(cylinders, robot_current_pose, goal, inflation_radius=0.24)
    assert replan_path is not None
    assert np.allclose(replan_path[0], robot_current_pose, atol=1e-2)
    assert np.allclose(replan_path[-1], goal, atol=1e-2)




