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
    JACKAL_NAV_INSCRIBED_RADIUS_M,
    online_local_goal_in_robot_frame,
    privileged_reference_path_critic_features,
)
from rl_nav.tasks.nav.planner import (
    cell_to_xy,
    descend,
    distance_field,
    inflate,
    mark_hits,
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



def test_planner_does_not_route_through_gap_narrower_than_robot():
    """Com inflacao abaixo da meia-largura do Jackal o caminho passava por frestas onde o robo nao cabe
    e a LLP parava diante delas ate o timeout (mundo 0 do BARN)."""
    assert JACKAL_NAV_INSCRIBED_RADIUS_M >= JACKAL_HALF_WIDTH_M
    h, w, res = 40, 40, 0.05
    # Parede na linha 20 com uma fresta de 0.40 m, menor que a largura do Jackal (0.43 m).
    occ = torch.zeros((1, h, w), dtype=torch.bool)
    occ[0, 20, :] = True
    occ[0, 20, 16:24] = False
    goal = torch.tensor([[35, 20]])
    start = torch.tensor([[5, 20]])
    lethal = inflate(occ, radius_m=JACKAL_NAV_INSCRIBED_RADIUS_M, resolution_m=res)
    dist = distance_field(lethal, goal, resolution_m=res, start_cells=start)
    assert math.isinf(dist[0, 5, 20].item())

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


def _make_lidar_env(hits_xy: torch.Tensor, world_ids: list[int]):
    """Ambiente mock com robo em (0, -3.5) olhando para +x e alvo em (0, 6.5)."""
    num_envs = hits_xy.shape[0]
    env = MagicMock()
    env.num_envs = num_envs
    env.device = "cpu"

    robot = MagicMock()
    robot.data.root_pos_w.torch = torch.tensor([[0.0, -3.5, 0.08]] * num_envs)
    robot.data.root_quat_w.torch = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * num_envs)  # identidade (x, y, z, w)
    target = MagicMock()
    target.data.root_pos_w.torch = torch.tensor([[0.0, 6.5, 0.2]] * num_envs)
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    sensor.data.pos_w.torch = torch.tensor([[0.0, -3.5, 0.4]] * num_envs)
    sensor.data.ray_hits_w.torch = torch.cat([hits_xy, torch.full((*hits_xy.shape[:2], 1), 0.4)], dim=-1)

    env.scene = MagicMock()
    env.scene.__getitem__.side_effect = lambda k: {"robot": robot, "target": target}[k]
    env.scene.sensors = {"lidar": sensor}
    env.scene.env_origins = torch.zeros((num_envs, 3))
    env.barn_world_ids = torch.tensor(world_ids, dtype=torch.long)
    env._barn_costmap_occupancy = None
    env._barn_costmap_dist = None
    env._barn_costmap_stale = None
    env._barn_costmap_calls = 0
    return env


def test_local_goal_free_space_points_one_meter_toward_target():
    """Sem obstaculos observados, o objetivo local fica a ~1 m na direcao do alvo (APPLR)."""
    no_hits = torch.full((1, 90, 2), 100.0)
    env = _make_lidar_env(no_hits, [0])
    waypoints = online_local_goal_in_robot_frame(env).view(1, 3, 2)
    # Robo olha para +x global; o alvo esta em +y global, logo a esquerda no frame do robo.
    assert torch.allclose(waypoints[0, :, 0], torch.zeros(3), atol=0.15)
    assert torch.allclose(waypoints[0, :, 1], torch.tensor([0.5, 1.0, 1.5]), atol=0.1)
    assert torch.equal(env._barn_cached_local_goal, waypoints[:, 1])


def test_local_goal_ignores_unobserved_ground_truth_obstacles():
    """O ator so ve o que o LiDAR observou: trocar o mundo BARN sem mudar os impactos nao muda o objetivo."""
    no_hits = torch.full((1, 90, 2), 100.0)
    goal_world_0 = online_local_goal_in_robot_frame(_make_lidar_env(no_hits, [0]))
    goal_world_150 = online_local_goal_in_robot_frame(_make_lidar_env(no_hits, [150]))
    assert torch.allclose(goal_world_0, goal_world_150)


def test_local_goal_deviates_around_observed_wall():
    """Uma parede observada bloqueando o caminho reto desvia o objetivo local lateralmente."""
    wall_x = torch.linspace(-0.6, 0.6, 30)
    wall = torch.stack([wall_x, torch.full_like(wall_x, -2.9)], dim=-1).unsqueeze(0)
    free = online_local_goal_in_robot_frame(_make_lidar_env(torch.full((1, 30, 2), 100.0), [0]))[:, 2:4]
    blocked = online_local_goal_in_robot_frame(_make_lidar_env(wall, [0]))[:, 2:4]
    # No frame do robo, y e o avanco em direcao ao alvo e x e o desvio lateral.
    assert abs(blocked[0, 0].item()) > abs(free[0, 0].item()) + 0.3


def test_privileged_critic_features_use_reference_path():
    """O critico assimetrico recebe distancia restante, tangente e desvio da rota de referencia."""
    env = _make_lidar_env(torch.full((2, 90, 2), 100.0), [0, 1])
    critic_feat = privileged_reference_path_critic_features(env)
    assert critic_feat.shape == (2, 5)
    assert not torch.isnan(critic_feat).any()
    assert bool(torch.all(critic_feat[:, 0] > 0.5))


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


def test_local_goal_follows_straight_line_until_first_replan_after_reset():
    """Logo apos o reset, antes do replanejamento periodico, o objetivo local e a reta ate o alvo."""
    wall_x = torch.linspace(-0.6, 0.6, 30)
    wall = torch.stack([wall_x, torch.full_like(wall_x, -2.9)], dim=-1).unsqueeze(0)
    env = _make_lidar_env(wall, [0])
    env._barn_costmap_calls = 1
    online_local_goal_in_robot_frame(env)
    goal = env._barn_cached_local_goal
    assert abs(goal[0, 0].item()) < 1e-4
    assert torch.isclose(goal[0, 1], torch.tensor(1.0), atol=1e-4)

