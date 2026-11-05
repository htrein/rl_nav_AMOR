from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import pytest
import torch

from rl_nav.utils.morl_metrics import (
    compute_ugpi_lcb,
    expected_utility,
    generate_corner_weights,
    maximum_utility_loss,
    select_gpi_action,
    student_t_critical_value,
)


def test_student_t_critical_value():
    """Verifica calculo de valores criticos da distribuicao t de Student unilateral."""
    # Nivel 95% para nu = 3 (E=4) -> ~2.353
    t_95_3 = student_t_critical_value(confidence=0.95, degrees_of_freedom=3)
    assert math.isclose(t_95_3, 2.353, rel_tol=1e-2)

    # Nivel 99% para nu = 3 -> ~4.541
    t_99_3 = student_t_critical_value(confidence=0.99, degrees_of_freedom=3)
    assert math.isclose(t_99_3, 4.541, rel_tol=1e-2)

    # Nivel 90% para nu = 1 -> ~3.078
    t_90_1 = student_t_critical_value(confidence=0.90, degrees_of_freedom=1)
    assert math.isclose(t_90_1, 3.078, rel_tol=1e-2)


def test_compute_ugpi_lcb():
    """Valida calculo de Lower Confidence Bound sob distribuicao t e std."""
    mean = torch.tensor([[10.0, 5.0, 2.0]], dtype=torch.float32)
    std = torch.tensor([[2.0, 1.0, 0.5]], dtype=torch.float32)

    # Teste t-Student com E=4, confianca 0.95
    # penalty_factor = t_crit / sqrt(E) = 2.353 / 2.0 = 1.1765
    lcb_t = compute_ugpi_lcb(mean, std, ensemble_size=4, confidence=0.95, lcb_type="t_test")
    expected_lcb = mean - (2.353 / 2.0) * std
    assert torch.allclose(lcb_t, expected_lcb, atol=1e-2)
    # LCB deve ser estritamente menor que a media (penalidade conservadora)
    assert torch.all(lcb_t < mean)

    # Teste modo std com lambda=2.0
    lcb_std = compute_ugpi_lcb(mean, std, lcb_type="std", lambda_coef=2.0)
    assert torch.allclose(lcb_std, mean - 2.0 * std)


def test_generate_corner_weights():
    """Verifica geracao de corner weights no simplex Delta^(K-1)."""
    # K=3: 3 extremos puros + 3 pontos medios de aresta + 1 baricentro = 7 pontos
    corners = generate_corner_weights(num_objectives=3, include_edge_midpoints=True)
    assert corners.shape == (7, 3)

    # Todos os pesos devem somar 1.0 (simplex de probabilidade/preferencia)
    sums = corners.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums))
    assert torch.all(corners >= 0.0)

    # Apenas extremos puros (K=3 -> 3 pontos)
    extrema = generate_corner_weights(num_objectives=3, include_edge_midpoints=False)
    assert extrema.shape == (3, 3)
    assert torch.allclose(extrema, torch.eye(3))


def test_expected_utility_and_maximum_utility_loss():
    """Valida metricas de utilidade EU e MUL contra valores analiticos conhecidos."""
    # Duas politicas: pi_1 = [10.0, 0.0], pi_2 = [0.0, 10.0]
    returns = torch.tensor([[10.0, 0.0], [0.0, 10.0]], dtype=torch.float32)

    # Grade de 3 pesos: [1, 0], [0.5, 0.5], [0, 1]
    weights = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=torch.float32)

    # Para w=[1, 0]: max(10, 0) = 10
    # Para w=[0.5, 0.5]: max(5, 5) = 5
    # Para w=[0, 1]: max(0, 10) = 10
    # EU esperado = (10 + 5 + 10) / 3 = 25 / 3 = 8.3333
    eu = expected_utility(returns, weights)
    assert math.isclose(eu, 25.0 / 3.0, rel_tol=1e-3)

    # Se a fronteira de referencia tiver um ponto no meio [8.0, 8.0]
    ref_front = torch.tensor([[10.0, 0.0], [8.0, 8.0], [0.0, 10.0]], dtype=torch.float32)
    # No ponto [0.5, 0.5], o ref alcanca 8.0*0.5 + 8.0*0.5 = 8.0
    # Nosso returns alcanca max(5, 5) = 5.0
    # Perda = 8.0 - 5.0 = 3.0
    mul = maximum_utility_loss(returns, ref_front, weights)
    assert math.isclose(mul, 3.0, rel_tol=1e-3)


def test_select_gpi_action():
    """Verifica operador de selecao de acao via Generalized Policy Improvement (GPI)."""
    # Batch size 2, 3 politicas candidatas, acao de dimensao 2
    actions = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
    ], dtype=torch.float32)

    # Valores Q preditos para 2 objetivos:
    # Politica 0 foca no obj 0 (10.0, 0.0)
    # Politica 1 foca no obj 1 (0.0, 10.0)
    # Politica 2 e equilibrada (6.0, 6.0)
    q_vals = torch.tensor([
        [[10.0, 0.0], [0.0, 10.0], [6.0, 6.0]],
        [[10.0, 0.0], [0.0, 10.0], [6.0, 6.0]],
    ], dtype=torch.float32)

    # Ambiente 0 quer obj 0 puro: w=[1.0, 0.0] -> deve escolher acao 0 ([1.0, 0.0])
    # Ambiente 1 quer obj 1 puro: w=[0.0, 1.0] -> deve escolher acao 1 ([0.0, 1.0])
    preferences = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    selected = select_gpi_action(actions, q_vals, preferences)
    assert torch.allclose(selected[0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(selected[1], torch.tensor([0.0, 1.0]))
