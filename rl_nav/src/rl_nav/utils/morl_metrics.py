from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E FORMULACAO ANALITICA:
# Modulo de metricas e utilitarios analiticos de MORL (Multi-Objective RL).
# Implementa calculos formais baseados em Alegre et al. (JAAMAS 2026):
# 1. Lower Confidence Bound (uGPI LCB) baseado na distribuicao t de Student (Eq. 12).
# 2. Enumeracao de corner weights no simplex de Pareto (Definicao 1 e Teorema 1).
# 3. Expected Utility (EU) e Maximum Utility Loss (MUL) (Secao 5).
# 4. Operador de selecao de politicas via Generalized Policy Improvement (Eq. 77).
#
# Referencias:
# - Alegre et al., "Generalized policy improvement for efficient and robust
#   multi-objective reinforcement learning", Autonomous Agents and Multi-Agent
#   Systems (JAAMAS), 40:12, 2026.
# - Roijers, D. M., "Multi-objective decision-theoretic planning", PhD thesis,
#   University of Amsterdam, 2016.
# ==============================================================================

import math
import torch


def student_t_critical_value(confidence: float = 0.95, degrees_of_freedom: int = 3) -> float:
    """Retorna o valor critico t_(1-delta, nu) para distribuicao t de Student unilateral.

    Utiliza tabela analitica com aproximacao de Cornish-Fisher para graus de liberdade
    arbitrarios sem necessidade de dependencia externa pesada.

    Args:
        confidence: Nivel de confianca 1 - delta (ex: 0.90, 0.95, 0.99).
        degrees_of_freedom: Graus de liberdade nu = E - 1.

    Returns:
        Valor critico t positivo.
    """
    df = max(1, int(degrees_of_freedom))
    alpha = max(1e-4, min(0.5, 1.0 - confidence))

    # Tabela exata para niveis de confianca tipicos (unilateral)
    table_90 = {1: 3.078, 2: 1.886, 3: 1.638, 4: 1.533, 5: 1.476, 9: 1.383}
    table_95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 9: 1.833}
    table_99 = {1: 31.821, 2: 6.965, 3: 4.541, 4: 3.747, 5: 3.365, 9: 2.821}

    if abs(confidence - 0.95) < 0.015 and df in table_95:
        return table_95[df]
    if abs(confidence - 0.99) < 0.005 and df in table_99:
        return table_99[df]
    if abs(confidence - 0.90) < 0.015 and df in table_90:
        return table_90[df]

    # Aproximacao analitica de Cornish-Fisher baseada no quantil normal
    # z_p aproximado para alpha via Abramowitz e Stegun
    t_val = math.sqrt(-2.0 * math.log(alpha))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    z = t_val - ((c2 * t_val + c1) * t_val + c0) / (((d3 * t_val + d2) * t_val + d1) * t_val + 1.0)

    # Expansao de Cornish-Fisher de ordem 2 para t de Student
    z2 = z * z
    t_cf = z + (z * (z2 + 1.0)) / (4.0 * df) + (z * (z2 * (5.0 * z2 + 16.0) + 3.0)) / (96.0 * df * df)
    return float(max(0.5, t_cf))


def compute_ugpi_lcb(
    mean: torch.Tensor,
    std: torch.Tensor,
    ensemble_size: int = 4,
    confidence: float = 0.95,
    lcb_type: str = "t_test",
    lambda_coef: float = 1.0,
) -> torch.Tensor:
    """Calcula o Lower Confidence Bound (LCB) para mitigar superestimacao epistemica.

    Formula de Alegre et al. (2026), Eq. 12:
    LCB = mean - (t_{1-delta, E-1} / sqrt(E)) * std

    Args:
        mean: Tensor com as medias das estimativas (batch, K).
        std: Tensor com os desvios padrao das estimativas (batch, K).
        ensemble_size: Tamanho do ensemble E (minimo 2).
        confidence: Nivel de confianca unilateral 1 - delta.
        lcb_type: 't_test' (baseado em Student-t) ou 'std' (mean - lambda * std).
        lambda_coef: Fator multiplicativo se lcb_type for 'std'.

    Returns:
        Tensor com o limite inferior de confianca no mesmo formato de mean.
    """
    if lcb_type == "std":
        return mean - float(lambda_coef) * std

    e_size = max(2, int(ensemble_size))
    df = e_size - 1
    t_crit = student_t_critical_value(confidence=confidence, degrees_of_freedom=df)
    penalty_factor = t_crit / math.sqrt(e_size)
    return mean - penalty_factor * std


def generate_corner_weights(
    num_objectives: int = 3,
    include_edge_midpoints: bool = True,
    device: str = "cpu",
) -> torch.Tensor:
    """Gera os pesos de suporte e vertices canônicos (corner weights) do simplex Delta^(K-1).

    Conforme Teorema 1 de Alegre et al. (2026), os corner weights contem os pontos
    onde a perda maxima de utilidade ocorre.

    Args:
        num_objectives: Numero de objetivos K.
        include_edge_midpoints: Se True, inclui pontos medios de transicao entre pares de objetivos.
        device: Dispositivo de destino do tensor.

    Returns:
        Tensor de formato (M, num_objectives) com pesos normalizados sum(w) = 1.
    """
    weights: list[list[float]] = []

    # 1. Vertices canônicos (extremos puros)
    for i in range(num_objectives):
        w = [0.0] * num_objectives
        w[i] = 1.0
        weights.append(w)

    # 2. Pontos medios de aresta (transicao entre pares)
    if include_edge_midpoints and num_objectives > 1:
        for i in range(num_objectives):
            for j in range(i + 1, num_objectives):
                w = [0.0] * num_objectives
                w[i] = 0.5
                w[j] = 0.5
                weights.append(w)

        # 3. Baricentro central
        weights.append([1.0 / num_objectives] * num_objectives)

    tensor_w = torch.tensor(weights, dtype=torch.float32, device=device)
    return tensor_w


def expected_utility(returns: torch.Tensor, weight_grid: torch.Tensor) -> float:
    """Calcula o Expected Utility (EU) de um conjunto de politicas sobre uma grade de pesos.

    EU(Pi) = E_{w ~ W}[max_{pi in Pi} (v^pi . w)] (Alegre et al., 2026, Secao 5).

    Args:
        returns: Tensor (N, K) contendo os vetores de retorno de N politicas avaliadas.
        weight_grid: Tensor (M, K) contendo M vetores de peso normalizados cobrindo o simplex.

    Returns:
        Valor escalar do EU medio.
    """
    if returns.ndim == 1:
        returns = returns.unsqueeze(0)
    # scalarized: (N, M) = returns (N, K) @ weight_grid.T (K, M)
    scalarized = torch.matmul(returns, weight_grid.T)
    # Para cada peso m, seleciona a melhor politica max_i (v_i . w_m)
    best_per_weight, _ = torch.max(scalarized, dim=0)
    return float(best_per_weight.mean().item())


def maximum_utility_loss(
    returns: torch.Tensor,
    reference_front: torch.Tensor,
    weight_grid: torch.Tensor,
) -> float:
    """Calcula o Maximum Utility Loss (MUL) em relacao a uma fronteira de referencia otima.

    MUL(Pi) = max_{w in W} (max_{v* in F*} (v* . w) - max_{v in V} (v . w)) (Eq. 8).

    Args:
        returns: Tensor (N, K) contendo os vetores de retorno obtidos.
        reference_front: Tensor (R, K) contendo os vetores da fronteira de Pareto de referencia.
        weight_grid: Tensor (M, K) contendo M vetores de peso cobrindo o simplex.

    Returns:
        Valor escalar da perda maxima de utilidade (>= 0).
    """
    if returns.ndim == 1:
        returns = returns.unsqueeze(0)
    if reference_front.ndim == 1:
        reference_front = reference_front.unsqueeze(0)

    actual_scalarized = torch.matmul(returns, weight_grid.T)
    best_actual, _ = torch.max(actual_scalarized, dim=0)

    ref_scalarized = torch.matmul(reference_front, weight_grid.T)
    best_ref, _ = torch.max(ref_scalarized, dim=0)

    diff = torch.clamp(best_ref - best_actual, min=0.0)
    return float(diff.max().item())


def select_gpi_action(
    candidate_actions: torch.Tensor,
    candidate_q_values: torch.Tensor,
    preference: torch.Tensor,
) -> torch.Tensor:
    """Seleciona acao via Generalized Policy Improvement (GPI) em espaco continuo (Eq. 77).

    pi_GPI(s; w) = argmax_{a in A_cand} max_{w' in M} (Q(s, a, w') . w)

    Args:
        candidate_actions: Tensor (B, M, action_dim) com acoes das M politicas de suporte.
        candidate_q_values: Tensor (B, M, num_objectives) com valores Q preditos.
        preference: Tensor (B, num_objectives) com o vetor de preferencia ativo.

    Returns:
        Tensor (B, action_dim) contendo a acao otima de acordo com o operador GPI.
    """
    # Escalarizacao dos valores Q pelo vetor w ativo: (B, M)
    scalarized_q = torch.sum(candidate_q_values * preference.unsqueeze(1), dim=-1)
    best_idx = torch.argmax(scalarized_q, dim=-1)  # (B,)

    batch_indices = torch.arange(candidate_actions.shape[0], device=candidate_actions.device)
    return candidate_actions[batch_indices, best_idx]
