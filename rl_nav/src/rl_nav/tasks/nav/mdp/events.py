from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Procedimento de amostragem de vetor de preferencias w in Delta^K via distribuicao
# de Dirichlet w ~ Dir(alpha) para cobertura da Fronteira de Pareto.
#
# Referencia:
# - Alegre, L. N. et al., "AMOR: Adapting Multi-Objective Reinforcement Learning
#   for Character Animation and Locomotion", ACM Transactions on Graphics (TOG),
#   Proceedings of ACM SIGGRAPH 2025, Secao 4 ("Algorithmic Extensions - MOPPO").
# - Yang, R., Sun, X., & Narasimhan, K., "A Generalized Algorithm for Multi-Objective
#   Reinforcement Learning and Policy Adaptation", NeurIPS 2019.
# ==============================================================================

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def sample_preference_vector(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice,
    alpha: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> None:
    """Amostra vetores de preferencia de Pareto w ~ Dir(alpha) para os ambientes indicados.

    Garante amostragem uniforme sobre o simplex Delta^(K-1) quando alpha = (1.0, 1.0, 1.0),
    condicionando a politica multiobjetivo pi(a | s, w) e o critico vetorial V(s, w).

    Args:
        env: Instancia do ambiente ManagerBasedRLEnv.
        env_ids: Indices dos ambientes a serem reamostrados no reset. Se None, aplica a todos.
        alpha: Parametros de concentracao da distribuicao de Dirichlet (K dimensoes).
    """
    if env_ids is None:
        env_ids = slice(None)

    num_objectives = len(alpha)

    if not hasattr(env, "preference_vector"):
        env.preference_vector = torch.full(
            (env.num_envs, num_objectives),
            1.0 / num_objectives,
            device=env.device,
            dtype=torch.float32,
        )

    if getattr(env, "fixed_preference_vector", None) is not None:
        if isinstance(env_ids, slice):
            env.preference_vector[:] = env.fixed_preference_vector
        elif len(env_ids) > 0:
            env.preference_vector[env_ids] = env.fixed_preference_vector
        return

    alpha_tensor = torch.tensor(alpha, device=env.device, dtype=torch.float32)
    dist = torch.distributions.dirichlet.Dirichlet(alpha_tensor)

    if isinstance(env_ids, slice):
        n_samples = env.num_envs
        env.preference_vector[:] = dist.sample((n_samples,))
    else:
        n_samples = len(env_ids)
        if n_samples > 0:
            env.preference_vector[env_ids] = dist.sample((n_samples,))

