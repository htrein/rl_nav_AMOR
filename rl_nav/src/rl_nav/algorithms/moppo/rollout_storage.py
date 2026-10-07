from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO:
# Extensao minima de RolloutStorage para tensores multiobjetivo em GPU.
#
# Referencias:
# - Alegre et al., "AMOR: Adapting Multi-Objective Reinforcement Learning
#   for Character Animation and Locomotion", ACM SIGGRAPH 2025 (Secao 4).
# - Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep
#   Reinforcement Learning", CoRL 2022.
# ==============================================================================

import torch
from rsl_rl.storage.rollout_storage import RolloutStorage


class MOPPORolloutStorage(RolloutStorage):
    """Buffer de transicoes multiobjetivo em GPU que herda do RolloutStorage oficial do RSL-RL."""

    def __init__(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        obs,
        actions_shape: tuple[int, ...] | list[int],
        num_objectives: int = 3,
        device: str = "cpu",
    ) -> None:
        super().__init__("rl", num_envs, num_transitions_per_env, obs, actions_shape, device)
        self.num_objectives = num_objectives

        # Redimensiona tensores para suportar as K componentes da fronteira de Pareto
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, num_objectives, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, num_objectives, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, num_objectives, device=self.device)
        self.preferences = torch.zeros(num_transitions_per_env, num_envs, num_objectives, device=self.device)

    def add_transition(self, transition: RolloutStorage.Transition) -> None:
        """Registra transicao no buffer preservando dimensionalidade K."""
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("MOPPO Rollout buffer overflow. Chame clear() antes de novo ciclo de coleta.")

        self.observations[self.step].copy_(transition.observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, self.num_objectives))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values.view(-1, self.num_objectives))
        if hasattr(transition, "preferences") and transition.preferences is not None:
            self.preferences[self.step].copy_(transition.preferences.view(-1, self.num_objectives))
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))

        if self.distribution_params is None:
            self.distribution_params = tuple(
                torch.zeros(self.num_transitions_per_env, *p.shape, device=self.device)
                for p in transition.distribution_params
            )
        for i, p in enumerate(transition.distribution_params):
            self.distribution_params[i][self.step].copy_(p)

        self.step += 1
