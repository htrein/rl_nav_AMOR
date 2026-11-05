from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO:
# Configuracao do agente MOPPO herdando diretamente da configuracao oficial PPO.
#
# Referencias:
# - Alegre et al., "AMOR: Adapting Multi-Objective Reinforcement Learning for
#   Character Animation and Locomotion", ACM SIGGRAPH 2025.
# ==============================================================================

from isaaclab.utils import configclass
from .rsl_rl_ppo_cfg import PPORunnerCfg


@configclass
class HuskyMOPPORunnerCfg(PPORunnerCfg):
    """Configuracao do agente de navegacao multiobjetivo MOPPO para o Husky A200."""

    experiment_name: str = "husky_nav_moppo"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.class_name = "rl_nav.algorithms.moppo:MOPPO"
        self.algorithm.entropy_coef = 0.006
        # Parametros de incerteza epistemica uGPI (Alegre et al., JAAMAS 2026) para ablacoes
        self.algorithm.use_ugpi_lcb = False
        self.algorithm.ugpi_confidence = 0.95
        self.algorithm.ugpi_lcb_type = "t_test"
        self.algorithm.ugpi_lambda = 1.0
        self.algorithm.ugpi_ensemble_size = 4
