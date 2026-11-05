from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Configuracao do algoritmo PPO para a Politica de Alto Nivel (HLP) no BARN.
# Referencias Oficiais:
# - Xiao et al., "APPLR", IEEE RA-L / ICRA 2021.
# - Alegre et al., "AMOR", ACM TOG / SIGGRAPH 2025.
# ==============================================================================

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

from .rsl_rl_ppo_cfg import JackalBarnPPORunnerCfg


@configclass
class JackalBarnHLPPPORunnerCfg(JackalBarnPPORunnerCfg):
    """Configuracao do algoritmo PPO para treinamento da Politica de Alto Nivel (HLP)."""

    num_steps_per_env = 32
    max_iterations = 1200
    save_interval = 50
    experiment_name = "jackal_barn_hlp"

    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8, std_type="log"),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
