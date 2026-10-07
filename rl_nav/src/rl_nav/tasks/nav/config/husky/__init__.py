from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
from . import agents
from .husky_cfg import HUSKY_CFG

# Tarefa monobijetivo padrao (PPO convencional)
gym.register(
    id="RLNav-Husky-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HuskyNavEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Tarefa multiobjetivo (MOPPO / AMOR-Nav) condicionada ao vetor de preferencias w in Delta^K
gym.register(
    id="RLNav-Husky-MOPPO-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HuskyNavMOPPOEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.moppo_cfg:HuskyMOPPORunnerCfg",
    },
)
