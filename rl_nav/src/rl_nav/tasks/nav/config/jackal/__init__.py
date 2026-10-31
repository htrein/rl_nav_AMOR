from __future__ import annotations

import gymnasium as gym
from . import agents
from .jackal_cfg import JACKAL_CFG

gym.register(
    id="RLNav-Jackal-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:JackalNavEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="RLNav-Jackal-MOPPO-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:JackalNavMOPPOEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.moppo_cfg:JackalMOPPORunnerCfg",
    },
)

gym.register(
    id="RLNav-Jackal-BARN-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.barn_env_cfg:JackalBarnEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:JackalBarnPPORunnerCfg",
    },
)

gym.register(
    id="RLNav-Jackal-BARN-MOPPO-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.barn_env_cfg:JackalBarnMOPPOEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.moppo_cfg:JackalBarnMOPPORunnerCfg",
    },
)

gym.register(
    id="RLNav-Jackal-BARN-HLP-v0",
    entry_point="rl_nav.tasks.nav.barn_hlp_env:JackalBarnHLPEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.barn_hlp_env_cfg:JackalBarnHLPEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.hlp_ppo_cfg:JackalBarnHLPPPORunnerCfg",
    },
)

