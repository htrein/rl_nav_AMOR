import gymnasium as gym
from . import agents
from .husky_cfg import HUSKY_CFG
print("==============================")
print("TYPE OF SPAWN:", type(HUSKY_CFG.spawn))
print("==============================")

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
