from __future__ import annotations

from isaaclab.utils import configclass
from .rsl_rl_ppo_cfg import JackalBarnPPORunnerCfg, PPORunnerCfg


@configclass
class JackalMOPPORunnerCfg(PPORunnerCfg):
    """Configuração do agente de navegação multiobjetivo MOPPO para o Clearpath Jackal."""

    experiment_name: str = "jackal_nav_moppo"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.class_name = "rl_nav.algorithms.moppo:MOPPO"
        self.algorithm.entropy_coef = 0.006


TASK_AND_COLLISION_TERMS = ["progress", "target_reached", "collision_penalty"]

BARN_OBJECTIVE_TERM_MAPPING = {
    "0": [*TASK_AND_COLLISION_TERMS, "forward_vel"],
    "1": [*TASK_AND_COLLISION_TERMS, "safety_penalty"],
    "2": [*TASK_AND_COLLISION_TERMS, "action_rate", "spin_penalty", "heading_penalty"],
}


@configclass
class JackalBarnMOPPORunnerCfg(JackalBarnPPORunnerCfg):
    """Configuracao do agente multiobjetivo MOPPO para o Clearpath Jackal no benchmark BARN."""

    experiment_name: str = "jackal_barn_moppo"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.class_name = "rl_nav.algorithms.moppo:MOPPO"
        self.algorithm.entropy_coef = 0.002
        self.algorithm.objective_term_mapping = BARN_OBJECTIVE_TERM_MAPPING
        # 1 / (1 - gamma) = 500 passos a 25 Hz, cobrindo os ~20 s tipicos de travessia do BARN.
        self.algorithm.gamma = 0.998
