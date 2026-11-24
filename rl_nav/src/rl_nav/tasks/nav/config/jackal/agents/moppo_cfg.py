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


TASK_AND_COLLISION_TERMS = ["progress", "forward_vel", "target_reached", "collision_penalty", "alive"]

BARN_OBJECTIVE_TERM_MAPPING = {
    "0": [*TASK_AND_COLLISION_TERMS],
    "1": [*TASK_AND_COLLISION_TERMS, "safety_penalty", "speed_near_obstacle_penalty"],
    "2": [*TASK_AND_COLLISION_TERMS, "action_rate", "spin_penalty", "heading_penalty"],
}


@configclass
class JackalBarnMOPPORunnerCfg(JackalBarnPPORunnerCfg):
    """Configuracao do agente multiobjetivo MOPPO para o Clearpath Jackal no benchmark BARN."""

    experiment_name: str = "jackal_barn_moppo"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.class_name = "rl_nav.algorithms.moppo:MOPPO"
        self.algorithm.entropy_coef = 0.001
        self.algorithm.objective_term_mapping = BARN_OBJECTIVE_TERM_MAPPING
        # 1 / (1 - gamma) = 200 passos a 25 Hz (8 s), equilibrando horizonte e estabilidade do critico vetorial.
        self.algorithm.gamma = 0.995
        # Parametros de incerteza epistemica uGPI (Alegre et al., JAAMAS 2026) calibrados
        self.algorithm.use_ugpi_lcb = True
        self.algorithm.ugpi_confidence = 0.85
        self.algorithm.ugpi_lcb_type = "std"
        self.algorithm.ugpi_lambda = 0.5
        self.algorithm.ugpi_ensemble_size = 4
