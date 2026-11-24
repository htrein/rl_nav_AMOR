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
        # Como no AMOR (Alegre et al., SIGGRAPH 2025, Sec. 4): normaliza A . w por mini-batch.
        self.algorithm.normalize_advantage_per_mini_batch = True
        # 1 / (1 - gamma) = 200 passos a 25 Hz (8 s), equilibrando horizonte e estabilidade do critico vetorial.
        self.algorithm.gamma = 0.995
        # A penalidade LCB nas vantagens nao reproduz o uGPI de Alegre et al. (JAAMAS 2026), que exige
        # ensemble de estimadores Q e selecao de acao via GPI; fica desligada (ver ATRIBUICAO, Secao O).
        self.algorithm.use_ugpi_lcb = False
