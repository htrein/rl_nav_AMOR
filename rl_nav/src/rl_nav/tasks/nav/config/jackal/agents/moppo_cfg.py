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


# Termos da tarefa em todos os objetivos: toda preferencia exige chegar ao alvo sem colidir, papel do bonus
# de sobrevivencia comum a todos os objetivos no AMOR (Alegre et al., SIGGRAPH 2025, Sec. 5). Com objetivos
# disjuntos (rodada v2) parar maximizava seguranca e suavidade e a LLP congelava para quase todo w.
BARN_TASK_TERMS = ["progress", "target_reached", "heading_penalty", "alive", "collision_penalty", "stagnation_penalty"]

# Escala previa de cada termo diferencial (AMOR, Sec. 5): magnitude media por episodio da tarefa dividida
# pela do termo, de modo que no vertice de cada objetivo o termo pese o mesmo que a tarefa. Velocidade e
# seguranca foram medidas nas iteracoes 3000-3499 da LLP v1 (tarefa +1,45; forward_vel +0,15; seguranca -0,11)
# e suavidade num treino curto da E2. Remedir as escalas na E2 treinada (seguranca 24,8, suavidade 432) fez a LLP
# congelar nas ablacoes de 300 iteracoes (ver DIARIO_TREINOS).
SPEED_SCALE = 9.5
SAFETY_SCALE = 13.7
SMOOTHNESS_SCALE = 23.0

BARN_OBJECTIVE_TERM_MAPPING = {
    "0": {**dict.fromkeys(BARN_TASK_TERMS, 1.0), "forward_vel": SPEED_SCALE},
    "1": {
        **dict.fromkeys(BARN_TASK_TERMS, 1.0),
        "safety_penalty": SAFETY_SCALE,
        "speed_near_obstacle_penalty": SAFETY_SCALE,
    },
    "2": {
        **dict.fromkeys(BARN_TASK_TERMS, 1.0),
        "command_rate": SMOOTHNESS_SCALE,
        "command_second_difference": SMOOTHNESS_SCALE,
    },
}


@configclass
class JackalBarnMOPPORunnerCfg(JackalBarnPPORunnerCfg):
    """Configuracao do agente multiobjetivo MOPPO para o Clearpath Jackal no benchmark BARN."""

    experiment_name: str = "jackal_barn_moppo"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.algorithm.class_name = "rl_nav.algorithms.moppo:MOPPO"
        self.algorithm.objective_term_mapping = BARN_OBJECTIVE_TERM_MAPPING
        # A penalidade LCB nas vantagens nao reproduz o uGPI de Alegre et al. (JAAMAS 2026), que exige
        # ensemble de estimadores Q e selecao de acao via GPI; fica desligada (ver ATRIBUICAO, Secao O).
        self.algorithm.use_ugpi_lcb = False
        # Perda CAPS (Mysore et al., ICRA 2021; algorithms/moppo/caps.py) desligada: no treino longo reduziu o jerk
        # pela metade para todo w, mas nao o congelamento nem a dependencia de w_suav (DIARIO_TREINOS).
        self.algorithm.caps_temporal_coef = 0.0
