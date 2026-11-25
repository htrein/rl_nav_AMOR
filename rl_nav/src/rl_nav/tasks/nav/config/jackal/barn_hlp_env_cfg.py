from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Configuracao do Ambiente Hierarquico (HLP) no benchmark BARN.
# Referencias Oficiais:
# - Xu et al., "APPLR", IEEE ICRA 2021.
# - Alegre et al., "AMOR", ACM TOG / SIGGRAPH 2025.
# ==============================================================================

from isaaclab.utils import configclass

from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityActionCfg, HLPPreferenceActionCfg

from .barn_env_cfg import (
    BarnActionsCfg,
    BarnMOPPOObservationsCfg,
    JackalBarnEnvCfg,
)
from .env_cfg import ActionsCfg


@configclass
class BarnHLPActionsCfg:
    """Acoes de alto nivel (HLP) para o Clearpath Jackal: logits para o simplex de preferencias de Pareto w."""

    preference = HLPPreferenceActionCfg(
        asset_name="robot",
        num_objectives=3,
        temperature=1.0,
    )


@configclass
class BarnHLPRewardsCfg:
    """Sem termos no RewardManager: a recompensa da HLP e montada por macro-passo em JackalBarnHLPEnv.

    Ela soma o shaping por potencial da distancia restante e os desfechos terminais
    (metrica BARN no sucesso, -hlp_collision_penalty em falha e -hlp_timeout_penalty em timeout).
    """


@configclass
class JackalBarnHLPEnvCfg(JackalBarnEnvCfg):
    """Configuracao do ambiente hierarquico (HLP) no benchmark BARN."""

    observations: BarnMOPPOObservationsCfg = BarnMOPPOObservationsCfg()
    actions: BarnHLPActionsCfg = BarnHLPActionsCfg()
    rewards: BarnHLPRewardsCfg = BarnHLPRewardsCfg()

    diff_drive_cfg: DifferentialDriveVelocityActionCfg = BarnActionsCfg().diff_drive

    llp_checkpoint_path: str = ""
    """Checkpoint da LLP congelada; obrigatorio (env.llp_checkpoint_path=... no treino, --llp_checkpoint nos scripts)."""
    macro_decimation: int = 5
    hlp_collision_penalty: float = 2.0
    hlp_timeout_penalty: float = 2.0
    potential_shaping_scale: float = 0.1
    potential_shaping_gamma: float = 0.99
    """Deve ser igual ao gamma do PPO da HLP (hlp_ppo_cfg) para o shaping preservar a politica otima."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # A LLP congelada ja passou pelo currículo; a HLP treina direto em todos os mundos de treino.
        self.events.reset_barn_obstacles.params["curriculum_steps"] = 0
        # No BARN, estourar o tempo e falha que encerra a tentativa: a HLP recebe a penalidade de timeout
        # e Phi = 0 no shaping. Sem isto o wrapper do RSL-RL marca o timeout como truncamento e o PPO soma
        # gamma * V(s), o que torna o timeout mais barato que a colisao (ver is_finite_horizon no Isaac Lab).
        self.is_finite_horizon = True
