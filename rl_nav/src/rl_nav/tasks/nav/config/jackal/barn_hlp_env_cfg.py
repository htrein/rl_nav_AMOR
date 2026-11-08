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
# - Xiao et al., "APPLR", IEEE RA-L / ICRA 2021.
# - Alegre et al., "AMOR", ACM TOG / SIGGRAPH 2025.
# ==============================================================================

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import rl_nav.tasks.nav.mdp as mdp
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
        min_safety_floor=0.40,
        clearance_threshold=0.35,
    )


@configclass
class BarnHLPRewardsCfg:
    """Recompensas de nivel macro da HLP fora do espaco de recompensas da LLP.

    O shaping denso por potencial e o unico termo gerenciado pelo RewardManager. Os
    desfechos terminais (metrica BARN no sucesso, -1 em colisao e -1 em timeout) sao
    aplicados diretamente em JackalBarnHLPEnv, sem a multiplicacao por dt do manager.
    """

    reference_path_potential = RewTerm(
        func=mdp.reference_path_potential_shaping,
        params={"scale": 0.1, "gamma": 1.0},
        weight=1.0,
    )


@configclass
class JackalBarnHLPEnvCfg(JackalBarnEnvCfg):
    """Configuracao do ambiente hierarquico (HLP) no benchmark BARN."""

    observations: BarnMOPPOObservationsCfg = BarnMOPPOObservationsCfg()
    actions: BarnHLPActionsCfg = BarnHLPActionsCfg()
    rewards: BarnHLPRewardsCfg = BarnHLPRewardsCfg()

    diff_drive_cfg: DifferentialDriveVelocityActionCfg = BarnActionsCfg().diff_drive

    llp_checkpoint_path: str = "/home/htrein/Desktop/rl/rl_nav/logs/rsl_rl/jackal_barn_moppo/2026-11-08_16-32-04/model_5497.pt"
    macro_decimation: int = 5
    hlp_collision_penalty: float = 2.0
    hlp_timeout_penalty: float = 2.0
