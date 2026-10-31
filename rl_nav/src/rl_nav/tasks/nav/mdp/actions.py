# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

logger = logging.getLogger(__name__)


class DifferentialDriveVelocityAction(ActionTerm):
    """Mapeia ações da política (v linear, omega angular) para velocidade angular das rodas via cinemática inversa."""

    cfg: DifferentialDriveVelocityActionCfg
    _asset: Articulation

    def __init__(self, cfg: DifferentialDriveVelocityActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        left_ids, left_names = self._asset.find_joints(self.cfg.wheel_left_joint_name)
        right_ids, right_names = self._asset.find_joints(self.cfg.wheel_right_joint_name)

        if len(left_ids) == 0 or len(right_ids) == 0:
            raise ValueError(
                f"Falha ao encontrar as juntas das rodas: {self.cfg.wheel_left_joint_name}={left_ids}, "
                f"{self.cfg.wheel_right_joint_name}={right_ids}"
            )

        self._left_wheel_joint_ids = torch.tensor(left_ids, dtype=torch.long, device=self.device)
        self._right_wheel_joint_ids = torch.tensor(right_ids, dtype=torch.long, device=self.device)
        self._wheel_joint_ids = torch.cat([self._left_wheel_joint_ids, self._right_wheel_joint_ids])
        
        self.num_left_wheels = len(left_ids)
        self.num_right_wheels = len(right_ids)

        self._raw_actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._wheel_vel_targets = torch.zeros(self.num_envs, self.num_left_wheels + self.num_right_wheels, device=self.device)

        self.R = self.cfg.wheel_radius
        self.L = self.cfg.wheel_base
        self.v_min = self.cfg.min_linear_velocity
        self.v_max = self.cfg.max_linear_velocity
        self.w_max = self.cfg.max_angular_velocity

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions

        # Mapeia ação [:, 0] de [-1, 1] para [v_min, v_max]
        u_v = actions[:, 0].clamp(-1.0, 1.0)
        v = self.v_min + (u_v + 1.0) * 0.5 * (self.v_max - self.v_min)

        # Mapeia ação [:, 1] de [-1, 1] para [-w_max, w_max]
        u_w = actions[:, 1].clamp(-1.0, 1.0)
        w = u_w * self.w_max

        # Armazena ações físicas processadas (v, w)
        self._processed_actions[:, 0] = v
        self._processed_actions[:, 1] = w

        # Cinemática inversa de robô diferencial (Unicycle Model):
        v_left = (v - w * (self.L * 0.5)) / self.R
        v_right = (v + w * (self.L * 0.5)) / self.R

        # Assign to all left wheels
        for i in range(self.num_left_wheels):
            self._wheel_vel_targets[:, i] = v_left
            
        # Assign to all right wheels
        for i in range(self.num_right_wheels):
            self._wheel_vel_targets[:, self.num_left_wheels + i] = v_right

    def apply_actions(self):
        self._asset.set_joint_velocity_target_index(target=self._wheel_vel_targets, joint_ids=self._wheel_joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._raw_actions.zero_()
            self._processed_actions.zero_()
            self._wheel_vel_targets.zero_()
        else:
            self._raw_actions[env_ids] = 0.0
            self._processed_actions[env_ids] = 0.0
            self._wheel_vel_targets[env_ids] = 0.0


@configclass
class DifferentialDriveVelocityActionCfg(ActionTermCfg):
    """Configuração para ação cinemática de acionamento diferencial (unicycle model)."""

    class_type: type[ActionTerm] = DifferentialDriveVelocityAction

    asset_name: str = MISSING
    """Nome do ativo no cenário."""

    wheel_left_joint_name: str = "wheel_left_joint"
    """Nome da junta da roda esquerda."""

    wheel_right_joint_name: str = "wheel_right_joint"
    """Nome da junta da roda direita."""

    wheel_radius: float = 0.165
    """Raio das rodas em metros (Clearpath Husky A200 = 0.165m)."""

    wheel_base: float = 0.54
    """Distância entre as rodas em metros (Clearpath Husky A200 = 0.54m)."""

    min_linear_velocity: float = -0.2
    """Velocidade linear mínima (permite recuo lento para manobra)."""

    max_linear_velocity: float = 1.0
    """Velocidade linear máxima para frente (especificação nominal do Husky = 1.0 m/s)."""

    max_angular_velocity: float = 2.0
    """Velocidade angular máxima em rad/s (Husky nominal max = 2.0 rad/s)."""


class HLPPreferenceAction(ActionTerm):
    """Mapeia ações da política de alto nível (HLP) para o vetor de preferências de Pareto w in Delta^(K-1).

    Embasamento Teórico:
    - AMOR (Alegre et al., SIGGRAPH 2025): A política de alto nível produz logits em R^K,
      convertidos via softmax para o simplex de preferências w = [w_prog, w_safe, w_smooth].
    - APPLR (Xiao et al., ICRA 2021): Seleção adaptativa de parâmetros operacionais baseada
      no contexto local do ambiente.
    """

    cfg: HLPPreferenceActionCfg

    def __init__(self, cfg: HLPPreferenceActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._action_dim = cfg.num_objectives
        self._temperature = cfg.temperature
        self._raw_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
        self._processed_actions = torch.full(
            (self.num_envs, self._action_dim),
            1.0 / self._action_dim,
            device=self.device,
            dtype=torch.float32,
        )

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        w = torch.softmax(actions / self._temperature, dim=-1)
        self._processed_actions[:] = w
        self._env.preference_vector = w
        self._env.fixed_preference_vector = w

    def apply_actions(self):
        pass

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._raw_actions.zero_()
            self._processed_actions.fill_(1.0 / self._action_dim)
        else:
            self._raw_actions[env_ids] = 0.0
            self._processed_actions[env_ids] = 1.0 / self._action_dim


@configclass
class HLPPreferenceActionCfg(ActionTermCfg):
    """Configuração para ação de preferência de Pareto da HLP."""

    class_type: type[ActionTerm] = HLPPreferenceAction
    asset_name: str = MISSING
    num_objectives: int = 3
    temperature: float = 1.0

