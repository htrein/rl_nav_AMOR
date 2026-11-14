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
        self.max_lin_acc = getattr(self.cfg, "max_linear_acceleration", None)
        self.max_ang_acc = getattr(self.cfg, "max_angular_acceleration", None)

        self._recovery_timer = torch.zeros(self.num_envs, device=self.device)
        self._stall_timer = torch.zeros(self.num_envs, device=self.device)
        self._recovery_yaw_bias = torch.zeros(self.num_envs, device=self.device)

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
        w = actions[:, 1].clamp(-1.0, 1.0) * self.w_max

        # Camada analitica de velocidades admissiveis (Filtro DWA)
        if getattr(self.cfg, "enable_dwa_filter", False):
            sensor_name = getattr(self.cfg, "dwa_sensor_name", "lidar")
            if (
                hasattr(self._env, "scene")
                and hasattr(self._env.scene, "sensors")
                and sensor_name in self._env.scene.sensors
            ):
                from rl_nav.tasks.nav.mdp.clearance import compute_lateral_clearances, filter_admissible_velocities_dwa

                sensor = self._env.scene.sensors[sensor_name]
                d_ahead, d_left, d_right = compute_lateral_clearances(sensor, self._asset)
                v, w = filter_admissible_velocities_dwa(
                    v_cmd=v,
                    w_cmd=w,
                    sensor=sensor,
                    robot=self._asset,
                    d_margin=getattr(self.cfg, "dwa_margin_m", 0.03),
                    max_lin_acc=getattr(self.cfg, "max_linear_acceleration", 2.5) or 2.5,
                    crawl_vel=getattr(self.cfg, "dwa_crawl_velocity_m_s", 0.40),
                    crawl_dist_thresh=getattr(self.cfg, "dwa_crawl_distance_thresh_m", 0.12),
                    tight_w_max=getattr(self.cfg, "dwa_tight_w_max", 0.35),
                )

                # Comportamento de Recuperacao (Backup / Marcha a Re ao estagnar contra obstaculo)
                if getattr(self.cfg, "enable_recovery", True):
                    dt = getattr(self._env, "step_dt", 0.04)
                    if not isinstance(dt, (int, float)):
                        dt = 0.04

                    # Estagnado se a velocidade admissivel for nula ou muito baixa E obstaculo proximo a frente
                    stall_thresh = getattr(self.cfg, "recovery_stall_thresh_s", 0.5)
                    stall_cond = (v.abs() <= 0.05) & (d_ahead <= 0.12)
                    self._stall_timer = torch.where(
                        stall_cond, self._stall_timer + dt, torch.zeros_like(self._stall_timer)
                    )

                    # Dispara recuperacao ao exceder o limiar de estagnacao
                    trigger_recovery = (self._stall_timer >= stall_thresh) & (self._recovery_timer <= 0.0)
                    backup_duration = getattr(self.cfg, "recovery_backup_duration_s", 0.8)
                    self._recovery_timer = torch.where(
                        trigger_recovery, torch.full_like(self._recovery_timer, backup_duration), self._recovery_timer
                    )

                    # Bias angular: orienta as rodas para o lado com maior folga lateral com giro incisivo
                    closer_left = d_left < d_right
                    new_yaw_bias = torch.where(closer_left, -0.8, 0.8)
                    self._recovery_yaw_bias = torch.where(trigger_recovery, new_yaw_bias, self._recovery_yaw_bias)

                    # Execucao da marcha a re quando em recuperacao
                    in_recovery = self._recovery_timer > 0.0
                    if torch.any(in_recovery):
                        self._recovery_timer = torch.clamp(self._recovery_timer - dt, min=0.0)
                        rev_vel = getattr(self.cfg, "recovery_backup_vel", -0.25)
                        v_rec = torch.where(in_recovery, torch.full_like(v, rev_vel), v)
                        w_rec = torch.where(in_recovery, self._recovery_yaw_bias, w)

                        v, w = filter_admissible_velocities_dwa(
                            v_cmd=v_rec,
                            w_cmd=w_rec,
                            sensor=sensor,
                            robot=self._asset,
                            d_margin=getattr(self.cfg, "dwa_margin_m", 0.03),
                            max_lin_acc=getattr(self.cfg, "max_linear_acceleration", 2.5) or 2.5,
                        )

                        can_exit = in_recovery & (d_ahead > 0.50) & (self._recovery_timer < (backup_duration - 0.8))
                        exiting = can_exit | (in_recovery & (self._recovery_timer <= 0.0))
                        self._recovery_timer = torch.where(can_exit, torch.zeros_like(self._recovery_timer), self._recovery_timer)
                        self._stall_timer = torch.where(in_recovery, torch.zeros_like(self._stall_timer), self._stall_timer)

                        if hasattr(self._env, "_barn_stall_duration_s") and isinstance(self._env._barn_stall_duration_s, torch.Tensor):
                            self._env._barn_stall_duration_s = torch.where(
                                exiting, torch.full_like(self._env._barn_stall_duration_s, 1.0), self._env._barn_stall_duration_s
                            )


        # Rampa de aceleracao / Rate limiter (elimina trancos e freiadas brutais instantaneas)
        max_lin_acc = getattr(self, "max_lin_acc", getattr(self.cfg, "max_linear_acceleration", 2.5))
        max_ang_acc = getattr(self, "max_ang_acc", getattr(self.cfg, "max_angular_acceleration", 4.0))
        dt = getattr(self._env, "step_dt", 0.04)
        if not isinstance(dt, (int, float)):
            dt = 0.04
        if max_lin_acc is not None and max_lin_acc > 0.0:
            max_dv = max_lin_acc * dt
            prev_v = self._processed_actions[:, 0]
            acc_up = torch.where(prev_v < 0.0, 3.0 * max_dv, max_dv)
            acc_down = torch.where(prev_v > 0.0, 3.0 * max_dv, max_dv)
            v = torch.clamp(v, min=prev_v - acc_down, max=prev_v + acc_up)

        if max_ang_acc is not None and max_ang_acc > 0.0:
            max_dw = max_ang_acc * dt
            prev_w = self._processed_actions[:, 1]
            w = torch.clamp(w, min=prev_w - max_dw, max=prev_w + max_dw)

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
            self._recovery_timer.zero_()
            self._stall_timer.zero_()
            self._recovery_yaw_bias.zero_()
        else:
            self._raw_actions[env_ids] = 0.0
            self._processed_actions[env_ids] = 0.0
            self._wheel_vel_targets[env_ids] = 0.0
            self._recovery_timer[env_ids] = 0.0
            self._stall_timer[env_ids] = 0.0
            self._recovery_yaw_bias[env_ids] = 0.0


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

    max_linear_acceleration: float | None = None
    """Aceleração linear máxima em m/s^2 (None desativa rampa)."""

    max_angular_acceleration: float | None = None
    """Aceleração angular máxima em rad/s^2 (None desativa rampa)."""

    enable_dwa_filter: bool = False
    """Ativa o filtro analitico de velocidades admissiveis (DWA) para prevencao de colisoes."""

    dwa_margin_m: float = 0.03
    """Margem de seguranca analitica da pegada em metros."""

    dwa_crawl_velocity_m_s: float = 0.40
    """Velocidade linear de navegacao em corredores estreitos (m/s)."""

    dwa_crawl_distance_thresh_m: float = 0.12
    """Limiar de folga lateral para ativacao da velocidade de navegacao cuidadosa (m)."""

    dwa_tight_w_max: float = 0.35
    """Velocidade angular maxima em corredores estreitos para evitar varredura de cantos (rad/s)."""

    dwa_sensor_name: str = "lidar"
    """Nome do sensor LiDAR na InteractiveScene."""

    enable_recovery: bool = True
    """Se True, executa manobra de recuo / marcha a re ao detectar estagnacao contra obstaculo."""

    recovery_stall_thresh_s: float = 0.5
    """Tempo de estagnacao com obstaculo a frente necessario para disparar a recuperacao (s)."""

    recovery_backup_duration_s: float = 1.8
    """Duracao maxima da manobra de marcha a re em segundos."""

    recovery_backup_vel: float = -0.25
    """Velocidade linear da marcha a re em m/s."""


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

        # Piso analitico de seguranca para folgas reduzidas (< clearance_threshold)
        min_floor = getattr(self.cfg, "min_safety_floor", 0.0)
        c_thresh = getattr(self.cfg, "clearance_threshold", 0.35)
        sensor_name = getattr(self.cfg, "sensor_name", "lidar")
        if (
            min_floor > 0.0
            and hasattr(self._env, "scene")
            and hasattr(self._env.scene, "sensors")
            and sensor_name in self._env.scene.sensors
        ):
            from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint

            robot = self._asset
            lidar = self._env.scene.sensors[sensor_name]
            clearance = compute_lidar_clearance_to_footprint(lidar, robot)

            # Pré-rampa entre (c_thresh + 0.25m) e c_thresh; em clearance <= c_thresh garante w_seg >= min_floor,
            # escalando ate max(min_floor, 0.70) para folgas muito estreitas (<= 0.15m).
            pre_band = 0.25
            pre_ratio = ((c_thresh + pre_band - clearance) / pre_band).clamp(0.0, 1.0)
            crit_ratio = ((c_thresh - clearance) / max(1e-4, c_thresh - 0.15)).clamp(0.0, 1.0)
            high_floor = max(min_floor, 0.70)
            floor_w2 = pre_ratio * min_floor + crit_ratio * (high_floor - min_floor)

            mask = w[:, 1] < floor_w2
            if mask.any():
                w_mod = w.clone()
                deficit = (floor_w2 - w_mod[:, 1]).clamp(min=0.0)
                # Transfere prioritariamente do excesso de suavidade (w2) para seguranca (w1), preservando a velocidade (w0)
                from_smooth = torch.minimum(deficit, w_mod[:, 2])
                w_mod[:, 2] -= from_smooth
                remaining = deficit - from_smooth
                w_mod[:, 0] = torch.clamp(w_mod[:, 0] - remaining, min=0.0)
                w_mod[:, 1] += deficit
                w = w_mod / w_mod.sum(dim=-1, keepdim=True)

        # Filtro de suavizacao exponencial (EMA) para eliminar descontinuidades em degrau
        alpha = getattr(self.cfg, "ema_alpha", 0.40)
        if alpha < 1.0:
            if not hasattr(self, "_prev_w") or self._prev_w is None:
                self._prev_w = w.clone()
            else:
                w = (1.0 - alpha) * self._prev_w + alpha * w
                w = w / w.sum(dim=-1, keepdim=True)
                self._prev_w = w.clone()

        self._processed_actions[:] = w
        self._env.preference_vector = w
        self._env.fixed_preference_vector = w

    def apply_actions(self):
        pass

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._raw_actions.zero_()
            self._processed_actions.fill_(1.0 / self._action_dim)
            if hasattr(self, "_prev_w") and self._prev_w is not None:
                self._prev_w.fill_(1.0 / self._action_dim)
        else:
            self._raw_actions[env_ids] = 0.0
            self._processed_actions[env_ids] = 1.0 / self._action_dim
            if hasattr(self, "_prev_w") and self._prev_w is not None:
                self._prev_w[env_ids] = 1.0 / self._action_dim
        self._env.preference_vector = self._processed_actions
        self._env.fixed_preference_vector = self._processed_actions


@configclass
class HLPPreferenceActionCfg(ActionTermCfg):
    """Configuração para ação de preferência de Pareto da HLP."""

    class_type: type[ActionTerm] = HLPPreferenceAction
    asset_name: str = MISSING
    num_objectives: int = 3
    temperature: float = 1.0
    min_safety_floor: float = 0.40
    clearance_threshold: float = 0.35
    sensor_name: str = "lidar"
    ema_alpha: float = 0.40

