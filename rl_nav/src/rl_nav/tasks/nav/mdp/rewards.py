from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termos analiticos de recompensa para navegacao movel no Isaac Lab.

Referencias:
- RSL Nav-Suite / ANYmal Navigation (ETH Zurich): https://github.com/leggedrobotics
"""

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
    from isaaclab.sensors import RayCaster


def failure_terminated(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 no passo em que o episodio termina em falha, pela mesma regra da avaliacao (``episode_outcome``)."""
    from rl_nav.tasks.nav.mdp.terminations import episode_outcome

    return episode_outcome(env.termination_manager)[1].float()


def progress_toward_target(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Recompensa por avanço real em direção à meta: proj_v = v_robot . unit_vec(target - robot). Zero se parado."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
    dist = torch.norm(pos_diff_w, dim=-1, keepdim=True) + 1e-6
    unit_to_target = pos_diff_w / dist
    lin_vel_w = robot.data.root_lin_vel_w.torch[:, :2]
    res = torch.sum(lin_vel_w * unit_to_target, dim=-1)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def target_reached_bonus(
    env: ManagerBasedRLEnv,
    threshold: float = 0.35,
    bonus: float = 20.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Bônus significativo por alcançar a vizinhança da meta."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    dist = torch.norm(target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2], dim=-1)
    res = torch.where(dist < threshold, bonus, 0.0)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def heading_alignment_penalty(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Penalidade quando o robô não aponta para o alvo: 1 - cos(theta). Zero quando perfeitamente alinhado."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
    pos_diff_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, pos_diff_w)
    heading_angle = torch.atan2(pos_diff_b[:, 1], pos_diff_b[:, 0])
    res = 1.0 - torch.cos(heading_angle)
    return torch.nan_to_num(res, nan=1.0, posinf=1.0, neginf=0.0)


def forward_velocity_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_cfg: SceneEntityCfg = SceneEntityCfg("target"),
) -> torch.Tensor:
    """Incentiva velocidade linear quando a dianteira estiver apontada para a meta: v_x * clamp(cos(theta), min=0)."""
    robot: Articulation = env.scene[robot_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    pos_diff_w = target.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
    pos_diff_b = math_utils.quat_apply_inverse(robot.data.root_quat_w.torch, pos_diff_w)
    heading_angle = torch.atan2(pos_diff_b[:, 1], pos_diff_b[:, 0])
    alignment = torch.clamp(torch.cos(heading_angle), min=0.0)
    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)
    res = lin_vel_x * alignment
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def angular_velocity_penalty(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penaliza giros excessivos no próprio eixo."""
    robot: Articulation = env.scene[robot_cfg.name]
    ang_vel_z = robot.data.root_ang_vel_b.torch[:, 2]
    res = torch.square(ang_vel_z)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def obstacle_safety_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 0.80,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
) -> torch.Tensor:
    """Penalidade proporcional à aproximação perigosa de obstáculos detectados pelo LiDAR."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)
    penetration = torch.clamp(safety_margin - min_dist, min=0.0)
    res = torch.square(penetration / safety_margin)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def speed_near_obstacle_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalidade pela velocidade linear frontal ao transitar proximo a obstaculos.

    Modula a penalidade proporcionalmente a velocidade frontal positiva do robo e a
    proximidade de qualquer obstaculo dentro da margem de desaceleracao.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    diff = sensor.data.ray_hits_w.torch - sensor.data.pos_w.torch.unsqueeze(1)
    dist = torch.norm(diff, dim=-1)
    dist = torch.nan_to_num(dist, nan=sensor.cfg.max_distance, posinf=sensor.cfg.max_distance)
    min_dist, _ = torch.min(dist, dim=-1)

    proximity = torch.clamp(1.0 - min_dist / safety_margin, min=0.0, max=1.0)
    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)

    res = lin_vel_x * proximity
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def excess_speed_near_obstacle_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 0.40,
    min_safe_speed: float = 0.40,
    max_safe_speed: float = 2.0,
    critical_clearance: float = 0.05,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalidade pela velocidade linear que excede a velocidade segura para a folga atual.

    Em passagens estreitas (folga <= critical_clearance), a velocidade segura e min_safe_speed.
    Em espaco aberto (folga >= safety_margin), a velocidade segura e max_safe_speed.
    Apenas a velocidade excedente (max(0, v - v_safe)) e penalizada, permitindo que o robo
    atravesse corredores estreitos de forma estavel e segura sem congelar ou reverter.
    """
    from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint

    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    min_clearance = compute_lidar_clearance_to_footprint(sensor, robot)

    ratio = torch.clamp((min_clearance - critical_clearance) / max(safety_margin - critical_clearance, 1e-4), min=0.0, max=1.0)
    v_safe = min_safe_speed + ratio * (max_safe_speed - min_safe_speed)

    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)
    excess_speed = torch.clamp(lin_vel_x - v_safe, min=0.0)

    res = torch.square(excess_speed)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def _commanded_twist(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Le a velocidade (v, omega) efetivamente comandada pelo termo de acao diferencial."""
    action_manager = getattr(env, "action_manager", None)
    term = None
    if action_manager is not None:
        try:
            term = action_manager.get_term("diff_drive")
        except (KeyError, ValueError, AttributeError):
            term = None
    if term is None:
        term = getattr(env, "diff_drive", None)

    processed = getattr(term, "processed_actions", None)
    if isinstance(processed, torch.Tensor) and processed.ndim == 2 and processed.shape[-1] >= 2:
        return processed[:, 0], processed[:, 1]
    return None


def action_conditioned_safety_penalty(
    env: ManagerBasedRLEnv,
    safety_margin: float = 0.35,
    horizon_s: float = 1.0,
    num_samples: int = 5,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penaliza apenas o aumento do risco de folga causado pela acao comandada.

    A pegada do Jackal e projetada sobre o arco (v, omega) comandado em um horizonte curto.
    O risco de cada pose e ``clamp(margem - folga, 0)^2 / margem^2``. A recompensa e a
    diferenca positiva entre o maior risco futuro e o risco na pose atual, de modo que
    ficar parado ou avancar paralelo a uma parede nao seja penalizado, enquanto aproximar
    ou girar a pegada contra um obstaculo seja. Segue o principio de velocidades
    admissiveis do Dynamic Window Approach (Fox et al., IEEE RAM 1997), sem depender da
    desaceleracao de frenagem ``a_b`` do controlador oficial.
    """
    from rl_nav.tasks.nav.mdp.clearance import compute_projected_footprint_clearance

    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    twist = _commanded_twist(env)
    if twist is None:
        linear_vel = robot.data.root_lin_vel_b.torch[:, 0]
        angular_vel = robot.data.root_ang_vel_b.torch[:, 2]
    else:
        linear_vel, angular_vel = twist

    clearances = compute_projected_footprint_clearance(
        sensor,
        robot,
        linear_vel,
        angular_vel,
        horizon_s=horizon_s,
        num_samples=num_samples,
    )
    margin = max(float(safety_margin), 1e-6)
    risk = torch.square(torch.clamp(margin - clearances, min=0.0) / margin)
    current_risk = risk[:, 0]
    future_risk = torch.max(risk[:, 1:], dim=-1).values
    res = torch.clamp(future_risk - current_risk, min=0.0)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def _normalized_command_history(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Comandos (v, omega) aplicados em t, t-1 e t-2, normalizados pelos limites do controlador."""
    from rl_nav.tasks.nav.mdp.actions import diff_drive_term

    term = diff_drive_term(env)
    scale = torch.tensor([term.v_max, term.w_max], device=env.device)
    return term.processed_actions / scale, term.prev_commands[:, 0] / scale, term.prev_commands[:, 1] / scale


def command_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """||u_t - u_{t-1}||^2 do comando aplicado (AMOR, Alegre et al., SIGGRAPH 2025, Tab. 1, r_smooth)."""
    u_t, u_prev, _ = _normalized_command_history(env)
    return torch.sum(torch.square(u_t - u_prev), dim=-1)


def command_second_difference_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """||u_t - 2 u_{t-1} + u_{t-2}||^2 do comando aplicado (AMOR, Tab. 1, r_smooth); proporcional ao jerk."""
    u_t, u_prev, u_prev2 = _normalized_command_history(env)
    return torch.sum(torch.square(u_t - 2.0 * u_prev + u_prev2), dim=-1)


def _local_goal(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Objetivo local (1 m) no frame do robo, recalculado se o cache foi invalidado no reset."""
    from rl_nav.tasks.nav.mdp.observations import online_local_goal_in_robot_frame

    if not isinstance(getattr(env, "_barn_cached_local_goal", None), torch.Tensor):
        online_local_goal_in_robot_frame(env)
    return env._barn_cached_local_goal


def local_goal_progress(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Recompensa por avanço linear na direção do objetivo local do costmap/planejador (APPLR)."""
    lg = _local_goal(env)
    robot: Articulation = env.scene[robot_cfg.name]
    dist = torch.norm(lg, dim=-1, keepdim=True).clamp(min=1e-3)
    unit_b = lg / dist
    v_b = robot.data.root_lin_vel_b.torch[:, :2]
    res = torch.sum(v_b * unit_b, dim=-1)
    return torch.nan_to_num(res, nan=0.0)


def local_goal_heading_penalty(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Penalidade quando o robô não aponta para o objetivo local navegável: 1 - cos(theta_local)."""
    lg = _local_goal(env)
    dist = torch.norm(lg, dim=-1).clamp(min=1e-3)
    cos_theta = (lg[:, 0] / dist).clamp(min=-1.0, max=1.0)
    res = 1.0 - cos_theta
    return torch.nan_to_num(res, nan=0.0)


def local_goal_forward_velocity(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Incentiva velocidade linear quando a dianteira estiver apontada para o objetivo local: v_x * clamp(cos(theta_local), min=0)."""
    lg = _local_goal(env)
    robot: Articulation = env.scene[robot_cfg.name]
    dist = torch.norm(lg, dim=-1).clamp(min=1e-3)
    cos_theta = (lg[:, 0] / dist).clamp(min=0.0, max=1.0)
    lin_vel_x = torch.clamp(robot.data.root_lin_vel_b.torch[:, 0], min=0.0)
    res = lin_vel_x * cos_theta
    return torch.nan_to_num(res, nan=0.0)


def barn_navigation_metric_bonus(
    env: ManagerBasedRLEnv,
    success: torch.Tensor | None = None,
    actual_time_s: torch.Tensor | None = None,
    max_speed_m_s: float = 2.0,
) -> torch.Tensor:
    """Metrica S_BARN do BARN Challenge como recompensa terminal de sucesso da HLP.

    Reproduz em lote ``T_opt / clip(T_actual, 2 T_opt, 8 T_opt)`` com ``T_opt = L* / v_max``
    (3a edicao, Xiao et al., IEEE RAM 2024). Retorna zero para ambientes sem sucesso ou sem
    caminho otimo valido.
    """
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors

    if success is None:
        success = env.termination_manager.get_term("target_reached")
    if actual_time_s is None:
        elapsed = getattr(env, "_elapsed_time_s", None)
        actual_time_s = elapsed if isinstance(elapsed, torch.Tensor) else env.episode_length_buf.float() * env.step_dt

    dataset = load_barn_dataset_tensors(device=env.device)
    world_ids = getattr(env, "barn_world_ids", None)
    if not isinstance(world_ids, torch.Tensor):
        world_ids = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    optimal_time = dataset.optimal_path_lengths[world_ids] / max_speed_m_s
    clipped_time = torch.clamp(actual_time_s, min=2.0 * optimal_time, max=8.0 * optimal_time)
    valid = success & (optimal_time > 0.0)
    metric = torch.where(valid, optimal_time / clipped_time.clamp(min=1e-6), torch.zeros_like(optimal_time))
    return torch.nan_to_num(metric, nan=0.0, posinf=0.0, neginf=0.0)


def reference_path_potential(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Potencial Phi(s) = -(distancia restante, em metros, ao longo da rota de referencia do BARN).

    Usa a geometria do dataset, portanto so pode entrar na recompensa de treino, nunca na
    observacao do ator.
    """
    from rl_nav.tasks.nav.mdp.observations import privileged_reference_path_critic_features

    return -10.0 * privileged_reference_path_critic_features(env)[:, 0]


def potential_shaping(
    phi_start: torch.Tensor,
    phi_end: torch.Tensor,
    episode_ended: torch.Tensor,
    gamma: float,
    scale: float,
) -> torch.Tensor:
    """Shaping por potencial F = scale * (gamma * Phi(s') - Phi(s)), com Phi(terminal) = 0.

    Com o mesmo gamma do agente e potencial nulo no estado terminal, o shaping nao altera a
    politica otima (Ng, Harada & Russell, ICML 1999, Teorema 1).
    """
    phi_next = torch.where(episode_ended, torch.zeros_like(phi_end), phi_end)
    return scale * (gamma * phi_next - phi_start)


class StagnationPenalty(ManagerTermBase):
    """Penaliza quando o deslocamento liquido na janela recente fica abaixo de um limiar.

    Mantem um ring buffer em GPU com as posicoes (x, y) dos ultimos ``window_steps``
    passos. Retorna 1.0 quando estagnado e 0.0 caso contrario (usar com peso negativo).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot_cfg: SceneEntityCfg = cfg.params.get("robot_cfg", SceneEntityCfg("robot"))
        self.window_steps: int = int(cfg.params.get("window_steps", 38))  # ~1.52 s a 25 Hz
        self.min_displacement: float = float(cfg.params.get("min_displacement", 0.08))

        self._pos_history = torch.zeros(
            (self.num_envs, self.window_steps, 2),
            device=self.device,
            dtype=torch.float32,
        )
        self._ptr = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._filled = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._env_indices = torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._pos_history[env_ids] = 0.0
        self._ptr[env_ids] = 0
        self._filled[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        window_steps: int = 38,
        min_displacement: float = 0.08,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        robot: Articulation = env.scene[robot_cfg.name]
        curr_xy = robot.data.root_pos_w.torch[:, :2]

        oldest_xy = self._pos_history[self._env_indices, self._ptr]
        self._pos_history[self._env_indices, self._ptr] = curr_xy
        self._ptr = (self._ptr + 1) % self.window_steps
        self._filled = torch.clamp(self._filled + 1, max=self.window_steps)

        displacement = torch.norm(curr_xy - oldest_xy, dim=-1)
        window_ready = self._filled >= self.window_steps
        is_stagnant = window_ready & (displacement < self.min_displacement)

        res = is_stagnant.float()
        return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
