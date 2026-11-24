from __future__ import annotations

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv
from rl_nav.tasks.nav.hlp_policy import LowLevelPolicy, assemble_llp_observation
from rl_nav.tasks.nav.mdp.actions import DifferentialDriveVelocityAction
from rl_nav.tasks.nav.mdp.rewards import barn_navigation_metric_bonus, potential_shaping, reference_path_potential
from rl_nav.tasks.nav.mdp.terminations import episode_outcome


class JackalBarnHLPEnv(ManagerBasedRLEnv):
    """Ambiente de navegacao hierarquica para o Clearpath Jackal no benchmark BARN."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)

        self.macro_decimation: int = getattr(cfg, "macro_decimation", 5)
        self.hlp_collision_penalty: float = getattr(cfg, "hlp_collision_penalty", 1.0)
        self.hlp_timeout_penalty: float = getattr(cfg, "hlp_timeout_penalty", 1.0)

        self.diff_drive = DifferentialDriveVelocityAction(cfg.diff_drive_cfg, self)
        v_min, v_max = cfg.diff_drive_cfg.min_linear_velocity, cfg.diff_drive_cfg.max_linear_velocity
        self._stop_action = torch.tensor([2.0 * (0.0 - v_min) / (v_max - v_min) - 1.0, 0.0], device=self.device)
        self.llp_policy = LowLevelPolicy(cfg.llp_checkpoint_path).to(self.device)
        self.preference_action = self.action_manager.get_term("preference")

        self._elapsed_time_s = torch.zeros(self.num_envs, device=self.device)
        self.last_episode_time_s = torch.zeros(self.num_envs, device=self.device)
        self._llp_obs_term_names = list(self.observation_manager.active_terms["policy"])
        self._llp_obs_term_dims = list(self.observation_manager.group_obs_term_dim["policy"])

        self.last_macro_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_macro_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def max_episode_length(self) -> int:
        macro_decimation = getattr(self, "macro_decimation", getattr(self.cfg, "macro_decimation", 1))
        return max(1, math.ceil(self.cfg.episode_length_s / (self.step_dt * macro_decimation)))

    def _reset_idx(self, env_ids: torch.Tensor | slice):
        super()._reset_idx(env_ids)
        if hasattr(self, "diff_drive"):
            self.diff_drive.reset(env_ids)
        if hasattr(self, "_elapsed_time_s"):
            self.last_episode_time_s[env_ids] = self._elapsed_time_s[env_ids]
            self._elapsed_time_s[env_ids] = 0.0
        if hasattr(self, "scene") and hasattr(self.scene, "sensors"):
            self.scene.write_data_to_sim()
            for sensor in self.scene.sensors.values():
                sensor.update(dt=0.0, force_recompute=True)

    def _run_llp_micro_step(self, llp_action: torch.Tensor, active_mask: torch.Tensor):
        self.diff_drive.process_actions(llp_action)

        is_rendering = self.sim.is_rendering
        steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
        for _ in range(self.cfg.decimation // steps_per_call):
            self._sim_step_counter += steps_per_call
            self.diff_drive.apply_actions()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render(skip_app_pumping=not self.render_enabled)
            self.scene.update(dt=self.physics_dt * steps_per_call)

        self._elapsed_time_s += self.step_dt * active_mask.float()

        self.reset_buf = self.termination_manager.compute()
        reset_terminated = self.termination_manager.terminated.clone()
        reset_time_outs = self.termination_manager.time_outs.clone()
        rew_buf = self.reward_manager.compute(dt=self.step_dt)

        succ, coll = episode_outcome(self.termination_manager)
        time_out = reset_time_outs & ~succ & ~coll

        rew_buf = rew_buf + barn_navigation_metric_bonus(self, success=succ, actual_time_s=self._elapsed_time_s)
        rew_buf = rew_buf - self.hlp_collision_penalty * coll.float()
        rew_buf = rew_buf - self.hlp_timeout_penalty * time_out.float()

        if getattr(self, "micro_step_callback", None) is not None:
            self.micro_step_callback(llp_action, succ=succ, coll=coll, time_out=time_out)

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
        if len(reset_env_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_env_ids)
            self._reset_idx(reset_env_ids)
            self.recorder_manager.record_post_reset(reset_env_ids)

        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.obs_buf = self.observation_manager.compute(update_history=True)
        return rew_buf, reset_terminated, reset_time_outs, succ, coll

    def step(self, action: torch.Tensor):
        self.action_manager.process_action(action.to(self.device))

        # O contador avanca uma vez por macro-passo, antes do laco de micro-passos. Assim o
        # time_out do TerminationManager dispara no primeiro micro-passo do macro-passo
        # limite e o reset zera o contador sem ser sobrescrito depois.
        self.episode_length_buf += 1
        self.common_step_counter += 1

        phi_start = reference_path_potential(self)
        accumulated_rewards = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        macro_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        macro_time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        macro_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        macro_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        active_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        for _ in range(self.macro_decimation):
            if not active_mask.any():
                break
            obs = self.obs_buf["policy"]
            obs_llp = assemble_llp_observation(
                obs,
                self._llp_obs_term_names,
                self._llp_obs_term_dims,
                self.diff_drive.raw_actions,
                self.llp_policy.input_dim,
                overrides={"preference": self.preference_action.processed_actions},
            )

            with torch.inference_mode():
                llp_action = self.llp_policy(obs_llp).clone()
                llp_action[~active_mask] = self._stop_action

            rew, term, tout, succ, coll = self._run_llp_micro_step(llp_action, active_mask)

            accumulated_rewards[active_mask] += rew[active_mask]
            macro_success[active_mask] |= succ[active_mask]
            macro_collision[active_mask] |= coll[active_mask]
            macro_terminated |= term
            macro_time_outs |= tout
            active_mask = ~macro_terminated & ~macro_time_outs

        self.last_macro_success = macro_success
        self.last_macro_collision = macro_collision

        hlp_timeout = self.episode_length_buf >= self.max_episode_length
        new_time_out = hlp_timeout & ~macro_terminated & ~macro_time_outs
        accumulated_rewards[new_time_out] -= self.hlp_timeout_penalty
        macro_time_outs |= hlp_timeout

        # Phi(s') e lido antes do reset dos ambientes em timeout; os que terminaram recebem Phi = 0.
        accumulated_rewards += potential_shaping(
            phi_start,
            reference_path_potential(self),
            episode_ended=macro_terminated | macro_time_outs,
            gamma=self.cfg.potential_shaping_gamma,
            scale=self.cfg.potential_shaping_scale,
        )

        timeout_env_ids = (hlp_timeout & ~macro_terminated).nonzero(as_tuple=False).squeeze(-1).int()
        if len(timeout_env_ids) > 0:
            self._reset_idx(timeout_env_ids)

        # Ambientes reiniciados no meio do macro-passo ficaram parados com a acao de parada;
        # zera a ultima acao para que o novo episodio comece como no treino da LLP.
        restarted_env_ids = (~active_mask).nonzero(as_tuple=False).squeeze(-1)
        if len(restarted_env_ids) > 0:
            self.diff_drive.reset(restarted_env_ids)
        if len(timeout_env_ids) > 0 or len(restarted_env_ids) > 0:
            self.obs_buf = self.observation_manager.compute(update_history=True)

        return self.obs_buf, accumulated_rewards, macro_terminated, macro_time_outs, self.extras
