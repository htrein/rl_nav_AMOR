from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Subclasse de PPO (RSL-RL) para Multi-Objective PPO (MOPPO).

Referencias:
- Alegre et al., "AMOR", ACM TOG / SIGGRAPH 2025 (Secao 4, Eq. 4 e 5).
- Yang et al., NeurIPS 2019.
- Rudin et al., CoRL 2021.
"""

import inspect
import math
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.algorithms.ppo import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.env import VecEnv
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.utils.utils import resolve_class, resolve_obs_groups
from tensordict import TensorDict

from .caps import PreferenceWeightedCAPS
from .rollout_storage import MOPPORolloutStorage
from rl_nav.utils.morl_metrics import compute_ugpi_lcb


class MOPPO(PPO):
    """Implementacao de MOPPO herdando de PPO para critico vetorial e escalarizacao de vantagens."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: MOPPORolloutStorage,
        num_objectives: int = 3,
        objective_term_mapping: dict[int | str, list[str]] | None = None,
        env: VecEnv | None = None,
        use_ugpi_lcb: bool = False,
        ugpi_confidence: float = 0.95,
        ugpi_lcb_type: str = "t_test",
        ugpi_lambda: float = 1.0,
        ugpi_ensemble_size: int = 4,
        caps_temporal_coef: float = 0.0,
        **kwargs,
    ) -> None:
        ppo_params = inspect.signature(PPO.__init__).parameters
        ppo_kwargs = {k: v for k, v in kwargs.items() if k in ppo_params}
        super().__init__(actor, critic, storage, **ppo_kwargs)
        self.num_objectives = num_objectives
        self.env = env
        self.use_ugpi_lcb = use_ugpi_lcb
        self.ugpi_confidence = float(ugpi_confidence)
        self.ugpi_lcb_type = ugpi_lcb_type
        self.ugpi_lambda = float(ugpi_lambda)
        self.ugpi_ensemble_size = int(ugpi_ensemble_size)
        self.objective_term_mapping = objective_term_mapping or {
            0: ["progress", "forward_vel", "target_reached", "alive"],
            1: [
                "safety_penalty",
                "speed_near_obstacle_penalty",
                "collision_penalty",
                "alive",
            ],
            2: [
                "action_rate",
                "action_rate_l2",
                "spin_penalty",
                "angular_velocity_penalty",
                "heading_penalty",
                "heading_alignment_penalty",
                "alive",
            ],
        }
        if caps_temporal_coef > 0.0:
            self.symmetry = PreferenceWeightedCAPS(storage, caps_temporal_coef)
        dist = getattr(self.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_range"):
            dist.std_range = [0.05, 0.85]
            dist.log_std_range = [math.log(0.05), math.log(0.85)]

    @classmethod
    def construct_algorithm(cls, obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MOPPO:
        """Fabrica o algoritmo MOPPO, inicializando o critico vetorial em R^K e o buffer multiobjetivo."""
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])

        num_objectives = alg_cfg.get("num_objectives", 3)
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])

        alg_cfg = resolve_rnd_config(alg_cfg, obs, cfg["obs_groups"], env)
        alg_cfg = resolve_symmetry_config(alg_cfg, env)

        actor_params = inspect.signature(actor_class.__init__).parameters
        actor_kwargs = {k: v for k, v in actor_cfg.items() if k in actor_params}
        actor = actor_class(obs, cfg["obs_groups"], "actor", env.num_actions, **actor_kwargs).to(device)
        print(f"Actor Model: {actor}")

        if alg_cfg.pop("share_cnn_encoders", None):
            critic_cfg["cnns"] = actor.cnns

        critic_params = inspect.signature(critic_class.__init__).parameters
        critic_kwargs = {k: v for k, v in critic_cfg.items() if k in critic_params}
        critic = critic_class(obs, cfg["obs_groups"], "critic", num_objectives, **critic_kwargs).to(device)
        print(f"Critic Model (K={num_objectives}): {critic}")

        storage = MOPPORolloutStorage(env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], num_objectives, device)

        alg = cls(
            actor,
            critic,
            storage,
            env=env,
            device=device,
            multi_gpu_cfg=cfg.get("multi_gpu"),
            **alg_cfg,
        )

        alg.compile(cfg.get("torch_compile_mode"))
        return alg

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        """Extrai decomposicao vetorial do RewardManager e registra no buffer de transicao."""
        if self.env is not None and hasattr(self.env.unwrapped, "preference_vector"):
            self.transition.preferences = self.env.unwrapped.preference_vector
        else:
            self.transition.preferences = obs["policy"][:, -self.num_objectives:]

        if self.env is not None and hasattr(self.env.unwrapped, "reward_manager"):
            rm = self.env.unwrapped.reward_manager
            # _step_reward guarda o termo sem o fator dt; multiplicar recupera a mesma escala de _reward_buf.
            step_rewards = rm._step_reward * self.env.unwrapped.step_dt
            term_names = rm._term_names

            vector_rewards = torch.zeros(self.storage.num_envs, self.num_objectives, device=self.device)
            for obj_idx, terms in self.objective_term_mapping.items():
                target_idx = int(obj_idx)
                # Lista de termos (escala 1) ou dicionario termo -> escala previa do objetivo.
                scales = terms if isinstance(terms, dict) else dict.fromkeys(terms, 1.0)
                for name, scale in scales.items():
                    if name in term_names:
                        vector_rewards[:, target_idx] += scale * step_rewards[:, term_names.index(name)]
            self.transition.rewards = torch.nan_to_num(vector_rewards, nan=0.0)
        else:
            if rewards.shape[-1] == self.num_objectives:
                self.transition.rewards = torch.nan_to_num(rewards.to(self.device), nan=0.0)
            else:
                self.transition.rewards = torch.nan_to_num(rewards.view(-1, 1).repeat(1, self.num_objectives).to(self.device), nan=0.0)

        self.transition.dones = dones

        if "time_outs" in extras:
            time_outs = extras["time_outs"].unsqueeze(-1).to(self.device).float()
            self.transition.rewards += self.gamma * (self.transition.values * time_outs)

        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        """Calcula GAE vetorial por objetivo e projeta no subespaco de Pareto: A_w = w . A."""
        st = self.storage
        critic_hidden_state = self.critic.get_hidden_state()
        last_values = self.critic(obs).detach()
        self.critic.reset(hidden_state=critic_hidden_state)

        vector_advantage = torch.zeros(st.num_envs, self.num_objectives, device=self.device)
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            vector_advantage = delta + next_is_not_terminal * (self.gamma * self.lam) * vector_advantage
            st.returns[step] = vector_advantage + st.values[step]

        raw_advantages = st.returns - st.values
        if self.use_ugpi_lcb:
            adv_std = raw_advantages.std(dim=0, keepdim=True)
            raw_advantages = compute_ugpi_lcb(
                mean=raw_advantages,
                std=adv_std.expand_as(raw_advantages),
                ensemble_size=self.ugpi_ensemble_size,
                confidence=self.ugpi_confidence,
                lcb_type=self.ugpi_lcb_type,
                lambda_coef=self.ugpi_lambda,
            )

        st.advantages = torch.sum(st.preferences * raw_advantages, dim=-1, keepdim=True)

        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        losses = super().update()
        if isinstance(self.symmetry, PreferenceWeightedCAPS):
            losses["caps_temporal"] = losses.pop("symmetry")
        return losses

