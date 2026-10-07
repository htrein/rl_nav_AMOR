from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Testes unitarios e de integracao do algoritmo MOPPO."""

import tempfile
import os
import torch
from tensordict import TensorDict

from rl_nav.algorithms.moppo import MOPPO, MOPPORolloutStorage
from rsl_rl.models.mlp_model import MLPModel


def test_dirichlet_sampling():
    """Verifica que a amostragem de Dirichlet w ~ Dir(alpha) gera pontos validos no simplex."""
    alpha = torch.tensor([1.0, 1.0, 1.0])
    dist = torch.distributions.dirichlet.Dirichlet(alpha)
    samples = dist.sample((64,))

    assert samples.shape == (64, 3)
    assert torch.all(samples >= 0.0)
    assert torch.allclose(torch.sum(samples, dim=-1), torch.ones(64), atol=1e-5)


def test_moppo_storage_and_vector_gae():
    """Valida armazenamento multiobjetivo, calculo de Vantagens Generalizadas (GAE) e escalarizacao."""
    num_envs = 4
    num_steps = 8
    num_objectives = 3
    num_actions = 2
    obs_dim = 49

    obs = TensorDict({"policy": torch.randn(num_envs, obs_dim)}, batch_size=[num_envs])
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = MLPModel(
        obs,
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=[32, 32],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8},
    )
    critic = MLPModel(obs, obs_groups, "critic", num_objectives, hidden_dims=[32, 32])

    storage = MOPPORolloutStorage(
        num_envs=num_envs,
        num_transitions_per_env=num_steps,
        obs=obs,
        actions_shape=[num_actions],
        num_objectives=num_objectives,
        device="cpu",
    )

    alg = MOPPO(
        actor=actor,
        critic=critic,
        storage=storage,
        num_objectives=num_objectives,
        num_learning_epochs=2,
        num_mini_batches=2,
        device="cpu",
    )

    for _ in range(num_steps):
        with torch.inference_mode():
            actions = alg.act(obs)
        next_obs = TensorDict({"policy": torch.randn(num_envs, obs_dim)}, batch_size=[num_envs])
        rewards = torch.ones(num_envs, num_objectives)
        dones = torch.zeros(num_envs, dtype=torch.uint8)
        alg.process_env_step(next_obs, rewards, dones, {})
        obs = next_obs

    alg.compute_returns(obs)

    # Verifica shapes dos tensores multiobjetivo
    assert storage.returns.shape == (num_steps, num_envs, num_objectives)
    assert storage.advantages.shape == (num_steps, num_envs, 1)

    # Executa otimizacao via parent PPO.update()
    loss_dict = alg.update()
    assert "surrogate" in loss_dict
    assert "value" in loss_dict
    assert "entropy" in loss_dict


def test_moppo_checkpoint_serialization():
    """Valida persistencia e restauracao de pesos de ator e critico vetorial."""
    num_envs = 2
    num_objectives = 3
    num_actions = 2
    obs_dim = 49

    obs = TensorDict({"policy": torch.randn(num_envs, obs_dim)}, batch_size=[num_envs])
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = MLPModel(
        obs,
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=[16, 16],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8},
    )
    critic = MLPModel(obs, obs_groups, "critic", num_objectives, hidden_dims=[16, 16])
    storage = MOPPORolloutStorage(num_envs, 4, obs, [num_actions], num_objectives, "cpu")

    alg = MOPPO(actor, critic, storage, num_objectives=num_objectives, device="cpu")

    saved_dict = alg.save()
    assert "actor_state_dict" in saved_dict
    assert "critic_state_dict" in saved_dict

    actor2 = MLPModel(
        obs,
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=[16, 16],
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8},
    )
    critic2 = MLPModel(obs, obs_groups, "critic", num_objectives, hidden_dims=[16, 16])
    storage2 = MOPPORolloutStorage(num_envs, 4, obs, [num_actions], num_objectives, "cpu")
    alg2 = MOPPO(actor2, critic2, storage2, num_objectives=num_objectives, device="cpu")

    alg2.load(saved_dict, None, True)

    for p1, p2 in zip(alg.actor.parameters(), alg2.actor.parameters()):
        assert torch.allclose(p1, p2)
    for p1, p2 in zip(alg.critic.parameters(), alg2.critic.parameters()):
        assert torch.allclose(p1, p2)


def test_moppo_runner_integration():
    """Valida integracao completa de MOPPO com OnPolicyRunner e loop de treinamento."""
    from unittest.mock import MagicMock
    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    from rl_nav.tasks.nav.config.husky.agents.moppo_cfg import HuskyMOPPORunnerCfg

    cfg = HuskyMOPPORunnerCfg().to_dict()
    cfg["num_steps_per_env"] = 4
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1

    num_envs = 4
    obs_dim = 49
    num_actions = 2

    class MockEnv:
        def __init__(self):
            self.num_envs = num_envs
            self.num_actions = num_actions
            self.device = "cpu"
            self.max_episode_length = 100
            self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
            self.cfg = MagicMock()
            self.unwrapped = self
            self.preference_vector = torch.tensor([[0.5, 0.3, 0.2]] * num_envs)

            rm = MagicMock()
            rm._step_reward = torch.ones(num_envs, 8)
            rm._term_names = [
                "progress",
                "forward_vel",
                "target_reached",
                "heading_penalty",
                "spin_penalty",
                "safety_penalty",
                "action_rate",
                "alive",
            ]
            self.reward_manager = rm

        def get_observations(self):
            return TensorDict({"policy": torch.randn(self.num_envs, obs_dim)}, batch_size=[self.num_envs])

        def step(self, actions):
            obs = self.get_observations()
            rewards = torch.ones(self.num_envs)
            dones = torch.zeros(self.num_envs, dtype=torch.long)
            return obs, rewards, dones, {}

    with tempfile.TemporaryDirectory() as tmpdir:
        runner = OnPolicyRunner(MockEnv(), cfg, log_dir=tmpdir, device="cpu")
        runner.learn(num_learning_iterations=1)
        assert runner.current_learning_iteration == 0


def test_speed_near_obstacle_penalty():
    """Valida penalidade de velocidade proxima a obstaculos (DWA / ISO 3691-4)."""
    from unittest.mock import MagicMock
    from rl_nav.tasks.nav.mdp.rewards import speed_near_obstacle_penalty

    env = MagicMock()
    sensor = MagicMock()
    sensor.cfg.max_distance = 4.0
    sensor.data.pos_w.torch = torch.zeros(3, 3)
    sensor.data.ray_hits_w.torch = torch.tensor([
        [[0.5, 0.0, 0.0], [4.0, 0.0, 0.0]],
        [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        [[0.5, 0.0, 0.0], [4.0, 0.0, 0.0]],
    ])

    robot = MagicMock()
    robot.data.root_lin_vel_b.torch = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0],
    ])
    env.scene = MagicMock()
    env.scene.sensors = {"lidar": sensor}
    env.scene.__getitem__.return_value = robot

    penalty = speed_near_obstacle_penalty(env, safety_margin=1.0)
    assert torch.isclose(penalty[0], torch.tensor(0.5))
    assert torch.isclose(penalty[1], torch.tensor(0.0))
    assert torch.isclose(penalty[2], torch.tensor(0.0))
    assert not torch.isnan(penalty).any()


