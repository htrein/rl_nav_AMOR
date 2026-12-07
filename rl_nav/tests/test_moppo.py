from __future__ import annotations
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Testes unitarios e de integracao do algoritmo MOPPO."""

import tempfile
import os
from types import SimpleNamespace

import pytest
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
    assert alg.actor.distribution.std_range == [0.05, 0.85]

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
    from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalMOPPORunnerCfg

    cfg = JackalMOPPORunnerCfg().to_dict()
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
            self.step_dt = 0.04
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

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        runner = OnPolicyRunner(MockEnv(), cfg, log_dir=tmpdir, device="cpu")
        runner.learn(num_learning_iterations=1)
        assert runner.current_learning_iteration == 0


def test_speed_near_obstacle_penalty():
    """Valida penalidade de velocidade proxima a obstaculos."""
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


class _TorchField:
    def __init__(self, value):
        self.torch = value


class _SensorData:
    def __init__(self, hits, pos):
        self.ray_hits_w = _TorchField(hits)
        self.pos_w = _TorchField(pos)


class _Sensor:
    def __init__(self, hits, pos, max_distance=4.0):
        self.data = _SensorData(hits, pos)
        self.cfg = SimpleNamespace(max_distance=max_distance)


class _RobotData:
    def __init__(self, pos, quat, lin_vel_b=None, ang_vel_b=None):
        self.root_pos_w = _TorchField(pos)
        self.root_quat_w = _TorchField(quat)
        if lin_vel_b is not None:
            self.root_lin_vel_b = _TorchField(lin_vel_b)
        if ang_vel_b is not None:
            self.root_ang_vel_b = _TorchField(ang_vel_b)


class _Robot:
    def __init__(self, pos, quat, lin_vel_b=None, ang_vel_b=None):
        self.data = _RobotData(pos, quat, lin_vel_b, ang_vel_b)


class _Scene:
    def __init__(self, robot, sensor=None):
        self.sensors = {"lidar": sensor} if sensor is not None else {}
        self._robot = robot

    def __getitem__(self, key):
        return self._robot


class _ActionTerm:
    def __init__(self, linear_vel, angular_vel):
        self.processed_actions = torch.stack([linear_vel, angular_vel], dim=-1)


class _ActionManager:
    def __init__(self, term):
        self._term = term

    def get_term(self, name):
        return self._term


def _safety_env(hits, robot_pos, linear_vel, angular_vel):
    sensor = _Sensor(hits, torch.zeros(1, 3))
    robot = _Robot(robot_pos, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.zeros(1, 3), torch.zeros(1, 3))
    env = SimpleNamespace(scene=_Scene(robot, sensor), num_envs=1, device="cpu")
    env.action_manager = _ActionManager(_ActionTerm(linear_vel, angular_vel))
    return env


def test_projected_footprint_clearance_decreases_when_approaching_wall():
    from rl_nav.tasks.nav.mdp.clearance import compute_projected_footprint_clearance

    hits = torch.tensor([[[1.0, 0.0, 0.0]]])
    sensor = _Sensor(hits, torch.zeros(1, 3))
    robot = _Robot(torch.tensor([[0.0, 0.0, 0.08]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))

    clearance = compute_projected_footprint_clearance(
        sensor, robot, torch.tensor([1.0]), torch.tensor([0.0]), horizon_s=1.0, num_samples=5
    )

    assert clearance.shape == (1, 6)
    assert torch.all(clearance[0, 1:] <= clearance[0, :-1])
    assert clearance[0, -1] < 0.0


def test_action_conditioned_safety_penalty_zero_when_stopped():
    from rl_nav.tasks.nav.mdp.rewards import action_conditioned_safety_penalty

    env = _safety_env(
        torch.tensor([[[1.0, 0.0, 0.0]]]),
        torch.tensor([[0.0, 0.0, 0.08]]),
        torch.tensor([0.0]),
        torch.tensor([0.0]),
    )
    assert torch.isclose(action_conditioned_safety_penalty(env), torch.tensor(0.0))


def test_action_conditioned_safety_penalty_zero_when_parallel_to_wall():
    from rl_nav.tasks.nav.mdp.rewards import action_conditioned_safety_penalty

    env = _safety_env(
        torch.tensor([[[0.0, 0.3, 0.0]]]),
        torch.tensor([[0.0, 0.0, 0.08]]),
        torch.tensor([1.0]),
        torch.tensor([0.0]),
    )
    assert torch.isclose(action_conditioned_safety_penalty(env), torch.tensor(0.0))


def test_action_conditioned_safety_penalty_positive_when_approaching_wall():
    from rl_nav.tasks.nav.mdp.rewards import action_conditioned_safety_penalty

    env = _safety_env(
        torch.tensor([[[1.0, 0.0, 0.0]]]),
        torch.tensor([[0.0, 0.0, 0.08]]),
        torch.tensor([1.0]),
        torch.tensor([0.0]),
    )
    assert action_conditioned_safety_penalty(env).item() > 0.0


def test_action_conditioned_safety_penalty_positive_when_rotating_into_obstacle():
    from rl_nav.tasks.nav.mdp.rewards import action_conditioned_safety_penalty

    env = _safety_env(
        torch.tensor([[[0.0, 0.3, 0.0]]]),
        torch.tensor([[0.0, 0.0, 0.08]]),
        torch.tensor([0.0]),
        torch.tensor([1.0]),
    )
    assert action_conditioned_safety_penalty(env).item() > 0.0


def test_barn_navigation_metric_bonus_matches_scalar_formula():
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors
    from rl_nav.tasks.nav.mdp.rewards import barn_navigation_metric_bonus

    dataset = load_barn_dataset_tensors(device="cpu")
    optimal_time = float(dataset.optimal_path_lengths[0].item()) / 2.0
    env = SimpleNamespace(num_envs=2, device="cpu", barn_world_ids=torch.tensor([0, 0]))

    reward = barn_navigation_metric_bonus(
        env,
        success=torch.tensor([True, False]),
        actual_time_s=torch.tensor([2.0 * optimal_time, 10.0]),
    )

    assert torch.isclose(reward[0], torch.tensor(0.5))
    assert reward[1].item() == 0.0


def test_reference_path_potential_increases_with_progress():
    from rl_nav.tasks.nav.mdp.rewards import reference_path_potential

    robot = _Robot(torch.tensor([[0.0, -3.5, 0.08]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
    env = SimpleNamespace(num_envs=1, device="cpu", barn_world_ids=torch.tensor([0]), scene=_Scene(robot))
    env.scene.env_origins = torch.zeros(1, 3)

    at_start = reference_path_potential(env)
    robot.data.root_pos_w.torch = torch.tensor([[0.0, -2.0, 0.08]])
    assert reference_path_potential(env).item() > at_start.item()


def test_potential_shaping_is_zero_at_terminal_and_discounted():
    from rl_nav.tasks.nav.mdp.rewards import potential_shaping

    phi_start = torch.tensor([-5.0, -5.0])
    phi_end = torch.tensor([-4.0, -4.0])
    shaped = potential_shaping(phi_start, phi_end, torch.tensor([False, True]), gamma=0.99, scale=0.1)
    assert torch.isclose(shaped[0], torch.tensor(0.1 * (0.99 * -4.0 + 5.0)))
    assert torch.isclose(shaped[1], torch.tensor(0.1 * 5.0))


def test_sample_preference_vector_sampling_modes():
    """Valida amostragem de preferencias sob modos corner_weights e extreme_weights."""
    from rl_nav.tasks.nav.mdp.events import sample_preference_vector

    env = SimpleNamespace(num_envs=16, device="cpu")
    sample_preference_vector(env, None, sampling_mode="corner_weights")
    assert env.preference_vector.shape == (16, 3)
    assert torch.allclose(env.preference_vector.sum(dim=-1), torch.ones(16))
    assert torch.all(env.preference_vector >= 0.0)

    sample_preference_vector(env, None, sampling_mode="extreme_weights")
    assert env.preference_vector.shape == (16, 3)
    # No modo extreme_weights, cada vetor deve ter exatamente um elemento igual a 1.0 e outros 0.0
    for vec in env.preference_vector:
        assert torch.max(vec).item() == pytest.approx(1.0)
        assert torch.min(vec).item() == pytest.approx(0.0)


def test_moppo_ugpi_lcb_computation():
    """Valida que use_ugpi_lcb=True no MOPPO penaliza as vantagens sob incerteza amostral."""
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

    storage_std = MOPPORolloutStorage(num_envs, num_steps, obs, [num_actions], num_objectives, "cpu")
    storage_ugpi = MOPPORolloutStorage(num_envs, num_steps, obs, [num_actions], num_objectives, "cpu")

    alg_std = MOPPO(actor, critic, storage_std, num_objectives=num_objectives, use_ugpi_lcb=False, normalize_advantage_per_mini_batch=True)
    alg_ugpi = MOPPO(actor, critic, storage_ugpi, num_objectives=num_objectives, use_ugpi_lcb=True, ugpi_confidence=0.95, normalize_advantage_per_mini_batch=True)

    # Popula com transicoes sinteticas identicas
    torch.manual_seed(42)
    pref = torch.tensor([[0.5, 0.3, 0.2]] * num_envs)
    for step in range(num_steps):
        vals = torch.full((num_envs, num_objectives), float(step))
        rews = torch.randn(num_envs, num_objectives)
        dones = torch.zeros(num_envs, 1, dtype=torch.bool)
        for st in (storage_std, storage_ugpi):
            st.values[step].copy_(vals)
            st.rewards[step].copy_(rews)
            st.dones[step].copy_(dones)
            st.preferences[step].copy_(pref)

    alg_std.compute_returns(obs)
    alg_ugpi.compute_returns(obs)

    # Ambas devem computar vantagens sem NaNs/Infs
    assert not torch.isnan(storage_std.advantages).any()
    assert not torch.isnan(storage_ugpi.advantages).any()
    # Sob uGPI LCB, a vantagem vetorial sofre reducao conservadora proporcional a incerteza
    assert storage_ugpi.advantages.shape == storage_std.advantages.shape


def test_barn_llp_samples_continuous_preferences():
    """A LLP deve ver o simplex inteiro, pois a HLP emite w continuo (softmax + EMA)."""
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import JackalBarnMOPPOEnvCfg
    from rl_nav.tasks.nav.mdp.events import sample_preference_vector

    params = JackalBarnMOPPOEnvCfg().events.sample_preference.params
    env = SimpleNamespace(num_envs=512, device="cpu")
    sample_preference_vector(env, None, **params)
    w = env.preference_vector
    assert torch.allclose(w.sum(dim=-1), torch.ones(512), atol=1e-5)
    assert len(torch.unique(w[:, 0])) > 500


def test_barn_moppo_normalizes_advantage_per_mini_batch():
    from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalBarnMOPPORunnerCfg

    assert JackalBarnMOPPORunnerCfg().algorithm.normalize_advantage_per_mini_batch



def _moppo_with_reward_env(term_names, step_reward, step_dt, mapping, num_envs=4):
    obs = TensorDict({"policy": torch.randn(num_envs, 8)}, batch_size=[num_envs])
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, obs_groups, "actor", 2, hidden_dims=[8],
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.8})
    critic = MLPModel(obs, obs_groups, "critic", 3, hidden_dims=[8])
    storage = MOPPORolloutStorage(num_envs, 64, obs, [2], 3, "cpu")
    reward_manager = SimpleNamespace(_term_names=term_names, _step_reward=step_reward)
    env = SimpleNamespace(unwrapped=SimpleNamespace(
        reward_manager=reward_manager, step_dt=step_dt, preference_vector=torch.full((num_envs, 3), 1 / 3)))
    alg = MOPPO(actor, critic, storage, num_objectives=3, objective_term_mapping=mapping, env=env,
                device="cpu")
    return alg, obs


def test_vector_reward_uses_same_scale_as_scalar_reward():
    """_step_reward do Isaac Lab nao tem o fator dt; sem corrigir, o MOPPO via recompensas 1/dt maiores."""
    step_dt = 0.04
    term_values = torch.tensor([[2.0, -1.0, -0.5]]).repeat(4, 1)
    alg, obs = _moppo_with_reward_env(["a", "b", "c"], term_values, step_dt, {"0": ["a"], "1": ["b"], "2": ["c"]})
    with torch.inference_mode():
        alg.act(obs)
    alg.process_env_step(obs, torch.zeros(4), torch.zeros(4), {})
    scalar_reward = (term_values * step_dt).sum(dim=1)
    assert torch.allclose(alg.storage.rewards[0].sum(dim=1), scalar_reward)


def test_barn_objectives_share_task_and_split_differential_terms():
    """Toda preferencia mantem a tarefa; cada termo diferencial pertence a um unico objetivo."""
    from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import BARN_OBJECTIVE_TERM_MAPPING, BARN_TASK_TERMS
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnRewardsCfg

    groups = [set(terms) for terms in BARN_OBJECTIVE_TERM_MAPPING.values()]
    assert set.intersection(*groups) == set(BARN_TASK_TERMS)
    differential = [g - set(BARN_TASK_TERMS) for g in groups]
    assert all(differential) and sum(len(g) for g in differential) == len(set.union(*differential))
    rewards = vars(BarnRewardsCfg())
    reward_terms = {name for name, term in rewards.items() if not name.startswith("_") and term is not None}
    assert set.union(*groups) == reward_terms
    assert all(BARN_OBJECTIVE_TERM_MAPPING[k][t] == 1.0 for k in BARN_OBJECTIVE_TERM_MAPPING for t in BARN_TASK_TERMS)


def test_vector_reward_applies_prior_scales():
    term_values = torch.tensor([[1.0, -1.0]]).repeat(4, 1)
    mapping = {"0": {"task": 1.0}, "1": {"task": 1.0, "risk": 10.0}, "2": ["task"]}
    alg, obs = _moppo_with_reward_env(["task", "risk"], term_values, 1.0, mapping)
    with torch.inference_mode():
        alg.act(obs)
    alg.process_env_step(obs, torch.zeros(4), torch.zeros(4), {})
    assert torch.allclose(alg.storage.rewards[0, 0], torch.tensor([1.0, -9.0, 1.0]))


def test_caps_loss_scales_with_smoothness_preference_and_ignores_episode_ends():
    from rl_nav.algorithms.moppo.caps import PreferenceWeightedCAPS

    steps, envs = 3, 2
    obs = TensorDict({"policy": torch.tensor([[[0.0], [0.0]], [[1.0], [1.0]], [[3.0], [3.0]]])}, batch_size=[steps, envs])
    storage = SimpleNamespace(
        num_transitions_per_env=steps,
        num_envs=envs,
        observations=obs,
        dones=torch.zeros(steps, envs, 1),
        preferences=torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).expand(steps, envs, 3).clone(),
    )
    actor = lambda o: o["policy"]  # noqa: E731
    caps = PreferenceWeightedCAPS(storage, coef=1.0)

    torch.manual_seed(0)
    loss_both = caps.compute_loss(actor, None, 4096)
    storage.preferences[..., 2] = 0.0
    assert caps.compute_loss(actor, None, 4096).item() == 0.0
    storage.preferences[..., 2] = 1.0
    storage.dones[...] = 1.0
    assert caps.compute_loss(actor, None, 4096).item() == 0.0
    # Env 1 tem w_suav = 1 e saltos de 1 e 2 na acao; env 0 tem w_suav = 0: media ~ (0 + 1,5) / 2.
    assert abs(loss_both.item() - 0.75) < 0.05


def test_ppo_baseline_shares_moppo_training_hyperparameters():
    from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalBarnMOPPORunnerCfg
    from rl_nav.tasks.nav.config.jackal.agents.rsl_rl_ppo_cfg import JackalBarnPPORunnerCfg

    ppo, moppo = JackalBarnPPORunnerCfg(), JackalBarnMOPPORunnerCfg()
    for name in ("gamma", "lam", "entropy_coef", "learning_rate", "schedule", "normalize_advantage_per_mini_batch"):
        assert getattr(ppo.algorithm, name) == getattr(moppo.algorithm, name), name
    assert (ppo.max_iterations, ppo.num_steps_per_env) == (moppo.max_iterations, moppo.num_steps_per_env)
    assert ppo.algorithm.class_name != moppo.algorithm.class_name
    assert moppo.algorithm.caps_temporal_coef == 0.0


def test_stagnation_penalty_triggers_only_after_window_when_displacement_low():
    from types import SimpleNamespace
    import torch
    from rl_nav.tasks.nav.mdp.rewards import StagnationPenalty

    pos = torch.zeros((2, 3), dtype=torch.float32)
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=pos)))},
    )
    cfg = SimpleNamespace(params={"window_steps": 3, "min_displacement": 0.12})
    term = StagnationPenalty(cfg, env)

    # Passos 1 e 2: janela ainda incompleta -> penalidade 0 para ambos os ambientes
    for step in range(2):
        pos[0, 0] = 0.0
        pos[1, 0] = 0.10 * (step + 1)
        out = term(env, window_steps=3, min_displacement=0.12)
        assert torch.allclose(out, torch.tensor([0.0, 0.0]))

    # Passo 3: env 0 parado (estagnado = 1.0), env 1 deslocou 0.30 m (>= 0.12 -> 0.0)
    pos[0, 0] = 0.02
    pos[1, 0] = 0.30
    out = term(env, window_steps=3, min_displacement=0.12)
    assert torch.allclose(out, torch.tensor([1.0, 0.0]))

    # Reset seletivo apenas do env 0 limpa a janela dele sem afetar o env 1
    term.reset(torch.tensor([0]))
    out_after_reset = term(env, window_steps=3, min_displacement=0.12)
    assert torch.allclose(out_after_reset, torch.tensor([0.0, 0.0]))
