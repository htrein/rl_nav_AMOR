from __future__ import annotations

import gymnasium as gym
import pytest
import torch

import rl_nav.tasks.nav.config.jackal  # noqa: F401
from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg
from rl_nav.tasks.nav.hlp_policy import LowLevelPolicy, assemble_llp_observation
from rl_nav.tasks.nav.mdp.actions import HLPPreferenceAction, HLPPreferenceActionCfg


def test_hlp_preference_action_simplex_mapping():
    class DummyScene:
        def __getitem__(self, key):
            return None

    class DummyEnv:
        num_envs = 4
        device = "cpu"
        preference_vector = None
        fixed_preference_vector = None
        scene = DummyScene()

    cfg = HLPPreferenceActionCfg(asset_name="robot", num_objectives=3, temperature=1.0)
    term = HLPPreferenceAction(cfg, DummyEnv())

    assert term.action_dim == 3

    logits = torch.tensor([
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
        [2.0, 2.0, 2.0],
    ])

    term.process_actions(logits)
    w = term.processed_actions

    assert w.shape == (4, 3)
    assert torch.all(w >= 0.0)
    assert torch.allclose(w.sum(dim=-1), torch.ones(4), atol=1e-5)

    assert w[0, 0] > 0.99
    assert w[1, 1] > 0.99
    assert w[2, 2] > 0.99
    assert torch.allclose(w[3], torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3]), atol=1e-5)


def test_frozen_llp_policy_loading():
    ckpt_path = "logs/rsl_rl/jackal_barn_moppo/2026-10-29_21-45-16/model_2298.pt"
    policy = LowLevelPolicy(ckpt_path)

    assert policy.input_dim == 107
    for param in policy.parameters():
        assert not param.requires_grad

    batch_size = 8
    dummy_obs = torch.randn(batch_size, 107)
    with torch.no_grad():
        actions = policy(dummy_obs)

    assert actions.shape == (batch_size, 2)
    assert not torch.isnan(actions).any()


def test_hlp_task_registration():
    spec = gym.spec("RLNav-Jackal-BARN-HLP-v0")
    assert spec is not None
    assert spec.entry_point == "rl_nav.tasks.nav.barn_hlp_env:JackalBarnHLPEnv"
    assert spec.kwargs["env_cfg_entry_point"].endswith("JackalBarnHLPEnvCfg")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith("JackalBarnHLPPPORunnerCfg")


def test_assemble_llp_observation_matches_checkpoint_input():
    num_envs = 2
    term_names = [
        "target_rel",
        "target_dist_head",
        "base_vel",
        "joint_vel_rel",
        "lidar",
        "last_action",
        "local_goal",
        "preference",
    ]
    term_dims = [(2,), (2,), (2,), (4,), (91,), (3,), (2,), (3,)]
    obs = torch.arange(num_envs * 109, dtype=torch.float32).reshape(num_envs, 109)
    llp_action = torch.full((num_envs, 2), -1.0)
    preference = torch.full((num_envs, 3), 1.0 / 3.0)

    assembled = assemble_llp_observation(
        obs,
        term_names,
        term_dims,
        llp_action,
        107,
        overrides={"preference": preference},
    )

    assert assembled.shape == (num_envs, 107)
    assert torch.equal(assembled[:, 10:100], obs[:, 10:100])
    assert torch.equal(assembled[:, 100:102], llp_action)
    assert torch.equal(assembled[:, 102:104], obs[:, 104:106])
    assert torch.equal(assembled[:, 104:107], preference)


def test_assemble_llp_observation_rejects_incompatible_checkpoint():
    term_names = ["lidar", "last_action", "preference"]
    term_dims = [(91,), (3,), (3,)]
    obs = torch.zeros(1, 97)
    with pytest.raises(ValueError):
        assemble_llp_observation(obs, term_names, term_dims, torch.zeros(1, 2), 200)


def test_hlp_env_cfg_structure():
    cfg = JackalBarnHLPEnvCfg()
    assert cfg.actions.preference.num_objectives == 3
    assert cfg.macro_decimation == 5
    assert cfg.hlp_collision_penalty == 2.0
    assert cfg.hlp_timeout_penalty == 2.0
    assert not hasattr(cfg, "hlp_step_penalty")
    assert hasattr(cfg.rewards, "reference_path_potential")
    assert not hasattr(cfg.rewards, "progress")
    assert cfg.diff_drive_cfg is not None
    assert cfg.diff_drive_cfg.wheel_left_joint_name == ".*left_wheel.*"


def test_hlp_preference_action_sensory_safety_floor():
    class DummyLidarData:
        ray_hits_w = torch.zeros(2, 720, 3)
        pos_w = torch.zeros(2, 3)

    class DummyLidar:
        data = DummyLidarData()
        cfg = type("Cfg", (), {"max_distance": 4.0})()

    class DummyRobotData:
        root_pos_w = torch.zeros(2, 3)
        root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

    class DummyRobot:
        data = DummyRobotData()

    class DummySensors:
        lidar = DummyLidar()

        def __contains__(self, key):
            return key == "lidar"

        def __getitem__(self, key):
            return self.lidar

    class DummyScene:
        sensors = DummySensors()

        def __getitem__(self, key):
            return DummyRobot()

    class DummyEnv:
        num_envs = 2
        device = "cpu"
        preference_vector = None
        fixed_preference_vector = None
        scene = DummyScene()

    cfg = HLPPreferenceActionCfg(
        asset_name="robot",
        num_objectives=3,
        temperature=1.0,
        min_safety_floor=0.40,
        clearance_threshold=0.35,
        ema_alpha=1.0,
    )
    env = DummyEnv()
    term = HLPPreferenceAction(cfg, env)

    # Caso 1: Lidar com folga grande (dist = 2.0 m):
    # Simula raios atingindo pontos a 2 metros
    DummyLidarData.ray_hits_w = torch.ones(2, 720, 3) * 2.0
    DummyLidarData.pos_w = torch.zeros(2, 3)
    # Logits com preferencia total em suavidade [0, 0, 10.0]
    logits = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]])
    term.process_actions(logits)
    w_large = term.processed_actions
    assert w_large[0, 2] > 0.99  # w_suav dominante quando a folga e grande

    # Caso 2: Lidar com folga critica (< 0.15 m):
    # Simula raios colados no robo a 0.28m (raio do footprint = 0.23m => folga = 0.05m)
    DummyLidarData.ray_hits_w = torch.zeros(2, 720, 3)
    DummyLidarData.ray_hits_w[:, :, 0] = 0.28
    term.process_actions(logits)
    w_crit = term.processed_actions
    # w_seg (indice 1) deve ter sido elevado para pelo menos min_safety_floor (0.40)
    assert w_crit[0, 1] >= 0.40 - 1e-4
    assert torch.allclose(w_crit.sum(dim=-1), torch.ones(2), atol=1e-5)
