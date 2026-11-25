from __future__ import annotations

import gymnasium as gym
import pytest
import torch

import rl_nav.tasks.nav.config.jackal  # noqa: F401
from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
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


def _write_llp_checkpoint(path, input_dim: int = 737) -> str:
    dims = [input_dim, 256, 256, 128, 2]
    sd = {"obs_normalizer._mean": torch.zeros(input_dim), "obs_normalizer._std": torch.ones(input_dim)}
    for layer, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:])):
        sd[f"mlp.{2 * layer}.weight"] = torch.randn(fan_out, fan_in) * 0.01
        sd[f"mlp.{2 * layer}.bias"] = torch.zeros(fan_out)
    torch.save({"actor_state_dict": sd}, path)
    return str(path)


def test_frozen_llp_policy_loading(tmp_path):
    policy = LowLevelPolicy(_write_llp_checkpoint(tmp_path / "llp.pt"))

    assert policy.input_dim == 737
    assert not any(param.requires_grad for param in policy.parameters())
    with torch.no_grad():
        actions = policy(torch.randn(8, 737))
    assert actions.shape == (8, 2)
    assert not torch.isnan(actions).any()


def test_llp_checkpoint_must_be_explicit(tmp_path):
    with pytest.raises(ValueError):
        LowLevelPolicy("")
    with pytest.raises(FileNotFoundError):
        LowLevelPolicy(str(tmp_path / "inexistente.pt"))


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
    term_dims = [(2,), (2,), (2,), (4,), (90,), (3,), (2,), (3,)]
    obs = torch.arange(num_envs * 108, dtype=torch.float32).reshape(num_envs, 108)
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
    assert torch.equal(assembled[:, 102:104], obs[:, 103:105])
    assert torch.equal(assembled[:, 104:107], preference)


def test_assemble_llp_observation_rejects_incompatible_checkpoint():
    term_names = ["lidar", "last_action", "preference"]
    term_dims = [(91,), (3,), (3,)]
    obs = torch.zeros(1, 97)
    for wrong_input_dim in (200, 95):
        with pytest.raises(ValueError):
            assemble_llp_observation(obs, term_names, term_dims, torch.zeros(1, 2), wrong_input_dim)


def test_hlp_env_cfg_structure():
    cfg = JackalBarnHLPEnvCfg()
    assert cfg.actions.preference.num_objectives == 3
    assert cfg.macro_decimation == 5
    assert cfg.hlp_collision_penalty == 2.0
    assert cfg.hlp_timeout_penalty == 2.0
    assert not hasattr(cfg, "hlp_step_penalty")
    assert cfg.potential_shaping_gamma == JackalBarnHLPPPORunnerCfg().algorithm.gamma
    assert not hasattr(cfg.rewards, "progress")
    assert cfg.diff_drive_cfg is not None
    assert cfg.diff_drive_cfg.wheel_left_joint_name == ".*left_wheel.*"


def test_hlp_timeout_is_terminal_for_ppo():
    """Com horizonte infinito o wrapper envia time_outs e o PPO soma gamma * V(s) ao timeout,
    que ja recebe penalidade e Phi = 0; o timeout fica mais barato que a colisao."""
    assert JackalBarnHLPEnvCfg().is_finite_horizon


def test_hlp_preference_action_ema_smoothing():
    class DummyScene:
        def __getitem__(self, key):
            return None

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
        ema_alpha=0.50,
    )
    env = DummyEnv()
    term = HLPPreferenceAction(cfg, env)

    # Passo 1 inicializa _prev_w com o primeiro comando [1, 0, 0]
    logits_1 = torch.tensor([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])
    term.process_actions(logits_1)
    assert term.processed_actions[0, 0] > 0.99

    # Passo 2 muda abruptamente para [0, 1, 0]; com ema_alpha = 0.50, mistura meio a meio
    logits_2 = torch.tensor([[-10.0, 10.0, -10.0], [10.0, -10.0, -10.0]])
    term.process_actions(logits_2)
    w_step2 = term.processed_actions.clone()
    assert torch.allclose(w_step2[0], torch.tensor([0.5, 0.5, 0.0]), atol=1e-4)
    assert torch.allclose(w_step2[1], torch.tensor([0.5, 0.5, 0.0]), atol=1e-4)

    # Reset restaura a distribuicao uniforme
    term.reset(torch.tensor([0]))
    assert torch.allclose(term._processed_actions[0], torch.full((3,), 1.0 / 3.0), atol=1e-5)


