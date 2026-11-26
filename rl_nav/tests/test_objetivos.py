import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch


def _env_with_command(command, prev_commands, max_linear_velocity=2.0, max_angular_velocity=1.5):
    term = SimpleNamespace(
        v_max=max_linear_velocity,
        w_max=max_angular_velocity,
        processed_actions=torch.tensor(command, dtype=torch.float32),
        prev_commands=torch.tensor(prev_commands, dtype=torch.float32),
    )
    env = MagicMock()
    env.device = "cpu"
    env.num_envs = term.processed_actions.shape[0]
    env.action_manager.active_terms = ["diff_drive"]
    env.action_manager.get_term.return_value = term
    return env


def test_command_smoothness_terms_use_first_and_second_difference():
    from rl_nav.tasks.nav.mdp.rewards import command_rate_l2, command_second_difference_l2

    constant_acceleration = _env_with_command([[1.0, 0.0]], [[[0.5, 0.0], [0.0, 0.0]]])
    assert torch.isclose(command_rate_l2(constant_acceleration), torch.tensor([0.0625])).all()
    assert torch.isclose(command_second_difference_l2(constant_acceleration), torch.tensor([0.0])).all()

    acceleration_jump = _env_with_command([[1.0, 0.0]], [[[0.5, 0.0], [0.5, 0.0]]])
    assert torch.isclose(command_second_difference_l2(acceleration_jump), torch.tensor([0.0625])).all()


def test_commanded_twist_history_observes_last_two_commands():
    from rl_nav.tasks.nav.mdp.observations import commanded_twist_history

    env = _env_with_command([[1.0, 0.75]], [[[0.5, -1.5], [0.0, 0.0]]])
    assert torch.allclose(commanded_twist_history(env), torch.tensor([[0.5, 0.5, 0.25, -1.0]]))

    hlp_env_during_init = MagicMock(spec=["num_envs", "device"], num_envs=3, device="cpu")
    assert commanded_twist_history(hlp_env_during_init).shape == (3, 4)


def test_ppo_baseline_reward_is_balanced_scalarization_of_moppo():
    """AMOR, Sec. 7.2: o PPO usa os pesos medios fixos w_i = 1/m da mesma recompensa vetorial."""
    from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import BARN_OBJECTIVE_TERM_MAPPING, SAFETY_SCALE
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnRewardsCfg, JackalBarnPPOEnvCfg

    raw = BarnRewardsCfg()
    ppo = JackalBarnPPOEnvCfg().rewards
    num_objectives = len(BARN_OBJECTIVE_TERM_MAPPING)
    assert ppo.progress.weight == raw.progress.weight
    assert math.isclose(ppo.safety_penalty.weight, raw.safety_penalty.weight * SAFETY_SCALE / num_objectives)
    assert ppo.spin_penalty is None
