import torch

from rl_nav.utils.motion_metrics import MotionStats


def test_constant_acceleration_has_zero_jerk():
    stats = MotionStats(num_envs=1, dt_s=0.04, device="cpu")
    for k in range(20):
        stats.update(torch.tensor([[0.04 * k, 0.0]]), torch.tensor([1.0]), torch.tensor([True]))
    assert torch.allclose(stats.rms_jerk(), torch.zeros(1, 2), atol=1e-3)


def test_velocity_step_produces_jerk_and_masked_envs_are_ignored():
    stats = MotionStats(num_envs=2, dt_s=0.04, device="cpu")
    for k in range(10):
        v = 0.0 if k < 5 else 1.0
        vel = torch.tensor([[v, 0.0], [v, 0.0]])
        stats.update(vel, torch.tensor([1.0, 1.0]), torch.tensor([True, False]))
    jerk = stats.rms_jerk()
    assert jerk[0, 0] > 100.0
    assert jerk[1, 0] == 0.0
    assert stats.steps[1] == 0


def test_low_clearance_fraction():
    stats = MotionStats(num_envs=1, dt_s=0.04, device="cpu")
    for clearance in (0.05, 0.05, 0.5, 0.5):
        stats.update(torch.zeros(1, 2), torch.tensor([clearance]), torch.tensor([True]))
    assert torch.isclose(stats.low_clearance_fraction(), torch.tensor([0.5]))
