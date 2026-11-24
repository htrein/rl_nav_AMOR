import numpy as np
import pandas as pd

from rl_nav.utils.barn_analysis import (
    difficulty_label,
    preference_by_clearance,
    safety_clearance_correlation,
    success_by_difficulty,
)


def test_difficulty_terciles_follow_world_index():
    assert [difficulty_label(w) for w in (0, 99, 100, 199, 200, 299)] == [
        "facil",
        "facil",
        "medio",
        "medio",
        "dificil",
        "dificil",
    ]


def test_success_by_difficulty():
    trials = pd.DataFrame({"world_idx": [5, 6, 150, 250, 251], "success": [1, 1, 0, 1, 0]})
    rates = success_by_difficulty(trials)
    assert rates.tolist() == [1.0, 0.0, 0.5]


def test_hlp_that_prioritizes_safety_in_narrow_spaces_is_detected():
    clearance = np.linspace(0.02, 1.0, 300)
    w1 = 0.8 - 0.6 * clearance
    w0 = 1.0 - w1 - 0.1
    steps = pd.DataFrame({"clearance_m": clearance, "w0": w0, "w1": w1, "w2": np.full(300, 0.1)})

    rho, p_value = safety_clearance_correlation(steps)
    assert rho < -0.9 and p_value < 0.01
    by_clearance = preference_by_clearance(steps)
    assert by_clearance.loc["estreito", "w1"] > by_clearance.loc["aberto", "w1"]
