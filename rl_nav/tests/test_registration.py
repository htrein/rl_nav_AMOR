# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym
import rl_nav.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    rl_tasks = {task_id: spec for task_id, spec in gym.registry.items() if "RLNav" in task_id}
    assert len(rl_tasks) >= 2, f"Expected at least 2 RLNav tasks, found: {list(rl_tasks.keys())}"

    assert "RLNav-Husky-v0" in rl_tasks
    assert "RLNav-Husky-MOPPO-v0" in rl_tasks

    for task_id, spec in rl_tasks.items():
        assert "env_cfg_entry_point" in spec.kwargs
        assert spec.kwargs["env_cfg_entry_point"].startswith("rl_nav.tasks")
