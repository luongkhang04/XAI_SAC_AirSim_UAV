from __future__ import annotations

import numpy as np

from xai_sac_airsim.config import ProjectConfig
from xai_sac_airsim.env import XaiSacAirSimEnv


def test_random_goal_sampling_falls_back_instead_of_raising() -> None:
    env = XaiSacAirSimEnv(ProjectConfig(), connect=False)
    fallback_goal = np.array([10.0, 0.0, 5.0], dtype=np.float32)
    env._sample_unchecked_goal_position = lambda: fallback_goal
    env._goal_rejection_reason = lambda goal: "test rejection"

    goal = env._sample_goal_position()

    np.testing.assert_allclose(goal, fallback_goal)
    assert env.goal_sample_failures == 1
