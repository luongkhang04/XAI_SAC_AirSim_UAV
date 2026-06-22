from __future__ import annotations

import numpy as np

from xai_sac_airsim.config import ActionConfig, EnvironmentConfig, RewardConfig
from xai_sac_airsim.reward import compute_reward


def test_terminal_goal_reward() -> None:
    terms = compute_reward(
        RewardConfig(),
        EnvironmentConfig(),
        ActionConfig(),
        position=np.array([0.0, 0.0, 0.0]),
        goal=np.array([0.0, 0.0, 0.0]),
        action=np.zeros(3),
        previous_distance=1.0,
        initial_distance=1.0,
        min_depth_m=15.0,
        relative_yaw_rad=0.0,
        reached_goal=True,
        crashed=False,
        outside_workspace=False,
    )
    assert terms.reward == 10.0
    assert terms.terminal_reason == "goal"


def test_altitude_reward_ignores_xy_deviation() -> None:
    reward_cfg = RewardConfig(alpha_dist=0.0, alpha_alt=1.0, alpha_obs=0.0, alpha_act=0.0, alpha_yaw=0.0)
    env_cfg = EnvironmentConfig()
    action_cfg = ActionConfig()
    goal = np.array([0.0, 0.0, 0.0])

    on_path = compute_reward(
        reward_cfg,
        env_cfg,
        action_cfg,
        position=np.array([0.0, 0.0, 2.0]),
        goal=goal,
        action=np.zeros(3),
        previous_distance=10.0,
        initial_distance=10.0,
        min_depth_m=15.0,
        relative_yaw_rad=0.0,
        reached_goal=False,
        crashed=False,
        outside_workspace=False,
    )
    off_path = compute_reward(
        reward_cfg,
        env_cfg,
        action_cfg,
        position=np.array([50.0, -50.0, 2.0]),
        goal=goal,
        action=np.zeros(3),
        previous_distance=10.0,
        initial_distance=10.0,
        min_depth_m=15.0,
        relative_yaw_rad=0.0,
        reached_goal=False,
        crashed=False,
        outside_workspace=False,
    )

    assert on_path.r_alt == 0.4
    assert off_path.r_alt == on_path.r_alt
    assert off_path.reward == on_path.reward
