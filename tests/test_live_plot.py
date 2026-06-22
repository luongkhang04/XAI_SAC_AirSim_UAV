from __future__ import annotations

import pytest

from xai_sac_airsim.config import RewardConfig
from xai_sac_airsim.live_plot import padded_axis_range, make_plot_payload, reward_weights_from_config


def test_make_plot_payload_adds_signed_weighted_reward_terms() -> None:
    reward_config = RewardConfig(
        alpha_dist=2.0,
        alpha_alt=3.0,
        alpha_obs=4.0,
        alpha_act=5.0,
        alpha_yaw=6.0,
    )
    info = {
        "episode_num": 1,
        "position": [1.0, 2.0, 3.0],
        "goal_position": [4.0, 5.0, 6.0],
        "obstacle_points_xy": [[7.0, 8.0], [float("nan"), 9.0]],
        "state_raw": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0],
        "min_depth_m": 12.0,
        "reward_terms": {
            "reward": -0.3,
            "r_dist": 0.5,
            "r_alt": 0.25,
            "r_obs": 0.1,
            "r_act": 0.2,
            "r_yaw": 0.3,
            "terminal_reason": None,
        },
    }

    payload = make_plot_payload(
        step=10,
        info=info,
        reward=-0.3,
        done=False,
        reward_weights=reward_weights_from_config(reward_config),
    )

    assert payload["weighted_reward_terms"] == pytest.approx(
        {
            "r_dist": 1.0,
            "r_alt": -0.75,
            "r_obs": -0.4,
            "r_act": -1.0,
            "r_yaw": -1.8,
        }
    )
    assert "state_raw" not in payload
    assert "min_depth_m" not in payload
    assert payload["obstacle_points_xy"] == [[7.0, 8.0]]


def test_padded_axis_range_includes_goal_like_outlier() -> None:
    axis_range = padded_axis_range([0.0, 1.0, 50.0])

    assert axis_range is not None
    assert axis_range[0] < 0.0
    assert axis_range[1] > 50.0
