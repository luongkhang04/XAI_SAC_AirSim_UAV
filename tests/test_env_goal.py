from __future__ import annotations

import math

import numpy as np
import pytest

from xai_sac_airsim.config import ProjectConfig
from xai_sac_airsim.env import XaiSacAirSimEnv, obstacle_points_from_depth_grid


class DummyGoalAdapter:
    def __init__(self, colliding_positions: set[tuple[float, float, float]]) -> None:
        self.colliding_positions = colliding_positions
        self.checked_positions: list[tuple[float, float, float]] = []

    def position_overlaps_obstacle(self, position: np.ndarray, yaw_rad: float = 0.0, clearance_m: float = 0.0) -> bool:
        key = tuple(float(x) for x in position)
        self.checked_positions.append(key)
        return key in self.colliding_positions


def test_random_goal_sampling_rejects_colliding_candidate() -> None:
    env = XaiSacAirSimEnv(ProjectConfig(), connect=False)
    adapter = DummyGoalAdapter({(1.0, 0.0, 5.0)})
    env.adapter = adapter  # type: ignore[assignment]
    env.env_cfg.goal_sample_attempts = 2
    candidates = iter(
        [
            np.array([1.0, 0.0, 5.0], dtype=np.float32),
            np.array([3.0, 0.0, 5.0], dtype=np.float32),
        ]
    )
    env._sample_unchecked_goal_position = lambda: next(candidates)  # type: ignore[method-assign]

    goal = env._sample_goal_position()

    np.testing.assert_allclose(goal, np.array([3.0, 0.0, 5.0], dtype=np.float32))
    assert adapter.checked_positions == [(1.0, 0.0, 5.0), (3.0, 0.0, 5.0)]


def test_fixed_goal_raises_when_it_overlaps_obstacle() -> None:
    config = ProjectConfig()
    config.environment.goal_position = [1.0, 0.0, 5.0]
    env = XaiSacAirSimEnv(config, connect=False)
    env.adapter = DummyGoalAdapter({(1.0, 0.0, 5.0)})  # type: ignore[assignment]

    with pytest.raises(RuntimeError, match="Configured goal_position"):
        env._sample_goal_position()


def test_obstacle_points_from_depth_grid_projects_center_column_to_heading() -> None:
    points = obstacle_points_from_depth_grid(
        depth_feature_m=np.array([15.0, 2.0, 15.0], dtype=np.float32),
        position=np.array([1.0, 1.0, 5.0], dtype=np.float32),
        yaw_rad=math.pi / 2.0,
        rows=1,
        cols=3,
        max_depth_m=15.0,
        horizontal_fov_rad=math.radians(90.0),
    )

    assert points == pytest.approx(np.array([[1.0, 3.0]], dtype=np.float32))
