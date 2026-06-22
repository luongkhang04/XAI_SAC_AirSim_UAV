from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .airsim_adapter import AirSimAdapter, wrap_to_pi
from .config import ProjectConfig, load_config
from .reward import RewardTerms, compute_reward


class XaiSacAirSimEnv(gym.Env):
    """Gymnasium environment for 3-D AirSim UAV navigation.

    Observation layout:
      - 25 depth proximity features from a 5 x 5 depth grid.
      - 6 state features: d_xy, d_z, relative_yaw, v_xy, v_z, yaw_rate.

    Action layout:
      - forward velocity, vertical velocity, yaw rate.
    """

    metadata = {"render_modes": ["rgb_array", "depth_array"]}

    def __init__(self, config: ProjectConfig | str | Path | None = None, connect: bool = True) -> None:
        super().__init__()
        self.config = load_config(config) if not isinstance(config, ProjectConfig) else config
        self.env_cfg = self.config.environment
        self.action_cfg = self.config.action
        self.reward_cfg = self.config.reward

        self.depth_grid_shape = (self.env_cfg.depth_grid_rows, self.env_cfg.depth_grid_cols)
        self.feature_names = build_feature_names(*self.depth_grid_shape)

        # The action is exactly the paper's 3-D continuous command:
        # forward velocity, vertical velocity, yaw rate.
        yaw_rate_max = math.radians(self.action_cfg.yaw_rate_max_deg)
        self.action_space = spaces.Box(
            low=np.array([self.action_cfg.v_xy_min, -self.action_cfg.v_z_max, -yaw_rate_max], dtype=np.float32),
            high=np.array([self.action_cfg.v_xy_max, self.action_cfg.v_z_max, yaw_rate_max], dtype=np.float32),
            dtype=np.float32,
        )

        # Depth proximity features live in [0, 1]. State features are normalized
        # with signed ranges where heading, altitude, and vertical rates can be negative.
        obs_low = np.array([0.0] * 25 + [0.0, -1.0, -1.0, 0.0, -1.0, -1.0], dtype=np.float32)
        obs_high = np.array([1.0] * 25 + [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # connect=False is used by tests and static smoke checks that should not
        # require an AirSim process to be running.
        self.adapter: AirSimAdapter | None = AirSimAdapter(self.config.airsim, self.action_cfg) if connect else None
        self.start_position = np.asarray(self.env_cfg.start_position, dtype=np.float32)
        self.goal_position = np.zeros(3, dtype=np.float32)
        self.previous_distance = 0.0
        self.initial_distance = 1.0
        self.step_count = 0
        self.episode_count = 0
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_yaw_rad = 0.0
        self.last_depth_m: np.ndarray | None = None
        self.last_depth_raw_m: np.ndarray | None = None
        self.last_depth_feature_m = np.zeros(25, dtype=np.float32)
        self.last_obstacle_points_xy = np.empty((0, 2), dtype=np.float32)
        self.last_observation = np.zeros(31, dtype=np.float32)
        self.last_state_raw = np.zeros(6, dtype=np.float32)
        self.last_reward_terms: RewardTerms | None = None
        self.goal_sample_failures = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._ensure_connected()
        self.step_count = 0
        self.episode_count += 1
        self.start_position = np.asarray(self.env_cfg.start_position, dtype=np.float32)
        # Goals can be fixed from config or sampled around the start point.
        self.goal_position = self._sample_goal_position()
        start_yaw = float(self.np_random.uniform(0.0, self.env_cfg.start_random_yaw_rad))
        self.adapter.reset(self.start_position, start_yaw)

        # Rdist is normalized by the initial 3-D start-to-goal distance.
        self.initial_distance = max(float(np.linalg.norm(self.start_position - self.goal_position)), 1e-6)
        self.previous_distance = self.initial_distance
        self.last_action = np.zeros(3, dtype=np.float32)

        obs = self._get_observation()
        return obs, self._info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._ensure_connected()
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.last_action = action

        # Apply the command first; all termination/reward checks use the resulting state.
        self.adapter.step(action)
        obs = self._get_observation()
        self.step_count += 1

        position = self.last_state_position
        relative_yaw = float(self.last_state_raw[2])
        reached_goal = self._is_goal_reached(position)
        crashed = self._is_crashed()
        outside_workspace = self._is_outside_workspace(position)
        truncated = self.step_count >= self.env_cfg.max_episode_steps

        # Reward terms are split out so TensorBoard/logging can inspect why a
        # policy is succeeding or failing, not only the scalar reward.
        reward_terms = compute_reward(
            self.reward_cfg,
            self.env_cfg,
            self.action_cfg,
            position=position,
            goal=self.goal_position,
            action=action,
            previous_distance=self.previous_distance,
            initial_distance=self.initial_distance,
            min_depth_m=float(np.nanmin(self.last_depth_m)),
            relative_yaw_rad=relative_yaw,
            reached_goal=reached_goal,
            crashed=crashed,
            outside_workspace=outside_workspace,
        )
        self.last_reward_terms = reward_terms
        self.previous_distance = float(np.linalg.norm(position - self.goal_position))

        terminated = reached_goal or crashed or outside_workspace
        info = self._info()
        info["is_success"] = reached_goal
        info["is_crash"] = crashed
        info["is_not_in_workspace"] = outside_workspace
        info["is_timeout"] = truncated and not terminated

        return obs, reward_terms.reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self.last_depth_m

    def get_scene_image(self) -> np.ndarray:
        self._ensure_connected()
        return self.adapter.get_scene_image()

    def close(self) -> None:
        if self.adapter is not None:
            self.adapter.close()

    def _sample_goal_position(self) -> np.ndarray:
        if self.env_cfg.goal_position is not None:
            goal = np.asarray(self.env_cfg.goal_position, dtype=np.float32)
            rejection_reason = self._goal_rejection_reason(goal)
            if rejection_reason is not None:
                raise RuntimeError(f"Configured goal_position {goal.tolist()} is invalid: {rejection_reason}.")
            return goal

        attempts = max(1, int(self.env_cfg.goal_sample_attempts))
        last_rejection_reason = "no candidates were sampled"
        last_goal: np.ndarray | None = None
        for _ in range(attempts):
            goal = self._sample_unchecked_goal_position()
            last_goal = goal
            rejection_reason = self._goal_rejection_reason(goal)
            if rejection_reason is None:
                return goal
            last_rejection_reason = rejection_reason

        self.goal_sample_failures += 1
        fallback_goal = last_goal if last_goal is not None else self._sample_unchecked_goal_position()
        print(
            "Warning: failed to sample a collision-checked goal after "
            f"{attempts} attempts; using unchecked fallback goal "
            f"{fallback_goal.tolist()}. Last rejection: {last_rejection_reason}."
        )
        return fallback_goal

    def _sample_unchecked_goal_position(self) -> np.ndarray:
        # Match the legacy project: randomize goal bearing while keeping a
        # configurable 3-D altitude offset.
        angle = float(self.np_random.uniform(0.0, self.env_cfg.goal_random_yaw_rad))
        z_min, z_max = self.env_cfg.goal_z_offset_range
        goal = self.start_position.copy()
        goal[0] += self.env_cfg.goal_distance * math.cos(angle)
        goal[1] += self.env_cfg.goal_distance * math.sin(angle)
        goal[2] += float(self.np_random.uniform(z_min, z_max))
        return goal.astype(np.float32)

    def _goal_rejection_reason(self, goal: np.ndarray) -> str | None:
        if self._is_outside_workspace(goal):
            return "outside workspace"

        if self.env_cfg.goal_collision_check and self.adapter is not None:
            overlaps_obstacle = self.adapter.position_overlaps_obstacle(
                goal,
                yaw_rad=0.0,
                clearance_m=self.env_cfg.goal_clearance_m,
            )
            if overlaps_obstacle:
                return "overlaps an obstacle according to AirSim collision probe"

        return None

    def _get_observation(self) -> np.ndarray:
        self._ensure_connected()
        depth_raw_m = self._clean_depth(self.adapter.get_depth_image())
        self.last_depth_raw_m = depth_raw_m.astype(np.float32)
        depth_m = self._resize_depth(depth_raw_m)
        # Missing/invalid depth is treated as far away so it does not look like
        # an artificial obstacle.
        self.last_depth_m = depth_m.astype(np.float32)

        # The paper extracts one closest-obstacle feature per grid cell. We
        # convert meters to proximity so larger values mean stronger obstacle presence.
        depth_feature_m = closest_depth_grid(depth_m, *self.depth_grid_shape)
        self.last_depth_feature_m = depth_feature_m.astype(np.float32)
        depth_proximity = 1.0 - np.clip(depth_feature_m / self.env_cfg.max_depth_meters, 0.0, 1.0)

        state_norm, state_raw, position = self._get_state_features()
        self.last_state_raw = state_raw.astype(np.float32)
        self.last_state_position = position.astype(np.float32)
        self.last_obstacle_points_xy = obstacle_points_from_depth_grid(
            depth_feature_m,
            position,
            self.last_yaw_rad,
            *self.depth_grid_shape,
            max_depth_m=self.env_cfg.max_depth_meters,
            horizontal_fov_rad=math.radians(self.env_cfg.depth_horizontal_fov_deg),
        )

        obs = np.concatenate([depth_proximity, state_norm]).astype(np.float32)
        obs = np.clip(obs, self.observation_space.low, self.observation_space.high)
        self.last_observation = obs
        return obs

    def _get_state_features(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pose = self.adapter.get_pose()
        velocity = self.adapter.get_velocity()
        position = pose.position
        self.last_yaw_rad = pose.yaw_rad
        goal_delta = self.goal_position - position
        d_xy = float(np.linalg.norm(goal_delta[:2]))
        d_z = float(position[2] - self.goal_position[2])
        goal_yaw = math.atan2(float(goal_delta[1]), float(goal_delta[0]))
        relative_yaw = wrap_to_pi(goal_yaw - pose.yaw_rad)
        v_xy, v_z, yaw_rate = map(float, velocity)

        # Keep raw state in real units for logging/explanations, while SAC sees
        # normalized features with bounded scales.
        d_xy_norm = np.clip(d_xy / max(self.initial_distance, 1e-6), 0.0, 1.0)
        d_z_norm = np.clip(d_z / max(self.env_cfg.state_z_norm_m, 1e-6), -1.0, 1.0)
        relative_yaw_norm = np.clip(relative_yaw / math.pi, -1.0, 1.0)
        v_xy_norm = np.clip(
            (v_xy - self.action_cfg.v_xy_min) / max(self.action_cfg.v_xy_max - self.action_cfg.v_xy_min, 1e-6),
            0.0,
            1.0,
        )
        v_z_norm = np.clip(v_z / max(self.action_cfg.v_z_max, 1e-6), -1.0, 1.0)
        yaw_rate_norm = np.clip(yaw_rate / max(math.radians(self.action_cfg.yaw_rate_max_deg), 1e-6), -1.0, 1.0)

        state_norm = np.array([d_xy_norm, d_z_norm, relative_yaw_norm, v_xy_norm, v_z_norm, yaw_rate_norm], dtype=np.float32)
        state_raw = np.array([d_xy, d_z, relative_yaw, v_xy, v_z, yaw_rate], dtype=np.float32)
        return state_norm, state_raw, position

    def _resize_depth(self, depth_m: np.ndarray) -> np.ndarray:
        target = (self.env_cfg.depth_image_width, self.env_cfg.depth_image_height)
        if depth_m.shape == (self.env_cfg.depth_image_height, self.env_cfg.depth_image_width):
            return depth_m
        try:
            import cv2

            return cv2.resize(depth_m, target, interpolation=cv2.INTER_AREA)
        except ImportError:
            y_idx = np.linspace(0, depth_m.shape[0] - 1, self.env_cfg.depth_image_height).astype(int)
            x_idx = np.linspace(0, depth_m.shape[1] - 1, self.env_cfg.depth_image_width).astype(int)
            return depth_m[np.ix_(y_idx, x_idx)]

    def _clean_depth(self, depth_m: np.ndarray) -> np.ndarray:
        depth_m = np.nan_to_num(depth_m, nan=self.env_cfg.max_depth_meters, posinf=self.env_cfg.max_depth_meters)
        return np.clip(depth_m, 0.0, self.env_cfg.max_depth_meters)

    def _is_goal_reached(self, position: np.ndarray) -> bool:
        return float(np.linalg.norm(position - self.goal_position)) < self.env_cfg.accept_radius

    def _is_crashed(self) -> bool:
        collided = self.adapter.has_collided()
        too_close = bool(np.nanmin(self.last_depth_m) < self.env_cfg.crash_distance)
        return collided or too_close

    def _is_outside_workspace(self, position: np.ndarray) -> bool:
        return (
            position[0] < self.env_cfg.workspace_x[0]
            or position[0] > self.env_cfg.workspace_x[1]
            or position[1] < self.env_cfg.workspace_y[0]
            or position[1] > self.env_cfg.workspace_y[1]
            or position[2] < self.env_cfg.workspace_z[0]
            or position[2] > self.env_cfg.workspace_z[1]
        )

    def _info(self) -> dict[str, Any]:
        return {
            # `episode` is reserved by SB3 Monitor for final episode statistics.
            # Using it here makes SB3 append an int to ep_info_buffer and crash.
            "episode_num": self.episode_count,
            "step": self.step_count,
            "goal_position": self.goal_position.copy(),
            "position": getattr(self, "last_state_position", self.start_position).copy(),
            "yaw_rad": self.last_yaw_rad,
            "state_raw": self.last_state_raw.copy(),
            "depth_feature_m": self.last_depth_feature_m.copy(),
            "obstacle_points_xy": self.last_obstacle_points_xy.copy(),
            "min_depth_m": float(np.nanmin(self.last_depth_m)) if self.last_depth_m is not None else None,
            "last_action": self.last_action.copy(),
            "reward_terms": self.last_reward_terms.to_dict() if self.last_reward_terms else None,
        }

    def _ensure_connected(self) -> None:
        if self.adapter is None:
            raise RuntimeError("AirSim connection is disabled. Create the environment with connect=True.")


def closest_depth_grid(depth_m: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Return the closest depth in each cell of the paper's image-feature grid."""

    features: list[float] = []
    row_splits = np.array_split(depth_m, rows, axis=0)
    for row in row_splits:
        col_splits = np.array_split(row, cols, axis=1)
        for cell in col_splits:
            features.append(float(np.nanmin(cell)))
    return np.asarray(features, dtype=np.float32)


def build_feature_names(rows: int = 5, cols: int = 5) -> list[str]:
    image_names = [f"Depth_{r + 1}{c + 1}" for r in range(rows) for c in range(cols)]
    state_names = [
        "XY distance",
        "Relative altitude",
        "Relative yaw",
        "XY velocity",
        "Z velocity",
        "Yaw rate",
    ]
    return image_names + state_names


def obstacle_points_from_depth_grid(
    depth_feature_m: np.ndarray,
    position: np.ndarray,
    yaw_rad: float,
    rows: int,
    cols: int,
    max_depth_m: float,
    horizontal_fov_rad: float,
) -> np.ndarray:
    """Project depth-grid obstacle returns into approximate world XY points."""

    expected_size = rows * cols
    depth = np.asarray(depth_feature_m, dtype=np.float32).reshape(-1)
    if depth.size < expected_size:
        depth = np.pad(depth, (0, expected_size - depth.size), constant_values=max_depth_m)
    else:
        depth = depth[:expected_size]

    origin = np.asarray(position, dtype=np.float32).reshape(-1)
    fov = max(float(horizontal_fov_rad), 1e-6)
    max_depth = float(max_depth_m)
    points: list[list[float]] = []
    for idx, distance_value in enumerate(depth):
        distance = float(distance_value)
        if not np.isfinite(distance) or distance <= 0.0 or distance >= max_depth:
            continue

        col = idx % cols
        bearing_offset = (((col + 0.5) / cols) - 0.5) * fov
        bearing = float(yaw_rad) + bearing_offset
        points.append(
            [
                float(origin[0]) + distance * math.cos(bearing),
                float(origin[1]) + distance * math.sin(bearing),
            ]
        )

    return np.asarray(points, dtype=np.float32).reshape(-1, 2)
