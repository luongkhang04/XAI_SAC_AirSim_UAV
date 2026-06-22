from __future__ import annotations

import multiprocessing as mp
import queue
from collections import deque
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

REWARD_WEIGHT_FIELDS = {
    "r_dist": "alpha_dist",
    "r_alt": "alpha_alt",
    "r_obs": "alpha_obs",
    "r_act": "alpha_act",
    "r_yaw": "alpha_yaw",
}
REWARD_TERM_SIGNS = {
    "r_dist": 1.0,
    "r_alt": -1.0,
    "r_obs": -1.0,
    "r_act": -1.0,
    "r_yaw": -1.0,
}
GOAL_TERM_KEYS = ("r_dist", "r_alt", "r_yaw")
SAFETY_CONTROL_TERM_KEYS = ("r_obs", "r_act")
TRAJECTORY_VIEW_PADDING_FRACTION = 0.08
TRAJECTORY_MIN_VIEW_SPAN_M = 5.0


class LiveTrainingPlotCallback(BaseCallback):
    """Send training telemetry to a separate PyQtGraph dashboard process."""

    def __init__(
        self,
        update_freq: int = 1,
        history: int = 800,
        queue_size: int = 2000,
        reward_config: Any | None = None,
    ) -> None:
        super().__init__()
        self.update_freq = max(1, update_freq)
        self.history = max(10, history)
        self.queue_size = max(100, queue_size)
        self.reward_weights = reward_weights_from_config(reward_config)
        self.ctx: mp.context.BaseContext | None = None
        self.queue: mp.Queue | None = None
        self.process: mp.Process | None = None

    def _on_training_start(self) -> None:
        self.ctx = mp.get_context("spawn")
        self.queue = self.ctx.Queue(maxsize=self.queue_size)
        self.process = self.ctx.Process(
            target=run_dashboard_process,
            args=(self.queue, self.history),
            name="xai-sac-pyqtgraph-dashboard",
            daemon=False,
        )
        self.process.start()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        if not infos or self.queue is None:
            return True

        done = bool(dones[0]) if dones is not None else False
        if self.num_timesteps % self.update_freq != 0 and not done:
            return True

        payload = make_plot_payload(
            step=int(self.num_timesteps),
            info=infos[0],
            reward=float(rewards[0]) if rewards is not None else 0.0,
            done=done,
            reward_weights=self.reward_weights,
        )
        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            # Plotting is observational only; never block SAC/AirSim stepping.
            pass
        return True

    def _on_training_end(self) -> None:
        self.close()

    def close(self) -> None:
        """Stop the dashboard process when SB3 exits or training is interrupted."""

        if self.queue is not None:
            try:
                self.queue.put_nowait({"type": "stop"})
            except queue.Full:
                pass
        if self.process is not None:
            self.process.join(timeout=2.0)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1.0)


def reward_weights_from_config(reward_config: Any | None) -> dict[str, float]:
    weights: dict[str, float] = {}
    for term_key, alpha_key in REWARD_WEIGHT_FIELDS.items():
        if reward_config is None:
            weights[term_key] = 1.0
        elif isinstance(reward_config, dict):
            weights[term_key] = float(reward_config.get(alpha_key, 1.0))
        else:
            weights[term_key] = float(getattr(reward_config, alpha_key, 1.0))
    return weights


def make_plot_payload(
    step: int,
    info: dict[str, Any],
    reward: float,
    done: bool,
    reward_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    reward_terms = info.get("reward_terms") or {}
    numeric_reward_terms = {
        key: float(value)
        for key, value in reward_terms.items()
        if isinstance(value, (int, float)) and np.isfinite(float(value))
    }
    weights = reward_weights or reward_weights_from_config(None)
    weighted_reward_terms = {
        key: REWARD_TERM_SIGNS[key] * weights.get(key, 1.0) * numeric_reward_terms[key]
        for key in REWARD_WEIGHT_FIELDS
        if key in numeric_reward_terms
    }

    return {
        "type": "sample",
        "step": step,
        "reward": reward,
        "done": done,
        "episode_num": int(info.get("episode_num", 0)),
        "position": _float_list(info.get("position"), 3),
        "goal_position": _float_list(info.get("goal_position"), 3),
        "obstacle_points_xy": _float_points(info.get("obstacle_points_xy"), 2),
        "reward_terms": numeric_reward_terms,
        "weighted_reward_terms": weighted_reward_terms,
    }


def _float_list(value: Any, length: int) -> list[float]:
    arr = np.asarray(value if value is not None else np.full(length, np.nan), dtype=np.float32).reshape(-1)
    if arr.size < length:
        arr = np.pad(arr, (0, length - arr.size), constant_values=np.nan)
    return [float(x) for x in arr[:length]]


def _float_points(value: Any, dims: int) -> list[list[float]]:
    if value is None:
        return []

    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return []
    if arr.size == 0:
        return []
    if arr.ndim == 0:
        return []

    if arr.ndim == 1:
        if arr.size % dims != 0:
            return []
        arr = arr.reshape(-1, dims)
    else:
        arr = arr.reshape(-1, arr.shape[-1])

    if arr.shape[1] < dims:
        arr = np.pad(arr, ((0, 0), (0, dims - arr.shape[1])), constant_values=np.nan)
    else:
        arr = arr[:, :dims]

    return [[float(value) for value in row] for row in arr if np.all(np.isfinite(row))]


def run_dashboard_process(data_queue: mp.Queue, history: int) -> None:
    """Qt entry point. Kept top-level so Windows multiprocessing can spawn it."""

    try:
        from PyQt5 import QtCore, QtWidgets
        import pyqtgraph as pg
    except ImportError as exc:
        raise RuntimeError(
            "Install PyQtGraph plotting dependencies: "
            "python -m pip install PyQt5 pyqtgraph"
        ) from exc

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pg.setConfigOptions(antialias=True, background="w", foreground="k")
    dashboard = _Dashboard(data_queue=data_queue, history=history, pg=pg, qt_core=QtCore)
    dashboard.show()
    app.exec_()


class _Dashboard:
    def __init__(self, data_queue: mp.Queue, history: int, pg: Any, qt_core: Any) -> None:
        self.queue = data_queue
        self.history = history
        self.pg = pg
        self.qt_core = qt_core

        self.steps: deque[int] = deque(maxlen=history)
        self.rewards: deque[float] = deque(maxlen=history)
        self.returns: deque[float] = deque(maxlen=history)
        self.weighted_reward_terms: deque[dict[str, float]] = deque(maxlen=history)
        self.traj_x: list[float] = []
        self.traj_y: list[float] = []
        self.start_xy: tuple[float, float] | None = None
        self.goal_xy: tuple[float, float] | None = None
        self.obstacle_x: deque[float] = deque(maxlen=max(25, history * 25))
        self.obstacle_y: deque[float] = deque(maxlen=max(25, history * 25))
        self.current_return = 0.0
        self.last_episode_num: int | None = None

        self.win = pg.GraphicsLayoutWidget(title="XAI SAC AirSim Training")
        self.win.resize(1200, 800)
        self._build_plots()

        self.timer = qt_core.QTimer()
        self.timer.timeout.connect(self._drain_queue)
        self.timer.start(33)

    def show(self) -> None:
        self.win.show()

    def _build_plots(self) -> None:
        self.reward_plot = self.win.addPlot(row=0, col=0, title="Reward")
        self._finish_plot(self.reward_plot, legend=True, left_label="reward", bottom_label="step")
        self.reward_curve = self.reward_plot.plot(pen=self.pg.mkPen("#1f77b4", width=2), name="step reward")
        self.return_curve = self.reward_plot.plot(pen=self.pg.mkPen("#ff7f0e", width=2), name="episode return")

        self.goal_terms_plot = self.win.addPlot(row=0, col=1, title="Weighted Distance / Altitude / Yaw Terms")
        self._finish_plot(self.goal_terms_plot, legend=True, left_label="weighted term", bottom_label="step")
        self.goal_term_curves = {
            "r_dist": self.goal_terms_plot.plot(
                pen=self.pg.mkPen("#2ca02c", width=2),
                name="alpha_dist * r_dist",
            ),
            "r_alt": self.goal_terms_plot.plot(
                pen=self.pg.mkPen("#d62728", width=2),
                name="-alpha_alt * r_alt",
            ),
            "r_yaw": self.goal_terms_plot.plot(
                pen=self.pg.mkPen("#9467bd", width=2),
                name="-alpha_yaw * r_yaw",
            ),
        }

        self.safety_control_terms_plot = self.win.addPlot(row=1, col=0, title="Weighted Obstacle / Action Terms")
        self._finish_plot(self.safety_control_terms_plot, legend=True, left_label="weighted term", bottom_label="step")
        self.safety_control_term_curves = {
            "r_obs": self.safety_control_terms_plot.plot(
                pen=self.pg.mkPen("#8c564b", width=2),
                name="-alpha_obs * r_obs",
            ),
            "r_act": self.safety_control_terms_plot.plot(
                pen=self.pg.mkPen("#e377c2", width=2),
                name="-alpha_act * r_act",
            ),
        }

        self.traj_plot = self.win.addPlot(row=1, col=1, title="XY Trajectory")
        self._finish_plot(self.traj_plot, legend=True, left_label="y m", bottom_label="x m")
        self.obstacle_item = self.pg.ScatterPlotItem(
            size=5,
            brush=self.pg.mkBrush(80, 80, 80, 80),
            pen=None,
            name="sensed obstacles",
        )
        self.traj_curve = self.traj_plot.plot(pen=self.pg.mkPen("#1f77b4", width=2), name="trajectory")
        self.current_item = self.pg.ScatterPlotItem(size=9, brush=self.pg.mkBrush("#d62728"), name="current")
        self.start_item = self.pg.ScatterPlotItem(size=10, brush=self.pg.mkBrush("#2ca02c"), name="start")
        self.goal_item = self.pg.ScatterPlotItem(
            size=12,
            symbol="x",
            pen=self.pg.mkPen("#9467bd", width=3),
            name="goal",
        )
        self.traj_plot.addItem(self.obstacle_item)
        self.traj_plot.addItem(self.current_item)
        self.traj_plot.addItem(self.start_item)
        self.traj_plot.addItem(self.goal_item)
        self.traj_plot.setAspectLocked(False)

    def _finish_plot(
        self,
        plot: Any,
        legend: bool = False,
        left_label: str | None = None,
        bottom_label: str | None = None,
    ) -> None:
        plot.showGrid(x=True, y=True, alpha=0.25)
        if left_label:
            plot.setLabel("left", left_label)
        if bottom_label:
            plot.setLabel("bottom", bottom_label)
        if legend:
            plot.addLegend(offset=(10, 10))

    def _drain_queue(self) -> None:
        changed = False
        while True:
            try:
                message = self.queue.get_nowait()
            except queue.Empty:
                break
            if message.get("type") == "stop":
                self.win.close()
                return
            self._record(message)
            changed = True
        if changed:
            self._update_plots()

    def _record(self, sample: dict[str, Any]) -> None:
        episode_num = int(sample["episode_num"])
        if self.last_episode_num is None or episode_num != self.last_episode_num:
            self.traj_x.clear()
            self.traj_y.clear()
            self.current_return = 0.0
            self.start_xy = None
            self.goal_xy = None
            self.obstacle_x.clear()
            self.obstacle_y.clear()
            self.last_episode_num = episode_num

        position = sample["position"]
        goal = sample["goal_position"]
        if np.isfinite(position[0]) and np.isfinite(position[1]):
            self.traj_x.append(float(position[0]))
            self.traj_y.append(float(position[1]))
            if self.start_xy is None:
                self.start_xy = (float(position[0]), float(position[1]))
        if np.isfinite(goal[0]) and np.isfinite(goal[1]):
            self.goal_xy = (float(goal[0]), float(goal[1]))
        for obstacle in sample.get("obstacle_points_xy", []):
            if len(obstacle) >= 2 and np.isfinite(obstacle[0]) and np.isfinite(obstacle[1]):
                self.obstacle_x.append(float(obstacle[0]))
                self.obstacle_y.append(float(obstacle[1]))

        reward = float(sample["reward"])
        self.current_return += reward
        self.steps.append(int(sample["step"]))
        self.rewards.append(reward)
        self.returns.append(self.current_return)
        self.weighted_reward_terms.append(sample["weighted_reward_terms"])

        if sample["done"]:
            self.current_return = 0.0

    def _update_plots(self) -> None:
        if not self.steps:
            return

        x = np.asarray(self.steps, dtype=np.float32)

        self.reward_curve.setData(x, np.asarray(self.rewards, dtype=np.float32))
        self.return_curve.setData(x, np.asarray(self.returns, dtype=np.float32))

        self._update_term_curves(self.goal_term_curves, GOAL_TERM_KEYS, x)
        self._update_term_curves(self.safety_control_term_curves, SAFETY_CONTROL_TERM_KEYS, x)

        self.traj_curve.setData(self.traj_x, self.traj_y)
        self.obstacle_item.setData(list(self.obstacle_x), list(self.obstacle_y))
        if self.traj_x and self.traj_y:
            self.current_item.setData([self.traj_x[-1]], [self.traj_y[-1]])
        if self.start_xy is not None:
            self.start_item.setData([self.start_xy[0]], [self.start_xy[1]])
        if self.goal_xy is not None:
            self.goal_item.setData([self.goal_xy[0]], [self.goal_xy[1]])
        self._update_trajectory_view()

    def _update_trajectory_view(self) -> None:
        x_values = list(self.traj_x)
        y_values = list(self.traj_y)
        if self.start_xy is not None:
            x_values.append(self.start_xy[0])
            y_values.append(self.start_xy[1])
        if self.goal_xy is not None:
            x_values.append(self.goal_xy[0])
            y_values.append(self.goal_xy[1])
        x_values.extend(self.obstacle_x)
        y_values.extend(self.obstacle_y)

        x_range = padded_axis_range(x_values)
        y_range = padded_axis_range(y_values)
        if x_range is None or y_range is None:
            return
        self.traj_plot.setRange(xRange=x_range, yRange=y_range, padding=0.0)

    def _update_term_curves(
        self,
        curves: dict[str, Any],
        term_keys: tuple[str, ...],
        x: np.ndarray,
    ) -> None:
        for key in term_keys:
            y = np.asarray(
                [terms.get(key, np.nan) for terms in self.weighted_reward_terms],
                dtype=np.float32,
            )
            curves[key].setData(x, y)


def padded_axis_range(values: list[float]) -> tuple[float, float] | None:
    finite_values = [float(value) for value in values if np.isfinite(value)]
    if not finite_values:
        return None

    low = min(finite_values)
    high = max(finite_values)
    center = 0.5 * (low + high)
    span = max(high - low, TRAJECTORY_MIN_VIEW_SPAN_M)
    half_span = 0.5 * span * (1.0 + 2.0 * TRAJECTORY_VIEW_PADDING_FRACTION)
    return center - half_span, center + half_span
