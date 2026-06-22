from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import threading
from typing import Any

import numpy as np

from .config import ExplainConfig
from .explain import ActionExplanation, MovingWindowIntegratedGradients


STATE_FEATURE_COUNT = 6


class LiveExplanationClient:
    """Send live explanation samples to a separate Qt dashboard process."""

    def __init__(
        self,
        model_path: str,
        device: str,
        explain_config: ExplainConfig,
        feature_names: list[str],
        grid_shape: tuple[int, int],
        max_depth_m: float,
        queue_size: int = 3,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.explain_config = explain_config
        self.feature_names = feature_names
        self.grid_shape = grid_shape
        self.max_depth_m = max_depth_m
        self.queue_size = max(1, queue_size)
        self.ctx: mp.context.BaseContext | None = None
        self.queue: mp.Queue | None = None
        self.process: mp.Process | None = None

    def start(self) -> None:
        self.ctx = mp.get_context("spawn")
        self.queue = self.ctx.Queue(maxsize=self.queue_size)
        self.process = self.ctx.Process(
            target=run_explanation_dashboard_process,
            args=(
                self.queue,
                self.model_path,
                self.device,
                self.explain_config,
                self.feature_names,
                self.grid_shape,
                self.max_depth_m,
            ),
            name="xai-sac-live-explanation-dashboard",
            daemon=False,
        )
        self.process.start()

    def send(self, sample: dict[str, Any]) -> None:
        if self.queue is None or self.process is None or not self.process.is_alive():
            return
        _put_latest(self.queue, sample)

    def close(self) -> None:
        if self.queue is not None:
            _put_latest(self.queue, {"type": "stop"})
        if self.process is not None:
            self.process.join(timeout=2.0)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1.0)


def make_explanation_sample(
    *,
    step: int,
    observation: np.ndarray,
    action: np.ndarray,
    depth_image: np.ndarray | None,
    control_hz: float,
) -> dict[str, Any]:
    return {
        "type": "sample",
        "step": int(step),
        "observation": np.asarray(observation, dtype=np.float32).copy(),
        "action": np.asarray(action, dtype=np.float32).copy(),
        "depth_image": None if depth_image is None else np.asarray(depth_image, dtype=np.float32),
        "control_hz": float(control_hz) if np.isfinite(control_hz) else 0.0,
    }


def run_explanation_dashboard_process(
    sample_queue: mp.Queue,
    model_path: str,
    device: str,
    explain_config: ExplainConfig,
    feature_names: list[str],
    grid_shape: tuple[int, int],
    max_depth_m: float,
) -> None:
    """Qt entry point. Kept top-level so Windows multiprocessing can spawn it."""

    try:
        from PyQt5 import QtCore, QtWidgets
        import pyqtgraph as pg
    except ImportError as exc:
        raise RuntimeError(
            "Install PyQtGraph plotting dependencies: "
            "python -m pip install PyQt5 pyqtgraph"
        ) from exc

    worker_input_queue: queue_module.Queue = queue_module.Queue(maxsize=2)
    result_queue: queue_module.Queue = queue_module.Queue(maxsize=1)
    worker = threading.Thread(
        target=_explanation_worker,
        args=(worker_input_queue, result_queue, model_path, device, explain_config, feature_names, grid_shape),
        name="xai-sac-explanation-worker",
        daemon=True,
    )
    worker.start()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pg.setConfigOptions(antialias=True, background="w", foreground="k", imageAxisOrder="row-major")
    dashboard = _ExplanationDashboard(
        sample_queue=sample_queue,
        worker_input_queue=worker_input_queue,
        result_queue=result_queue,
        feature_names=feature_names,
        grid_shape=grid_shape,
        max_depth_m=max_depth_m,
        pg=pg,
        qt_core=QtCore,
        qt_widgets=QtWidgets,
    )
    dashboard.show()
    app.exec_()

    _put_latest(worker_input_queue, {"type": "stop"})
    worker.join(timeout=2.0)


def _explanation_worker(
    input_queue: queue_module.Queue,
    result_queue: queue_module.Queue,
    model_path: str,
    device: str,
    explain_config: ExplainConfig,
    feature_names: list[str],
    grid_shape: tuple[int, int],
) -> None:
    try:
        from stable_baselines3 import SAC

        model = SAC.load(model_path, device=device)
        xai = MovingWindowIntegratedGradients(model, explain_config, feature_names, grid_shape)
    except Exception as exc:
        _put_latest(result_queue, {"type": "error", "text": f"Explanation worker error: {exc}"})
        return

    window_id = 0
    while True:
        try:
            sample = input_queue.get(timeout=0.1)
        except queue_module.Empty:
            continue

        if sample.get("type") == "stop":
            return
        if sample.get("type") != "sample":
            continue

        try:
            explanations = xai.add(
                sample["observation"],
                sample["action"],
                object_labels_by_cell=None,
                depth_image=sample.get("depth_image"),
            )
            if explanations:
                payload = make_explanation_dashboard_payload(
                    step=int(sample.get("step", 0)),
                    window_id=window_id,
                    explanations=explanations,
                    depth_image=sample.get("depth_image"),
                    feature_names=feature_names,
                    grid_shape=grid_shape,
                )
                _put_latest(result_queue, payload)
                window_id += 1
        except Exception as exc:
            _put_latest(result_queue, {"type": "error", "text": f"Explanation update error: {exc}"})


def make_explanation_dashboard_payload(
    *,
    step: int,
    window_id: int,
    explanations: list[ActionExplanation],
    depth_image: np.ndarray | None,
    feature_names: list[str],
    grid_shape: tuple[int, int],
) -> dict[str, Any]:
    rows, cols = grid_shape
    depth_feature_count = rows * cols
    feature_count = max(len(feature_names), depth_feature_count + STATE_FEATURE_COUNT)
    scores = aggregate_explanation_scores(explanations, feature_count)

    state_scores = scores[depth_feature_count : depth_feature_count + STATE_FEATURE_COUNT]
    if state_scores.size < STATE_FEATURE_COUNT:
        state_scores = np.pad(state_scores, (0, STATE_FEATURE_COUNT - state_scores.size), constant_values=0.0)

    state_names = list(feature_names[depth_feature_count : depth_feature_count + STATE_FEATURE_COUNT])
    while len(state_names) < STATE_FEATURE_COUNT:
        state_names.append(f"State {len(state_names) + 1}")

    return {
        "type": "explanation",
        "step": int(step),
        "window_id": int(window_id),
        "text": "\n".join(explanation.text for explanation in explanations),
        "depth_scores": scores[:depth_feature_count].astype(np.float32),
        "state_scores": state_scores[:STATE_FEATURE_COUNT].astype(np.float32),
        "state_names": state_names[:STATE_FEATURE_COUNT],
        "depth_image": None if depth_image is None else np.asarray(depth_image, dtype=np.float32),
    }


def aggregate_explanation_scores(explanations: list[ActionExplanation], feature_count: int) -> np.ndarray:
    if not explanations:
        return np.zeros(feature_count, dtype=np.float32)

    attribution_rows: list[np.ndarray] = []
    for explanation in explanations:
        attrs = np.asarray(explanation.attributions, dtype=np.float32).reshape(-1)
        if attrs.size < feature_count:
            attrs = np.pad(attrs, (0, feature_count - attrs.size), constant_values=0.0)
        else:
            attrs = attrs[:feature_count]
        attribution_rows.append(attrs)

    matrix = np.stack(attribution_rows, axis=0)
    strongest = np.argmax(np.abs(matrix), axis=0)
    return matrix[strongest, np.arange(feature_count)].astype(np.float32)


def compose_depth_heat_overlay(
    depth_m: np.ndarray | None,
    depth_scores: np.ndarray,
    grid_shape: tuple[int, int],
    max_depth_m: float,
) -> np.ndarray:
    if depth_m is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)

    max_depth = max(float(max_depth_m), 1e-6)
    depth = np.nan_to_num(depth, nan=max_depth, posinf=max_depth, neginf=0.0)
    depth = np.clip(depth, 0.0, max_depth)
    base = 1.0 - depth / max_depth
    base_rgb = np.repeat(base[..., None], 3, axis=2)

    score_image = depth_score_grid_to_image(depth.shape, depth_scores, grid_shape)
    magnitude = np.abs(score_image)
    max_score = float(np.max(magnitude)) if magnitude.size else 0.0
    if max_score <= 1e-9:
        return np.clip(base_rgb * 255.0, 0, 255).astype(np.uint8)

    heat = np.clip(magnitude / max_score, 0.0, 1.0)
    heat_rgb = np.stack(
        [
            np.ones_like(heat),
            0.16 + 0.74 * heat,
            np.zeros_like(heat),
        ],
        axis=2,
    )
    alpha = (0.65 * heat)[..., None]
    composite = base_rgb * (1.0 - alpha) + heat_rgb * alpha
    return np.clip(composite * 255.0, 0, 255).astype(np.uint8)


def depth_score_grid_to_image(
    depth_shape: tuple[int, int],
    depth_scores: np.ndarray,
    grid_shape: tuple[int, int],
) -> np.ndarray:
    height, width = depth_shape
    rows, cols = grid_shape
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    expected = rows * cols

    scores = np.asarray(depth_scores, dtype=np.float32).reshape(-1)
    if scores.size < expected:
        scores = np.pad(scores, (0, expected - scores.size), constant_values=0.0)
    else:
        scores = scores[:expected]
    grid = scores.reshape(rows, cols)

    y_idx = np.minimum((np.arange(height) * rows) // max(height, 1), rows - 1)
    x_idx = np.minimum((np.arange(width) * cols) // max(width, 1), cols - 1)
    return grid[y_idx[:, None], x_idx[None, :]]


class _ExplanationDashboard:
    def __init__(
        self,
        sample_queue: mp.Queue,
        worker_input_queue: queue_module.Queue,
        result_queue: queue_module.Queue,
        feature_names: list[str],
        grid_shape: tuple[int, int],
        max_depth_m: float,
        pg: Any,
        qt_core: Any,
        qt_widgets: Any,
    ) -> None:
        self.sample_queue = sample_queue
        self.worker_input_queue = worker_input_queue
        self.result_queue = result_queue
        self.feature_names = feature_names
        self.grid_shape = grid_shape
        self.max_depth_m = max_depth_m
        self.pg = pg
        self.qt_core = qt_core
        self.qt_widgets = qt_widgets

        self.latest_step = 0
        self.latest_window_id = -1
        self.control_hz = 0.0
        self.latest_depth: np.ndarray | None = None
        self.depth_scores = np.zeros(grid_shape[0] * grid_shape[1], dtype=np.float32)
        self.state_scores = np.zeros(STATE_FEATURE_COUNT, dtype=np.float32)
        self.state_names = self._state_names()
        self.state_bar_items: list[Any] = []

        self.widget = qt_widgets.QWidget()
        self.widget.setWindowTitle("XAI SAC AirSim Live Explanation")
        self.widget.resize(1280, 860)
        self._build_ui()

        self.timer = qt_core.QTimer()
        self.timer.timeout.connect(self._drain_queues)
        self.timer.start(33)

    def show(self) -> None:
        self.widget.show()

    def _build_ui(self) -> None:
        layout = self.qt_widgets.QGridLayout(self.widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.status_label = self.qt_widgets.QLabel()
        self.status_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.status_label, 0, 0, 1, 2)

        self.state_plot = self.pg.PlotWidget(title="UAV State Scores")
        self.state_plot.showGrid(x=True, y=True, alpha=0.25)
        self.state_plot.setLabel("left", "score")
        self.state_plot.setXRange(-0.6, STATE_FEATURE_COUNT - 0.4, padding=0.0)
        self.state_plot.getAxis("bottom").setTicks([[(idx, name) for idx, name in enumerate(self.state_names)]])
        self.state_plot.addItem(self.pg.InfiniteLine(pos=0.0, angle=0, pen=self.pg.mkPen("#666666", width=1)))
        layout.addWidget(self.state_plot, 1, 0)

        self.depth_plot = self.pg.PlotWidget(title="Depth Camera + 5 x 5 Depth-State Heat Map")
        self.depth_plot.setAspectLocked(True)
        self.depth_plot.getViewBox().invertY(True)
        self.depth_plot.hideAxis("left")
        self.depth_plot.hideAxis("bottom")
        self.depth_image_item = self.pg.ImageItem()
        self.depth_plot.addItem(self.depth_image_item)
        layout.addWidget(self.depth_plot, 1, 1)

        self.explanation_box = self.qt_widgets.QTextEdit()
        self.explanation_box.setReadOnly(True)
        self.explanation_box.setMinimumHeight(130)
        self.explanation_box.setPlainText("Waiting for the first meaningful explanation window.")
        layout.addWidget(self.explanation_box, 2, 0, 1, 2)

        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 2)
        layout.setRowStretch(1, 1)
        self._update_status()
        self._update_state_plot()
        self._update_depth_image()

    def _drain_queues(self) -> None:
        depth_changed = False
        score_changed = False

        while True:
            try:
                message = self.sample_queue.get_nowait()
            except queue_module.Empty:
                break

            if message.get("type") == "stop":
                _put_latest(self.worker_input_queue, {"type": "stop"})
                self.widget.close()
                return
            if message.get("type") != "sample":
                continue

            self.latest_step = int(message.get("step", self.latest_step))
            self.control_hz = float(message.get("control_hz", self.control_hz))
            if message.get("depth_image") is not None:
                self.latest_depth = np.asarray(message["depth_image"], dtype=np.float32)
                depth_changed = True
            _put_latest(self.worker_input_queue, message)

        while True:
            try:
                result = self.result_queue.get_nowait()
            except queue_module.Empty:
                break

            if result.get("type") == "error":
                self.explanation_box.setPlainText(str(result.get("text", "Explanation worker error.")))
                continue
            if result.get("type") != "explanation":
                continue

            self.latest_step = int(result.get("step", self.latest_step))
            self.latest_window_id = int(result.get("window_id", self.latest_window_id))
            self.depth_scores = np.asarray(result.get("depth_scores", self.depth_scores), dtype=np.float32)
            self.state_scores = np.asarray(result.get("state_scores", self.state_scores), dtype=np.float32)
            self.state_names = list(result.get("state_names", self.state_names))[:STATE_FEATURE_COUNT]
            if result.get("depth_image") is not None:
                self.latest_depth = np.asarray(result["depth_image"], dtype=np.float32)
                depth_changed = True
            self.explanation_box.setPlainText(str(result.get("text", "")))
            score_changed = True

        self._update_status()
        if score_changed:
            self._update_state_plot()
        if depth_changed or score_changed:
            self._update_depth_image()

    def _update_status(self) -> None:
        hz_text = f"{self.control_hz:.1f} Hz" if self.control_hz > 0.0 else "-- Hz"
        window_text = "--" if self.latest_window_id < 0 else str(self.latest_window_id)
        self.status_label.setText(
            f"Control frequency: {hz_text}   |   Step: {self.latest_step}   |   Explanation window: {window_text}"
        )

    def _update_state_plot(self) -> None:
        for item in self.state_bar_items:
            self.state_plot.removeItem(item)
        self.state_bar_items.clear()

        scores = np.asarray(self.state_scores, dtype=np.float32).reshape(-1)
        if scores.size < STATE_FEATURE_COUNT:
            scores = np.pad(scores, (0, STATE_FEATURE_COUNT - scores.size), constant_values=0.0)
        scores = scores[:STATE_FEATURE_COUNT]

        for idx, score in enumerate(scores):
            brush = self.pg.mkBrush("#2ca02c" if score >= 0.0 else "#d62728")
            item = self.pg.BarGraphItem(x=[idx], height=[float(score)], width=0.65, brush=brush, pen=None)
            self.state_plot.addItem(item)
            self.state_bar_items.append(item)

        max_abs = max(float(np.max(np.abs(scores))) if scores.size else 0.0, 1e-6)
        self.state_plot.setYRange(-max_abs * 1.15, max_abs * 1.15, padding=0.0)

    def _update_depth_image(self) -> None:
        image = compose_depth_heat_overlay(
            self.latest_depth,
            self.depth_scores,
            self.grid_shape,
            self.max_depth_m,
        )
        self.depth_image_item.setImage(image, autoLevels=False)
        height, width = image.shape[:2]
        self.depth_image_item.setRect(self.qt_core.QRectF(0.0, 0.0, float(width), float(height)))
        self.depth_plot.setRange(xRange=(0.0, float(width)), yRange=(0.0, float(height)), padding=0.0)

    def _state_names(self) -> list[str]:
        rows, cols = self.grid_shape
        names = list(self.feature_names[rows * cols : rows * cols + STATE_FEATURE_COUNT])
        while len(names) < STATE_FEATURE_COUNT:
            names.append(f"State {len(names) + 1}")
        return names[:STATE_FEATURE_COUNT]


def _put_latest(data_queue: Any, message: dict[str, Any]) -> None:
    try:
        data_queue.put_nowait(message)
        return
    except queue_module.Full:
        pass
    except (OSError, ValueError):
        return

    try:
        data_queue.get_nowait()
    except queue_module.Empty:
        pass
    except (OSError, ValueError):
        return

    try:
        data_queue.put_nowait(message)
    except (queue_module.Full, OSError, ValueError):
        pass
