from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch as th

from .config import ExplainConfig


ACTION_NAMES = ["forward velocity", "vertical velocity", "yaw rate"]


@dataclass
class FeatureContribution:
    index: int
    name: str
    attribution: float
    score: float
    value: float
    kind: str
    cell: tuple[int, int] | None = None
    object_label: str | None = None


@dataclass
class ActionExplanation:
    action_index: int
    action_name: str
    command: str
    delta: float
    intensity: str
    direction: str
    text: str
    top_features: list[FeatureContribution]
    attributions: list[float]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for item in payload["top_features"]:
            if item["cell"] is not None:
                item["cell"] = list(item["cell"])
        return payload


@dataclass
class WindowSample:
    observation: np.ndarray
    action: np.ndarray
    object_labels_by_cell: dict[tuple[int, int], list[str]] | None = None
    depth_image: np.ndarray | None = None


class IntegratedGradientsExplainer:
    def __init__(self, model: Any, steps: int = 32, baseline: str = "zero") -> None:
        self.model = model
        self.steps = steps
        self.baseline = baseline

    def attribute(self, observation: np.ndarray, action_index: int) -> np.ndarray:
        """Attribute one SAC actor output to the 31 observation features."""

        policy = self.model.policy
        device = policy.device
        x = th.as_tensor(observation[None], dtype=th.float32, device=device)
        baseline = self._baseline_like(x)
        total_grad = th.zeros_like(x)

        # Approximate the integrated-gradient path integral from baseline to input.
        for alpha in th.linspace(0.0, 1.0, self.steps + 1, device=device)[1:]:
            interpolated = (baseline + alpha * (x - baseline)).detach()
            interpolated.requires_grad_(True)
            output = self._actor_output(interpolated, action_index)
            grad = th.autograd.grad(output.sum(), interpolated, retain_graph=False, create_graph=False)[0]
            total_grad += grad.detach()

        integrated = (x - baseline) * total_grad / float(self.steps)
        return integrated.detach().cpu().numpy()[0]

    def _baseline_like(self, x: th.Tensor) -> th.Tensor:
        if self.baseline == "zero":
            return th.zeros_like(x)
        if self.baseline == "mean":
            return th.full_like(x, float(x.mean().detach().cpu()))
        raise ValueError(f"Unsupported integrated-gradients baseline: {self.baseline}")

    def _actor_output(self, obs: th.Tensor, action_index: int) -> th.Tensor:
        actor = self.model.policy.actor
        # SB3 SAC actor returns normalized deterministic commands before the
        # environment rescales them to the action space.
        action = actor(obs, deterministic=True)
        if isinstance(action, tuple):
            action = action[0]
        return action[:, action_index]


class MovingWindowIntegratedGradients:
    def __init__(self, model: Any, config: ExplainConfig, feature_names: list[str], grid_shape: tuple[int, int] = (5, 5)) -> None:
        self.config = config
        self.feature_names = feature_names
        self.grid_shape = grid_shape
        self.integrated_gradients = IntegratedGradientsExplainer(
            model=model,
            steps=config.integrated_gradient_steps,
            baseline=config.baseline,
        )
        self.samples: deque[WindowSample] = deque(maxlen=config.window_size)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        object_labels_by_cell: dict[tuple[int, int], list[str]] | None = None,
        depth_image: np.ndarray | None = None,
    ) -> list[ActionExplanation]:
        self.samples.append(
            WindowSample(
                observation=np.asarray(observation, dtype=np.float32).copy(),
                action=np.asarray(action, dtype=np.float32).copy(),
                object_labels_by_cell=object_labels_by_cell,
                depth_image=None if depth_image is None else depth_image.copy(),
            )
        )
        if len(self.samples) < self.config.window_size:
            return []
        return self.explain_current_window()

    def explain_current_window(self) -> list[ActionExplanation]:
        observations = np.stack([sample.observation for sample in self.samples], axis=0)
        actions = np.stack([sample.action for sample in self.samples], axis=0)
        mean_obs = observations.mean(axis=0)
        object_labels = self.samples[-1].object_labels_by_cell or {}

        explanations: list[ActionExplanation] = []
        for action_index in range(actions.shape[1]):
            # The paper explains meaningful maneuvers, not every frame. If the
            # window has no consistent action change, skip the explanation.
            classification = self._classify_action(action_index, actions[:, action_index])
            if classification is None:
                continue

            # Average IG across the 5-step window to reduce single-frame noise.
            attrs = np.stack(
                [self.integrated_gradients.attribute(obs, action_index) for obs in observations],
                axis=0,
            ).mean(axis=0)
            top_features = self._top_features(attrs, mean_obs, classification["delta"], object_labels)
            explanation = self._make_explanation(action_index, classification, top_features, attrs)
            explanations.append(explanation)

        return explanations

    def latest_depth_image(self) -> np.ndarray | None:
        return self.samples[-1].depth_image if self.samples else None

    def _classify_action(self, action_index: int, values: np.ndarray) -> dict[str, float | str] | None:
        delta = float(values[-1] - values[0])
        if action_index == 0:
            threshold = self.config.velocity_delta_threshold
            rapid = self.config.velocity_rapid_delta
            direction = "increase" if delta > 0 else "decrease"
            command = f"Velocity change: {direction}"
        elif action_index == 1:
            threshold = self.config.vertical_delta_threshold
            rapid = self.config.vertical_rapid_delta
            direction = "climb up" if delta > 0 else "descend"
            command = f"Altitude change: {direction}"
        else:
            threshold = self.config.yaw_delta_threshold_rad
            rapid = self.config.yaw_rapid_delta_rad
            direction = "turn right" if delta > 0 else "turn left"
            command = f"Yaw change: {direction}"

        if abs(delta) < threshold:
            return None

        diffs = np.diff(values)
        if diffs.size and np.mean(np.sign(diffs + 1e-12) == np.sign(delta)) < 0.6:
            return None

        intensity = "rapid" if abs(delta) >= rapid else "gradual"
        return {"delta": delta, "direction": direction, "intensity": intensity, "command": command}

    def _top_features(
        self,
        attrs: np.ndarray,
        mean_obs: np.ndarray,
        delta: float,
        object_labels_by_cell: dict[tuple[int, int], list[str]],
    ) -> list[FeatureContribution]:
        # For increases, positive attributions explain the increase; for
        # decreases, negative attributions are the relevant evidence.
        signed_scores = attrs if delta >= 0 else -attrs
        ranked = np.argsort(-signed_scores)
        top: list[FeatureContribution] = []
        for idx in ranked:
            score = float(signed_scores[idx])
            if score <= 0 and top:
                break
            contribution = self._feature_contribution(
                idx=int(idx),
                attribution=float(attrs[idx]),
                score=score,
                value=float(mean_obs[idx]),
                object_labels_by_cell=object_labels_by_cell,
            )
            top.append(contribution)
            if len(top) >= self.config.top_k_features:
                break

        if not top:
            for idx in np.argsort(-np.abs(attrs))[: self.config.top_k_features]:
                top.append(
                    self._feature_contribution(
                        idx=int(idx),
                        attribution=float(attrs[idx]),
                        score=float(abs(attrs[idx])),
                        value=float(mean_obs[idx]),
                        object_labels_by_cell=object_labels_by_cell,
                    )
                )
        return top

    def _feature_contribution(
        self,
        idx: int,
        attribution: float,
        score: float,
        value: float,
        object_labels_by_cell: dict[tuple[int, int], list[str]],
    ) -> FeatureContribution:
        rows, cols = self.grid_shape
        if idx < rows * cols:
            row = idx // cols
            col = idx % cols
            # Depth features explain obstacle locations directly. YOLO labels
            # are intentionally ignored so text is tied to the 5 x 5 depth grid.
            label = "obstacle" if value > self.config.min_depth_feature_value else None
            return FeatureContribution(
                index=idx,
                name=self.feature_names[idx],
                attribution=attribution,
                score=score,
                value=value,
                kind="image",
                cell=(row, col),
                object_label=label,
            )

        return FeatureContribution(
            index=idx,
            name=self.feature_names[idx],
            attribution=attribution,
            score=score,
            value=value,
            kind="state",
        )

    def _make_explanation(
        self,
        action_index: int,
        classification: dict[str, float | str],
        top_features: list[FeatureContribution],
        attrs: np.ndarray,
    ) -> ActionExplanation:
        obstacle_cells = sorted({f.cell for f in top_features if f.kind == "image" and f.object_label and f.cell})
        state_names = [f.name for f in top_features if f.kind == "state"]
        command = f"{classification['command']}: {classification['intensity']}"
        clauses = [command]
        if obstacle_cells:
            locations = ", ".join(f"({row + 1},{col + 1})" for row, col in obstacle_cells)
            noun = "obstacle" if len(obstacle_cells) == 1 else "obstacles"
            clauses.append(f"because of {noun} at {locations}")
        if state_names:
            clauses.append(f"because of state: {', '.join(state_names)}")

        text = "; ".join(clauses)
        return ActionExplanation(
            action_index=action_index,
            action_name=ACTION_NAMES[action_index],
            command=str(classification["command"]),
            delta=float(classification["delta"]),
            intensity=str(classification["intensity"]),
            direction=str(classification["direction"]),
            text=text,
            top_features=top_features,
            attributions=[float(v) for v in attrs],
        )


class YoloObjectLabeler:
    def __init__(self, model_path: str) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the xai extra to use YOLO object labels: pip install -e .[xai]") from exc
        self.model = YOLO(model_path)

    def labels_for_cells(self, rgb_image: np.ndarray, grid_shape: tuple[int, int]) -> dict[tuple[int, int], list[str]]:
        """Project YOLO box centers into the same 5 x 5 grid used by depth features."""

        rows, cols = grid_shape
        height, width = rgb_image.shape[:2]
        labels: dict[tuple[int, int], list[str]] = {}
        result = self.model(rgb_image, verbose=False)[0]
        names = result.names
        if result.boxes is None:
            return labels

        for box in result.boxes:
            xyxy = box.xyxy.detach().cpu().numpy()[0]
            cls_idx = int(box.cls.detach().cpu().numpy()[0])
            label = str(names.get(cls_idx, cls_idx))
            cx = float((xyxy[0] + xyxy[2]) / 2.0)
            cy = float((xyxy[1] + xyxy[3]) / 2.0)
            row = min(rows - 1, max(0, int(cy / max(height, 1) * rows)))
            col = min(cols - 1, max(0, int(cx / max(width, 1) * cols)))
            labels.setdefault((row, col), []).append(label)
        return labels
