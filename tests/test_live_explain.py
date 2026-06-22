from __future__ import annotations

import numpy as np
import pytest

from xai_sac_airsim.config import ExplainConfig
from xai_sac_airsim.env import build_feature_names
from xai_sac_airsim.explain import ActionExplanation, FeatureContribution, MovingWindowIntegratedGradients
from xai_sac_airsim.live_explain import compose_depth_heat_overlay, make_explanation_dashboard_payload


def test_explanation_text_uses_obstacle_grid_position() -> None:
    xai = MovingWindowIntegratedGradients.__new__(MovingWindowIntegratedGradients)
    top_features = [
        FeatureContribution(
            index=2,
            name="Depth_13",
            attribution=0.5,
            score=0.5,
            value=0.8,
            kind="image",
            cell=(0, 2),
            object_label="obstacle",
        )
    ]

    explanation = xai._make_explanation(
        0,
        {
            "command": "Velocity change: increase",
            "intensity": "gradual",
            "delta": 0.2,
            "direction": "increase",
        },
        top_features,
        np.zeros(31, dtype=np.float32),
    )

    assert "because of obstacle at (1,3)" in explanation.text
    assert "because of object" not in explanation.text


def test_depth_feature_contribution_ignores_yolo_labels() -> None:
    xai = MovingWindowIntegratedGradients.__new__(MovingWindowIntegratedGradients)
    xai.config = ExplainConfig()
    xai.feature_names = build_feature_names()
    xai.grid_shape = (5, 5)

    contribution = xai._feature_contribution(
        idx=2,
        attribution=0.5,
        score=0.5,
        value=0.8,
        object_labels_by_cell={(0, 2): ["tree"]},
    )

    assert contribution.object_label == "obstacle"
    assert contribution.cell == (0, 2)


def test_dashboard_payload_aggregates_current_window_scores() -> None:
    feature_names = build_feature_names()
    first_attrs = np.zeros(31, dtype=np.float32)
    second_attrs = np.zeros(31, dtype=np.float32)
    first_attrs[0] = 0.1
    first_attrs[25] = 0.2
    second_attrs[4] = -0.3
    second_attrs[25] = -0.5
    explanations = [
        _action_explanation("Velocity change: increase", first_attrs),
        _action_explanation("Yaw change: turn left", second_attrs),
    ]

    payload = make_explanation_dashboard_payload(
        step=12,
        window_id=3,
        explanations=explanations,
        depth_image=np.ones((8, 10), dtype=np.float32),
        feature_names=feature_names,
        grid_shape=(5, 5),
    )

    assert payload["text"] == "Velocity change: increase\nYaw change: turn left"
    assert payload["depth_scores"][4] == pytest.approx(-0.3)
    assert payload["state_scores"][0] == pytest.approx(-0.5)
    assert len(payload["state_scores"]) == 6


def test_depth_heat_overlay_preserves_full_resolution() -> None:
    depth = np.linspace(0.0, 15.0, 12, dtype=np.float32).reshape(3, 4)
    scores = np.zeros(25, dtype=np.float32)
    scores[0] = 1.0

    image = compose_depth_heat_overlay(depth, scores, (5, 5), max_depth_m=15.0)

    assert image.shape == (3, 4, 3)
    assert image.dtype == np.uint8


def _action_explanation(text: str, attributions: np.ndarray) -> ActionExplanation:
    return ActionExplanation(
        action_index=0,
        action_name="forward velocity",
        command=text,
        delta=0.1,
        intensity="gradual",
        direction="increase",
        text=text,
        top_features=[],
        attributions=[float(value) for value in attributions],
    )
