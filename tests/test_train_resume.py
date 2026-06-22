from __future__ import annotations

from pathlib import Path

from xai_sac_airsim.train import infer_replay_buffer_path


def test_infer_interrupt_replay_buffer_path() -> None:
    model = Path("logs/run/model_interrupt.zip")

    assert infer_replay_buffer_path(model) == Path("logs/run/replay_buffer_interrupt.pkl")


def test_infer_checkpoint_replay_buffer_path() -> None:
    model = Path("logs/run/checkpoints/sac_xai_airsim_10000_steps.zip")

    assert infer_replay_buffer_path(model) == Path("logs/run/checkpoints/sac_xai_airsim_replay_buffer_10000_steps.pkl")
