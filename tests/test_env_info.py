from __future__ import annotations

from xai_sac_airsim.config import ProjectConfig
from xai_sac_airsim.env import XaiSacAirSimEnv


def test_info_does_not_use_sb3_reserved_episode_key() -> None:
    env = XaiSacAirSimEnv(ProjectConfig(), connect=False)

    info = env._info()

    assert "episode" not in info
    assert info["episode_num"] == 0
