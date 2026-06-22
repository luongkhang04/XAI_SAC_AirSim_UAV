from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None


@dataclass
class AirSimConnectionConfig:
    ip: str = ""
    vehicle_name: str = ""
    camera_name: str = "0"
    scene_camera_name: str = "0"
    image_type: str = "DepthPlanar"
    control_mode: str = "multirotor"
    pause_sim: bool = True
    depth_retry_count: int = 5
    depth_scale: float = 1.0


@dataclass
class EnvironmentConfig:
    env_name: str = "SimpleAvoid"
    start_position: list[float] = field(default_factory=lambda: [0.0, 0.0, 5.0])
    start_random_yaw_rad: float = 6.283185307179586
    goal_position: list[float] | None = None
    goal_distance: float = 50.0
    goal_random_yaw_rad: float = 6.283185307179586
    goal_z_offset_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    goal_sample_attempts: int = 100
    goal_collision_check: bool = True
    goal_clearance_m: float = 0.0
    workspace_x: list[float] = field(default_factory=lambda: [-70.0, 70.0])
    workspace_y: list[float] = field(default_factory=lambda: [-70.0, 70.0])
    workspace_z: list[float] = field(default_factory=lambda: [0.5, 50.0])
    max_episode_steps: int = 400
    accept_radius: float = 2.0
    crash_distance: float = 1.5
    max_depth_meters: float = 15.0
    depth_image_width: int = 90
    depth_image_height: int = 60
    depth_grid_rows: int = 5
    depth_grid_cols: int = 5
    depth_horizontal_fov_deg: float = 90.0
    obstacle_warning_distance: float = 10.0
    state_z_norm_m: float = 5.0
    seed: int = 0


@dataclass
class ActionConfig:
    dt: float = 0.1
    v_xy_min: float = 0.5
    v_xy_max: float = 5.0
    v_z_max: float = 2.0
    yaw_rate_max_deg: float = 30.0


@dataclass
class RewardConfig:
    goal: float = 10.0
    crash: float = -20.0
    outside_workspace: float = -10.0
    alpha_dist: float = 2.0
    alpha_alt: float = 0.1
    alpha_obs: float = 0.2
    alpha_act: float = 0.1
    alpha_yaw: float = 0.3
    gamma_z: float = 5.0


@dataclass
class SACConfig:
    total_timesteps: int = 100_000
    learning_rate: float = 1e-3
    gamma: float = 0.99
    learning_starts: int = 2_000
    buffer_size: int = 50_000
    batch_size: int = 512
    train_freq: int = 100
    gradient_steps: int = 100
    net_arch: list[int] = field(default_factory=lambda: [64, 32, 16])
    activation_fn: str = "tanh"
    ent_coef: str | float = "auto"
    seed: int = 0
    checkpoint_freq: int = 10_000


@dataclass
class ExplainConfig:
    window_size: int = 7
    integrated_gradient_steps: int = 32
    top_k_features: int = 3
    baseline: str = "zero"
    velocity_delta_threshold: float = 0.15
    velocity_rapid_delta: float = 0.8
    vertical_delta_threshold: float = 0.12
    vertical_rapid_delta: float = 0.6
    yaw_delta_threshold_rad: float = 0.06
    yaw_rapid_delta_rad: float = 0.25
    min_depth_feature_value: float = 0.01
    yolo_model: str | None = None


@dataclass
class ProjectConfig:
    airsim: AirSimConnectionConfig = field(default_factory=AirSimConnectionConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectConfig":
        data = data or {}
        reward_data = dict(data.get("reward") or {})
        if "alpha_pos" in reward_data and "alpha_alt" not in reward_data:
            reward_data["alpha_alt"] = reward_data.pop("alpha_pos")
        else:
            reward_data.pop("alpha_pos", None)
        reward_data.pop("beta_xy", None)
        return cls(
            airsim=AirSimConnectionConfig(**data.get("airsim", {})),
            environment=EnvironmentConfig(**data.get("environment", {})),
            action=ActionConfig(**data.get("action", {})),
            reward=RewardConfig(**reward_data),
            sac=SACConfig(**data.get("sac", {})),
            explain=ExplainConfig(**data.get("explain", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    if path is None:
        return ProjectConfig()

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        if yaml is not None:
            data = yaml.safe_load(stream) or {}
        else:
            data = _load_simple_yaml(stream.read())
    return ProjectConfig.from_dict(data)


def save_config(config: ProjectConfig, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        if yaml is not None:
            yaml.safe_dump(config.to_dict(), stream, sort_keys=False)
        else:
            stream.write(_dump_simple_yaml(config.to_dict()))


def _load_simple_yaml(text: str) -> dict[str, Any]:
    """Fallback parser for this project's two-level YAML config."""

    data: dict[str, Any] = {}
    current_section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"Invalid config line: {raw_line}")

        if indent == 0:
            if value.strip():
                data[key] = _parse_scalar(value.strip())
                current_section = None
            else:
                data[key] = {}
                current_section = key
        elif indent == 2 and current_section is not None:
            data[current_section][key] = _parse_scalar(value.strip())
        else:
            raise ValueError(f"Unsupported YAML structure in line: {raw_line}")

    return data


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value == "":
        return None
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        if any(marker in value for marker in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _dump_simple_yaml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for section, values in data.items():
        if isinstance(values, dict):
            lines.append(f"{section}:")
            for key, value in values.items():
                lines.append(f"  {key}: {_format_scalar(value)}")
        else:
            lines.append(f"{section}: {_format_scalar(values)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ", ".join(_format_scalar(item) for item in value) + "]"
    if isinstance(value, str):
        if value == "" or any(ch.isspace() for ch in value):
            return '"' + value.replace('"', '\\"') + '"'
        return value
    return str(value)
