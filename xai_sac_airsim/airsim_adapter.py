from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ActionConfig, AirSimConnectionConfig


def patch_msgpackrpc_for_modern_msgpack() -> None:
    """Allow AirSim's old msgpack-rpc-python stack to run with msgpack 1.x/2.x."""

    try:
        import msgpack
    except ImportError:
        return

    if getattr(msgpack, "_xai_airsim_compat_patched", False):
        return

    original_packer = msgpack.Packer
    original_unpacker = msgpack.Unpacker
    original_packb = msgpack.packb
    original_unpackb = msgpack.unpackb

    def compat_packer(*args: Any, **kwargs: Any) -> Any:
        # msgpack-rpc-python passes `encoding=...`; modern msgpack removed it.
        kwargs.pop("encoding", None)
        kwargs.pop("unicode_errors", None)
        kwargs.setdefault("use_bin_type", True)
        return original_packer(*args, **kwargs)

    def compat_unpacker(*args: Any, **kwargs: Any) -> Any:
        # Old `encoding` meant "decode raw strings"; modern msgpack uses raw=False.
        if "encoding" in kwargs:
            kwargs.pop("encoding", None)
            kwargs.setdefault("raw", False)
        kwargs.pop("unicode_errors", None)
        return original_unpacker(*args, **kwargs)

    def compat_packb(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("encoding", None)
        kwargs.pop("unicode_errors", None)
        kwargs.setdefault("use_bin_type", True)
        return original_packb(*args, **kwargs)

    def compat_unpackb(*args: Any, **kwargs: Any) -> Any:
        if "encoding" in kwargs:
            kwargs.pop("encoding", None)
            kwargs.setdefault("raw", False)
        kwargs.pop("unicode_errors", None)
        return original_unpackb(*args, **kwargs)

    msgpack.Packer = compat_packer
    msgpack.Unpacker = compat_unpacker
    msgpack.packb = compat_packb
    msgpack.unpackb = compat_unpackb
    msgpack._xai_airsim_compat_patched = True


def import_airsim() -> Any:
    try:
        # AirSim 1.8.1 depends on msgpack-rpc-python 0.4.1, which predates
        # current msgpack APIs. Patch before AirSim constructs its RPC client.
        patch_msgpackrpc_for_modern_msgpack()
        import airsim  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "The AirSim Python package is not installed. Install this project "
            "with the AirSim extra, then run: "
            "python -m pip install --no-build-isolation airsim==1.8.1"
        ) from exc
    return airsim


@dataclass
class Pose:
    position: np.ndarray
    yaw_rad: float


class AirSimAdapter:
    """Thin compatibility layer around AirSim's older Python client."""

    def __init__(self, airsim_config: AirSimConnectionConfig, action_config: ActionConfig) -> None:
        self.cfg = airsim_config
        self.action_cfg = action_config
        self.airsim = import_airsim()
        self.last_pose_action = np.zeros(3, dtype=np.float32)

        # `pose` mode works with AirSim ComputerVision/teleport control. The
        # default `multirotor` mode uses SimpleFlight physics through velocity commands.
        client_cls = (
            self.airsim.MultirotorClient
            if self.cfg.control_mode == "multirotor"
            else self.airsim.VehicleClient
        )
        try:
            self.client = client_cls(ip=self.cfg.ip) if self.cfg.ip else client_cls()
        except TypeError:
            self.client = client_cls()

        self.client.confirmConnection()
        if self.cfg.control_mode == "multirotor":
            self._call("enableApiControl", True)
            self._call("armDisarm", True)

    def _call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(self.client, method_name)
        if self.cfg.vehicle_name:
            try:
                # Some AirSim APIs accept vehicle_name and some older ones do not.
                return method(*args, **kwargs, vehicle_name=self.cfg.vehicle_name)
            except TypeError:
                pass
        return method(*args, **kwargs)

    def reset(self, start_position: np.ndarray, yaw_rad: float) -> None:
        if self.cfg.control_mode == "multirotor":
            self._call("reset")
            self._call("enableApiControl", True)
            self._call("armDisarm", True)

        self.set_pose(start_position, yaw_rad, ignore_collision=True)

        if self.cfg.control_mode == "multirotor":
            self.client.simPause(False)
            self._call("moveToZAsync", -float(start_position[2]), 2.0).join()

        if self.cfg.pause_sim:
            self.client.simPause(True)

    def set_pose(self, position: np.ndarray, yaw_rad: float, ignore_collision: bool) -> None:
        pose = self._call("simGetVehiclePose")
        pose.position.x_val = float(position[0])
        pose.position.y_val = float(position[1])
        # AirSim uses NED coordinates: positive altitude means negative z_val.
        pose.position.z_val = -float(position[2])
        pose.orientation = self.airsim.to_quaternion(0.0, 0.0, float(yaw_rad))
        self._call("simSetVehiclePose", pose, ignore_collision)

    def position_overlaps_obstacle(self, position: np.ndarray, yaw_rad: float = 0.0, clearance_m: float = 0.0) -> bool:
        """Probe whether AirSim reports a collision at a candidate position.

        The vehicle pose is restored after probing. A positive clearance probes
        a small XY ring around the candidate as a conservative margin.
        """

        original_pose = self.get_pose()
        try:
            for probe_position in self._collision_probe_positions(position, clearance_m):
                if self._pose_reports_collision(probe_position, yaw_rad):
                    return True
            return False
        finally:
            self.set_pose(original_pose.position, original_pose.yaw_rad, ignore_collision=True)

    def _collision_probe_positions(self, position: np.ndarray, clearance_m: float) -> list[np.ndarray]:
        center = np.asarray(position, dtype=np.float32)
        radius = max(0.0, float(clearance_m))
        if radius <= 0.0:
            return [center]

        diagonal = radius / math.sqrt(2.0)
        offsets = [
            (0.0, 0.0),
            (radius, 0.0),
            (-radius, 0.0),
            (0.0, radius),
            (0.0, -radius),
            (diagonal, diagonal),
            (diagonal, -diagonal),
            (-diagonal, diagonal),
            (-diagonal, -diagonal),
        ]
        probes: list[np.ndarray] = []
        for dx, dy in offsets:
            probe = center.copy()
            probe[0] += dx
            probe[1] += dy
            probes.append(probe)
        return probes

    def _pose_reports_collision(self, position: np.ndarray, yaw_rad: float) -> bool:
        before = self._call("simGetCollisionInfo")
        before_collided = bool(getattr(before, "has_collided", False))
        before_timestamp = getattr(before, "time_stamp", None)

        self.set_pose(position, yaw_rad, ignore_collision=False)
        if self.cfg.pause_sim:
            try:
                self.client.simPause(False)
                time.sleep(0.01)
            finally:
                self.client.simPause(True)
        else:
            time.sleep(0.01)

        after = self._call("simGetCollisionInfo")
        if not bool(getattr(after, "has_collided", False)):
            return False
        if not before_collided:
            return True

        after_timestamp = getattr(after, "time_stamp", None)
        if after_timestamp is not None and before_timestamp is not None and after_timestamp != before_timestamp:
            return True

        return self._collision_info_near_position(after, position)

    def _collision_info_near_position(self, collision_info: Any, position: np.ndarray) -> bool:
        collision_position = getattr(collision_info, "position", None)
        if collision_position is None:
            return False
        try:
            collision_xyz = np.array(
                [
                    float(collision_position.x_val),
                    float(collision_position.y_val),
                    -float(collision_position.z_val),
                ],
                dtype=np.float32,
            )
        except AttributeError:
            return False
        return float(np.linalg.norm(collision_xyz - np.asarray(position, dtype=np.float32))) <= 2.0

    def step(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float32)
        if self.cfg.control_mode == "pose":
            self._step_pose(action)
            return

        self._step_multirotor(action)

    def _step_pose(self, action: np.ndarray) -> None:
        pose = self.get_pose()
        v_xy, v_z, yaw_rate = map(float, action)
        next_yaw = wrap_to_pi(pose.yaw_rad + yaw_rate * self.action_cfg.dt)
        next_position = pose.position.copy()
        next_position[0] += v_xy * math.cos(next_yaw) * self.action_cfg.dt
        next_position[1] += v_xy * math.sin(next_yaw) * self.action_cfg.dt
        next_position[2] += v_z * self.action_cfg.dt
        self.last_pose_action = np.array([v_xy, v_z, yaw_rate], dtype=np.float32)
        self.set_pose(next_position, next_yaw, ignore_collision=False)

    def _step_multirotor(self, action: np.ndarray) -> None:
        v_xy, v_z, yaw_rate = map(float, action)
        current_yaw = self.get_pose().yaw_rad
        # Convert body-forward speed into world-frame velocity after applying
        # the next yaw target for this control interval.
        yaw_sp = wrap_to_pi(current_yaw + yaw_rate * self.action_cfg.dt)
        vx_world = v_xy * math.cos(yaw_sp)
        vy_world = v_xy * math.sin(yaw_sp)
        yaw_mode = self.airsim.YawMode(is_rate=True, yaw_or_rate=math.degrees(yaw_rate))

        if self.cfg.pause_sim:
            self.client.simPause(False)

        self._call(
            "moveByVelocityAsync",
            float(vx_world),
            float(vy_world),
            # AirSim velocity z is also NED, so climb-up is negative z velocity.
            -float(v_z),
            float(self.action_cfg.dt),
            drivetrain=self.airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=yaw_mode,
        ).join()

        if self.cfg.pause_sim:
            self.client.simPause(True)

    def get_pose(self) -> Pose:
        pose = self._call("simGetVehiclePose")
        position = np.array(
            [pose.position.x_val, pose.position.y_val, -pose.position.z_val],
            dtype=np.float32,
        )
        _, _, yaw = self.airsim.to_eularian_angles(pose.orientation)
        return Pose(position=position, yaw_rad=float(yaw))

    def get_velocity(self) -> np.ndarray:
        if self.cfg.control_mode == "pose":
            return self.last_pose_action.copy()

        state = self._call("getMultirotorState")
        linear = state.kinematics_estimated.linear_velocity
        angular = state.kinematics_estimated.angular_velocity
        v_xy = math.sqrt(linear.x_val**2 + linear.y_val**2)
        v_z = -linear.z_val
        yaw_rate = angular.z_val
        return np.array([v_xy, v_z, yaw_rate], dtype=np.float32)

    def get_depth_image(self) -> np.ndarray:
        image_type = getattr(self.airsim.ImageType, self.cfg.image_type)
        request = self.airsim.ImageRequest(self.cfg.camera_name, image_type, True, False)

        # AirSim can return empty frames immediately after reset; retry briefly
        # instead of poisoning training with an invalid observation.
        response = None
        for _ in range(max(1, self.cfg.depth_retry_count)):
            responses = self._call("simGetImages", [request])
            response = responses[0]
            if response.width > 0 and response.height > 0:
                break
            time.sleep(0.02)

        if response is None or response.width == 0 or response.height == 0:
            raise RuntimeError("AirSim returned an empty depth image.")

        depth = np.asarray(response.image_data_float, dtype=np.float32)
        depth = depth.reshape(response.height, response.width)
        depth *= float(self.cfg.depth_scale)
        depth[~np.isfinite(depth)] = np.nan
        return depth

    def get_scene_image(self) -> np.ndarray:
        request = self.airsim.ImageRequest(
            self.cfg.scene_camera_name,
            self.airsim.ImageType.Scene,
            False,
            False,
        )
        response = self._call("simGetImages", [request])[0]
        if response.width == 0 or response.height == 0:
            raise RuntimeError("AirSim returned an empty scene image.")

        raw = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        if raw.size == 0:
            raw = np.asarray(response.image_data_uint8, dtype=np.uint8)
        return raw.reshape(response.height, response.width, 3)

    def has_collided(self) -> bool:
        return bool(self._call("simGetCollisionInfo").has_collided)

    def close(self) -> None:
        if self.cfg.control_mode == "multirotor":
            try:
                self.client.simPause(False)
                self._call("armDisarm", False)
                self._call("enableApiControl", False)
            except Exception:
                pass


def wrap_to_pi(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle
