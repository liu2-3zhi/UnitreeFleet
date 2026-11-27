"""Small, dependency-light helpers for accumulating LiDAR point clouds."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


__all__ = [
    "PointCloudMap",
    "parse_native_lidar_message",
    "parse_pose_message",
    "synthetic_demo",
    "voxel_downsample",
]


def _as_points(points: Any) -> np.ndarray:
    """Convert points to a finite, two-dimensional floating-point array."""
    array = np.asarray(points, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not np.isfinite(array).all():
        raise ValueError("points must contain only finite values")
    return np.array(array, dtype=np.float64, copy=True)


def voxel_downsample(points: Any, voxel_size: float) -> np.ndarray:
    """Keep one deterministic representative point from each occupied voxel."""
    array = _as_points(points)
    size = _validate_voxel_size(voxel_size)
    if len(array) == 0:
        return array

    voxel_indices = np.floor(array / size).astype(np.int64)
    _, first_indices = np.unique(voxel_indices, axis=0, return_index=True)
    return array[np.sort(first_indices)]


def _validate_voxel_size(value: Any) -> float:
    if value is None:
        raise ValueError("voxel_size must be a positive finite number")
    if isinstance(value, bool):
        raise ValueError("voxel_size must be a positive finite number")
    try:
        size = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("voxel_size must be a positive finite number") from exc
    if not math.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be a positive finite number")
    return size


class PointCloudMap:
    """Thread-safe world-frame point cloud accumulator."""

    def __init__(
        self,
        voxel_size: float | None = 0.05,
        points: Any = None,
        max_points: int | None = 300_000,
    ):
        if voxel_size is not None:
            voxel_size = _validate_voxel_size(voxel_size)
        if max_points is not None and (
            isinstance(max_points, bool)
            or not isinstance(max_points, (int, np.integer))
            or max_points <= 0
        ):
            raise ValueError("max_points must be a positive integer or None")
        self.voxel_size = voxel_size
        self.max_points = int(max_points) if max_points is not None else None
        self._voxels: dict[tuple[int, int, int], np.ndarray] = {}
        self._raw_points: dict[int, np.ndarray] = {}
        self._next_raw_key = 0
        self._dropped_points = 0
        self._cap_reached = False
        self._lock = threading.RLock()
        if points is not None:
            self._insert_points(_as_points(points))

    def _insert_points(self, points: np.ndarray) -> int:
        inserted = 0
        current_count = self.point_count
        for index, point in enumerate(points):
            key = None
            if self.voxel_size is not None:
                key = tuple(np.floor(point / self.voxel_size).astype(np.int64).tolist())
                if key in self._voxels:
                    continue
            if self.max_points is not None and current_count >= self.max_points:
                self._dropped_points += 1
                self._cap_reached = True
                continue
            if self.voxel_size is None:
                self._raw_points[self._next_raw_key] = point.copy()
                self._next_raw_key += 1
                inserted += 1
                current_count += 1
                continue
            self._voxels[key] = point.copy()
            inserted += 1
            current_count += 1
        return inserted

    @property
    def point_count(self) -> int:
        with self._lock:
            return len(self._voxels) if self.voxel_size is not None else len(self._raw_points)

    @property
    def cap_reached(self) -> bool:
        with self._lock:
            return self._cap_reached

    @property
    def dropped_points(self) -> int:
        with self._lock:
            return self._dropped_points

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "point_count": self.point_count,
                "max_points": self.max_points,
                "cap_reached": self._cap_reached,
                "dropped_points": self._dropped_points,
                "voxel_size": self.voxel_size,
            }

    def add_frame(self, points: Any, pose: Sequence[float] | None = None) -> int:
        """Transform a sensor frame into world coordinates and accumulate it."""
        frame = _as_points(points)
        if pose is not None:
            frame = _transform_points(frame, pose)
        with self._lock:
            if len(frame):
                self._insert_points(frame)
            return self.point_count

    def snapshot(self, max_points: int | None = None) -> np.ndarray:
        """Return a copy of the map, optionally sampled down to a point limit."""
        with self._lock:
            if self.voxel_size is None:
                points = np.asarray(list(self._raw_points.values()), dtype=np.float64)
            else:
                points = np.asarray(list(self._voxels.values()), dtype=np.float64)
            if points.size == 0:
                points = np.empty((0, 3), dtype=np.float64)
        if max_points is None:
            return points
        if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)):
            raise ValueError("max_points must be a positive integer or None")
        if max_points <= 0:
            raise ValueError("max_points must be a positive integer or None")
        if len(points) <= max_points:
            return points
        indices = np.linspace(0, len(points) - 1, int(max_points), dtype=np.int64)
        return points[indices]

    def get_points(self, max_points: int | None = None) -> np.ndarray:
        return self.snapshot(max_points=max_points)

    def to_pcd(self, max_points: int | None = None) -> str:
        # PCD is the archival path and always includes the complete retained map.
        del max_points
        points = self.snapshot()
        lines = [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z",
            "SIZE 4 4 4",
            "TYPE F F F",
            "COUNT 1 1 1",
            f"WIDTH {len(points)}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {len(points)}",
            "DATA ascii",
        ]
        lines.extend("%.9g %.9g %.9g" % tuple(point) for point in points)
        return "\n".join(lines) + "\n"

    def export_pcd(self, path: os.PathLike[str] | str, max_points: int | None = None) -> Path:
        target = Path(path)
        target.write_text(self.to_pcd(max_points=max_points), encoding="utf-8")
        return target

    save_pcd = export_pcd

    @classmethod
    def from_pcd(
        cls,
        source: os.PathLike[str] | str,
        voxel_size: float | None = None,
        max_points: int | None = 300_000,
    ) -> "PointCloudMap":
        text = _read_pcd_source(source)
        points = _parse_pcd_ascii(text)
        return cls(voxel_size=voxel_size, points=points, max_points=max_points)

    @classmethod
    def import_pcd(
        cls,
        path: os.PathLike[str] | str,
        voxel_size: float | None = None,
        max_points: int | None = 300_000,
    ) -> "PointCloudMap":
        return cls.from_pcd(path, voxel_size=voxel_size, max_points=max_points)

    load_pcd = import_pcd


def _transform_points(points: np.ndarray, pose: Sequence[float]) -> np.ndarray:
    values = np.asarray(pose, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.isfinite(values).all():
        raise ValueError("pose must be (x, y, z, yaw) with finite values")
    x, y, z, yaw = values
    cosine, sine = math.cos(float(yaw)), math.sin(float(yaw))
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    transformed = np.array(points, copy=True)
    transformed[:, :2] = points[:, :2] @ rotation.T
    transformed += (x, y, z)
    return transformed


def _read_pcd_source(source: os.PathLike[str] | str) -> str:
    if isinstance(source, os.PathLike):
        return Path(source).read_text(encoding="utf-8")
    if not isinstance(source, str):
        raise TypeError("PCD source must be text or a filesystem path")
    if "\n" in source or "\r" in source:
        return source
    candidate = Path(source)
    if candidate.exists():
        return candidate.read_text(encoding="utf-8")
    return source


def _parse_pcd_ascii(text: str) -> np.ndarray:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    data_index = None
    fields = None
    width = None
    points_count = None
    for index, line in enumerate(lines):
        parts = line.split()
        keyword = parts[0].upper()
        if keyword == "FIELDS":
            fields = parts[1:]
        elif keyword == "WIDTH" and len(parts) > 1:
            width = int(parts[1])
        elif keyword == "POINTS" and len(parts) > 1:
            points_count = int(parts[1])
        elif keyword == "DATA":
            if len(parts) != 2 or parts[1].lower() != "ascii":
                raise ValueError("Only DATA ascii PCD files are supported")
            data_index = index + 1
            break
    if data_index is None:
        raise ValueError("PCD header is missing DATA ascii")
    if fields is not None and fields[:3] != ["x", "y", "z"]:
        raise ValueError("PCD must contain x y z fields in that order")

    rows = []
    for line in lines[data_index:]:
        if line.startswith("#"):
            continue
        values = line.split()
        if len(values) < 3:
            raise ValueError("PCD point rows must contain x y z")
        try:
            row = [float(value) for value in values[:3]]
        except ValueError as exc:
            raise ValueError("PCD point rows must contain numeric x y z values") from exc
        if not np.isfinite(row).all():
            raise ValueError("PCD points must contain only finite values")
        rows.append(row)
    if points_count is not None and points_count != len(rows):
        raise ValueError("PCD POINTS count does not match the ASCII data")
    if width is not None and width != len(rows):
        raise ValueError("PCD WIDTH does not match the ASCII data")
    return _as_points(rows)


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _vector3(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, Mapping):
        values = [_numeric(value.get(axis)) for axis in ("x", "y", "z")]
    else:
        try:
            values = [_numeric(item) for item in value]
        except (TypeError, ValueError):
            return None
    if len(values) != 3 or any(item is None for item in values):
        return None
    return tuple(float(item) for item in values)


def _position3(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, Mapping):
        x, y = _numeric(value.get("x")), _numeric(value.get("y"))
        z = _numeric(value.get("z", 0.0))
        if x is not None and y is not None and z is not None:
            return float(x), float(y), float(z)
        return None
    try:
        values = [_numeric(item) for item in value]
    except (TypeError, ValueError):
        return None
    if len(values) == 2 and all(item is not None for item in values):
        return float(values[0]), float(values[1]), 0.0
    return _vector3(value)


def _iter_mappings(value: Any):
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _iter_mappings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_mappings(child)


def _points_from_mapping(mapping: Mapping[str, Any]) -> np.ndarray | None:
    for key in ("points",):
        if key not in mapping:
            continue
        value = mapping[key]
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if array.ndim == 1:
            if array.size % 3:
                raise ValueError("native LiDAR points must contain triples")
            array = array.reshape((-1, 3))
        if array.ndim == 2 and array.shape[1] == 3:
            return _as_points(array)
    return None


def parse_native_lidar_message(message: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract points and common metadata from native or nested LiDAR messages."""
    if not isinstance(message, Mapping):
        raise ValueError("LiDAR message must be a mapping")
    points = None
    point_mapping = None
    for mapping in _iter_mappings(message):
        candidate = _points_from_mapping(mapping)
        if candidate is not None:
            points, point_mapping = candidate, mapping
            break
    if points is None:
        raise ValueError("LiDAR message does not contain points")

    metadata: dict[str, Any] = {}
    for key in ("frame_id", "stamp", "origin", "resolution", "width", "src_size"):
        for mapping in _iter_mappings(message):
            if key not in mapping:
                continue
            value = mapping[key]
            if key == "origin":
                value = _vector3(value)
                if value is None:
                    continue
            elif key == "resolution":
                value = _numeric(value)
                if value is None:
                    continue
            metadata[key] = value
            break
    pose = parse_pose_message(message)
    if pose is not None:
        metadata["pose"] = pose
    if "frame_id" in metadata:
        metadata["coordinate_frame"] = metadata["frame_id"]
    return points, metadata


def parse_pose_message(message: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Parse x/y/z and yaw from a robot pose, including quaternion orientation."""
    if not isinstance(message, Mapping):
        return None
    candidates = []
    for mapping in _iter_mappings(message):
        keys = {str(key).lower() for key in mapping}
        if {"x", "y"}.issubset(keys) or "position" in mapping:
            candidates.append(mapping)
    for mapping in candidates:
        position = _position3(mapping.get("position")) if "position" in mapping else None
        x = _numeric(mapping.get("x")) if "x" in mapping else (position[0] if position else None)
        y = _numeric(mapping.get("y")) if "y" in mapping else (position[1] if position else None)
        z = _numeric(mapping.get("z")) if "z" in mapping else (position[2] if position else 0.0)
        if x is None or y is None or z is None:
            continue
        yaw = _numeric(mapping.get("yaw"))
        if yaw is None:
            orientation = mapping.get("orientation", mapping.get("quaternion"))
            imu_state = mapping.get("imu_state")
            if orientation is None and isinstance(imu_state, Mapping):
                orientation = imu_state.get("orientation", imu_state.get("quaternion"))
            if orientation is None:
                rpy = mapping.get("rpy")
                if rpy is None and isinstance(imu_state, Mapping):
                    rpy = imu_state.get("rpy")
                try:
                    yaw = _numeric(rpy[2]) if rpy is not None and len(rpy) >= 3 else None
                except (TypeError, IndexError):
                    yaw = None
            if orientation is None and all(key in mapping for key in ("qx", "qy", "qz", "qw")):
                orientation = {
                    "x": mapping["qx"],
                    "y": mapping["qy"],
                    "z": mapping["qz"],
                    "w": mapping["qw"],
                }
            if isinstance(orientation, Mapping):
                quaternion = [_numeric(orientation.get(axis)) for axis in ("x", "y", "z", "w")]
            else:
                try:
                    quaternion = [_numeric(value) for value in orientation]
                except (TypeError, ValueError):
                    quaternion = None
            if quaternion is not None and len(quaternion) == 4 and all(value is not None for value in quaternion):
                qx, qy, qz, qw = quaternion
                yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        if yaw is not None:
            return float(x), float(y), float(z), float(yaw)
    return None


def synthetic_demo(
    num_points: int = 1000,
    radius: float = 3.0,
    noise: float = 0.02,
    seed: int | None = 0,
    return_pose: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic room scan with a circuit path and varied height."""
    if isinstance(num_points, bool) or not isinstance(num_points, (int, np.integer)) or num_points < 3:
        raise ValueError("num_points must be an integer greater than or equal to 3")
    radius = _numeric(radius)
    noise = _numeric(noise)
    if radius is None or radius <= 0 or noise is None or noise < 0:
        raise ValueError("radius must be positive and noise must be non-negative")
    rng = np.random.default_rng(seed)
    count = int(num_points)
    points = np.empty((count, 3), dtype=np.float64)
    scene_types = np.arange(count) % 5
    rng.shuffle(scene_types)
    for index, scene_type in enumerate(scene_types):
        if scene_type == 0:  # Front and back walls
            points[index] = (rng.uniform(-radius, radius), rng.choice((-radius, radius)), rng.uniform(0, 2.4))
        elif scene_type == 1:  # Side walls
            points[index] = (rng.choice((-radius, radius)), rng.uniform(-radius, radius), rng.uniform(0, 2.4))
        elif scene_type == 2:  # Floor with raised strips
            x, y = rng.uniform(-radius, radius, 2)
            z = 0.16 if abs(y) < 0.22 and abs(x) > 0.5 else 0.0
            points[index] = (x, y, z)
        elif scene_type == 3:  # Low platforms around the room
            angle = rng.uniform(0, 2 * math.pi)
            distance = rng.uniform(0.7, radius - 0.5)
            points[index] = (distance * math.cos(angle), distance * math.sin(angle), rng.choice((0.28, 0.55, 0.9)))
        else:  # Ceiling and overhead beams
            x, y = rng.uniform(-radius, radius, 2)
            z = 2.4 if abs(x) > 0.4 else 2.1
            points[index] = (x, y, z)
    points += rng.normal(0.0, noise, points.shape)

    angles = np.linspace(0, 2 * math.pi, count, endpoint=False)
    path_radius = radius * 0.62
    poses = np.column_stack(
        (
            path_radius * np.cos(angles),
            path_radius * np.sin(angles),
            np.full(count, 0.35),
            angles + math.pi / 2,
        )
    )
    if return_pose:
        return points, poses
    return points
