"""Small, dependency-light helpers for accumulating LiDAR point clouds."""

from __future__ import annotations

import heapq
import logging
import math
import os
import threading
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


logger = logging.getLogger("unitree.mapping.solver")
registration_attempt = ContextVar("registration_attempt", default="-")
# A conservative lower bound for distinct Go2 body centers on one floor.
_MIN_GO2_CENTER_SEPARATION_M = 0.25
# Unitree Go2 standing dimensions (L x W x H): https://www.unitree.com/cn/go2/
# Odom centers have no body heading here; use the circumscribed footprint.
_GO2_BODY_RADIUS_M = 0.5 * math.hypot(0.70, 0.31)
_GO2_STANDING_HEIGHT_M = 0.40


__all__ = [
    "PointCloudMap",
    "estimate_planar_frame",
    "estimate_planar_candidates",
    "estimate_planar_preview",
    "PlanarPosePreview",
    "go2_centers_separated",
    "localize_planar_candidates",
    "parse_native_lidar_message",
    "parse_pose_message",
    "refine_planar_alignment",
    "refine_planar_candidate",
    "register_planar_frame",
    "synthetic_demo",
    "transform_points",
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


def _voxel_hashes(keys: np.ndarray) -> np.ndarray:
    unsigned = np.asarray(keys, dtype=np.uint64)
    values = ((unsigned[:, 0] * np.uint64(73856093))
              ^ (unsigned[:, 1] * np.uint64(19349663))
              ^ (unsigned[:, 2] * np.uint64(83492791)))
    values ^= values >> np.uint64(13)
    values *= np.uint64(1274126177)
    values ^= values >> np.uint64(16)
    return values


class PointCloudMap:
    """Thread-safe world-frame point cloud accumulator."""

    def __init__(
        self,
        voxel_size: float | None = None,
        points: Any = None,
        max_points: int | None = None,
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
        self._point_keys: set[bytes] | None = None
        self._voxels: dict[tuple[int, int, int], int] = {}
        self._voxel_counts: dict[tuple[int, int, int], int] = {}
        self._points = np.empty((0, 3), dtype=np.float64)
        self._size = 0
        self._dropped_points = 0
        self._cap_reached = False
        self._lock = threading.RLock()
        if points is not None:
            self._insert_points(_as_points(points))

    @classmethod
    def full_resolution(cls) -> "PointCloudMap":
        """Accumulate distinct XYZ coordinates without re-voxelizing them."""
        cloud = cls(voxel_size=None, max_points=None)
        cloud._point_keys = set()
        return cloud

    def _reserve_points(self, size: int) -> None:
        if size <= len(self._points):
            return
        capacity = max(size, 256, 2 * len(self._points))
        if self.max_points is not None:
            capacity = min(capacity, self.max_points)
        points = np.empty((capacity, 3), dtype=np.float64)
        points[:self._size] = self._points[:self._size]
        self._points = points

    def _insert_points(self, points: np.ndarray) -> None:
        if self._point_keys is not None:
            self._insert_distinct_points(points, self._point_keys)
            return

        if self.voxel_size is None:
            available = len(points)
            if self.max_points is not None:
                available = min(available, max(0, self.max_points - self._size))
            end = self._size + available
            self._reserve_points(end)
            self._points[self._size:end] = points[:available]
            self._size = end
            dropped = len(points) - available
            self._dropped_points += dropped
            self._cap_reached |= dropped > 0
            return

        voxel_indices = np.floor(points / self.voxel_size).astype(np.int64)
        _, first_indices, voxel_counts = np.unique(
            voxel_indices,
            axis=0,
            return_index=True,
            return_counts=True,
        )
        source_order = np.argsort(first_indices)
        first_indices = first_indices[source_order]
        voxel_counts = voxel_counts[source_order]
        candidates = []
        for voxel, index, count in zip(voxel_indices[first_indices].tolist(), first_indices, voxel_counts):
            key = tuple(voxel)
            if key in self._voxels:
                self._voxel_counts[key] += int(count)
            else:
                candidates.append((key, index, int(count)))

        end = self._size + len(candidates)
        if self.max_points is None or end <= self.max_points:
            self._reserve_points(end)
            self._points[self._size:end] = points[[index for _, index, _ in candidates]]
            self._voxels.update((key, row) for row, (key, _, _) in enumerate(candidates, self._size))
            self._voxel_counts.update((key, count) for key, _, count in candidates)
            self._size = end
            return

        self._insert_capped_voxels(points, candidates)

    def _insert_distinct_points(self, points: np.ndarray, keys: set[bytes]) -> None:
        # Use the exact XYZ bytes as the key and normalize negative zero.
        points += 0.0
        packed = memoryview(np.ascontiguousarray(points)).cast("B")
        stride = points.shape[1] * points.itemsize
        new_rows: dict[bytes, int] = {}
        for row, start in enumerate(range(0, len(packed), stride)):
            key = bytes(packed[start:start + stride])
            if key not in keys:
                new_rows.setdefault(key, row)
        if not new_rows:
            return
        end = self._size + len(new_rows)
        self._reserve_points(end)
        self._points[self._size:end] = points[list(new_rows.values())]
        keys.update(new_rows)
        self._size = end

    def _insert_capped_voxels(self, points, candidates) -> None:
        # Keep the best-ranked occupied voxels across the entire scan. A
        # deterministic bottom-k selection makes the result independent of
        # frame order while processing each incoming frame in one batch.
        self._reserve_points(self.max_points)
        existing_keys = tuple(self._voxels)
        existing_rows = np.fromiter(self._voxels.values(), dtype=np.int64, count=len(existing_keys))
        existing_key_array = np.asarray(existing_keys, dtype=np.int64).reshape(-1, 3)
        incoming_keys = np.asarray([key for key, _, _ in candidates], dtype=np.int64).reshape(-1, 3)
        keys = np.concatenate((existing_key_array, incoming_keys), axis=0)
        existing_counts = np.fromiter(
            (self._voxel_counts[key] for key in existing_keys), dtype=np.int64, count=len(existing_keys))
        incoming_counts = np.asarray([count for _, _, count in candidates], dtype=np.int64)
        counts = np.concatenate((existing_counts, incoming_counts))
        ranks = _voxel_hashes(keys)
        limit = self.max_points
        selected = np.argpartition(ranks, limit - 1)[:limit]
        if len(np.unique(ranks[selected])) < limit:
            cutoff = ranks[selected].max()
            lower = np.flatnonzero(ranks < cutoff)
            tied = np.flatnonzero(ranks == cutoff)
            tied_keys = keys[tied]
            tied_order = np.lexsort((tied_keys[:, 2], tied_keys[:, 1], tied_keys[:, 0]))
            selected = np.concatenate((lower, tied[tied_order[:limit - len(lower)]]))

        existing_selected = selected[selected < len(existing_keys)]
        keep_existing = np.zeros(len(existing_keys), dtype=bool)
        keep_existing[existing_selected] = True
        removed_indices = np.flatnonzero(~keep_existing)
        removed_rows = existing_rows[removed_indices]
        for index in removed_indices:
            key = existing_keys[index]
            self._voxels.pop(key)
            self._voxel_counts.pop(key)

        incoming_selected = selected[selected >= len(existing_keys)] - len(existing_keys)
        free_rows = np.concatenate((
            np.arange(self._size, limit, dtype=np.int64),
            removed_rows,
        ))
        for candidate_index, row in zip(incoming_selected, free_rows):
            key, point_index, count = candidates[candidate_index]
            self._voxels[key] = int(row)
            self._voxel_counts[key] = int(count)
            self._points[row] = points[point_index]

        self._size = limit
        self._dropped_points += int(counts.sum() - counts[selected].sum())
        self._cap_reached = True

    @property
    def point_count(self) -> int:
        with self._lock:
            return self._size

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
        if max_points is not None and (
            isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points <= 0
        ):
            raise ValueError("max_points must be a positive integer or None")
        with self._lock:
            if max_points is None or self._size <= max_points:
                return self._points[:self._size].copy()
            indices = np.linspace(0, self._size - 1, int(max_points), dtype=np.int64)
            return self._points[indices]

    def get_points(self, max_points: int | None = None) -> np.ndarray:
        return self.snapshot(max_points=max_points)

    @staticmethod
    def _pcd_lines(points):
        lines = [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z",
            "SIZE 8 8 8",
            "TYPE F F F",
            "COUNT 1 1 1",
            f"WIDTH {len(points)}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {len(points)}",
            "DATA ascii",
        ]
        yield "\n".join(lines) + "\n"
        for point in points:
            yield "%.17g %.17g %.17g\n" % tuple(point)

    def to_pcd(self, max_points: int | None = None) -> str:
        # PCD is the archival path and always includes the complete retained map.
        del max_points
        return "".join(self._pcd_lines(self.snapshot()))

    def export_pcd(self, path: os.PathLike[str] | str, max_points: int | None = None) -> Path:
        del max_points
        target = Path(path)
        points = self.snapshot()
        with target.open("w", encoding="utf-8") as output:
            output.writelines(self._pcd_lines(points))
        return target

    save_pcd = export_pcd

    @classmethod
    def from_pcd(
        cls,
        source: os.PathLike[str] | str,
        voxel_size: float | None = None,
        max_points: int | None = None,
    ) -> "PointCloudMap":
        text = _read_pcd_source(source)
        points = _parse_pcd_ascii(text)
        return cls(voxel_size=voxel_size, points=points, max_points=max_points)

    @classmethod
    def import_pcd(
        cls,
        path: os.PathLike[str] | str,
        voxel_size: float | None = None,
        max_points: int | None = None,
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


def transform_points(points: Any, pose: Sequence[float]) -> np.ndarray:
    """Transform local-frame XYZ points by a planar (x, y, z, yaw) pose."""
    return _transform_points(_as_points(points), pose)


def _inverse_planar_pose(pose):
    x, y, z, yaw = pose
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return (-cosine * x - sine * y, sine * x - cosine * y, -z, -yaw)


def _neighbor_index(target: np.ndarray):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for point-cloud registration") from exc

    # FLANN's randomized tree construction otherwise makes candidate ordering
    # vary between repeated calibration attempts in the same process.
    cv2.setRNGSeed(0)
    return cv2.flann_Index(
        np.ascontiguousarray(target, dtype=np.float32),
        dict(algorithm=1, trees=4),
    )


def _nearest_neighbors(source: np.ndarray, index) -> tuple[np.ndarray, np.ndarray]:
    """Return target indices and squared distances for each source point."""
    indices, distances = index.knnSearch(
        np.ascontiguousarray(source, dtype=np.float32),
        1,
        params=dict(checks=64),
    )
    return indices[:, 0], distances[:, 0]


def _fit_planar_pose(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares SE(2) fit from paired XYZ samples."""
    source_xy = source[:, :2]
    target_xy = target[:, :2]
    source_center = source_xy.mean(axis=0)
    target_center = target_xy.mean(axis=0)
    centered_source = source_xy - source_center
    centered_target = target_xy - target_center
    covariance = centered_source.T @ centered_target
    left, singular_values, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0:
        right[-1, :] *= -1
        rotation = right.T @ left.T
    translation = target_center - rotation @ source_center
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return translation, yaw


def register_planar_frame(
    source_points: Any,
    target_points: Any,
    initial_pose: Sequence[float],
    *,
    max_translation_correction: float = 1.5,
    max_yaw_correction: float = math.radians(45),
) -> tuple[float, float, float, float] | None:
    """Refine a rough ground-plane pose by matching overlapping 3D point clouds.

    The returned pose transforms source points into the target coordinate frame.
    ``None`` means the clouds were too small, degenerate, out of range, or failed
    overlap/residual checks.  The initial pose should come from rough mouse marks.
    """
    started = time.perf_counter()
    attempt = registration_attempt.get()
    source = _as_points(source_points)
    target = _as_points(target_points)
    pose = np.asarray(initial_pose, dtype=np.float64).reshape(-1)
    max_translation_correction = _numeric(max_translation_correction)
    max_yaw_correction = _numeric(max_yaw_correction)
    if pose.size != 4 or not np.isfinite(pose).all():
        raise ValueError("initial_pose must be (x, y, z, yaw) with finite values")
    if max_translation_correction is None or max_translation_correction <= 0:
        raise ValueError("max_translation_correction must be positive and finite")
    if max_yaw_correction is None or max_yaw_correction <= 0:
        raise ValueError("max_yaw_correction must be positive and finite")

    def reject(reason, **details):
        logger.debug(
            "点云精配准 attempt=%s outcome=rejected reason=%s source_points=%d "
            "target_points=%d elapsed_ms=%.1f details=%s",
            attempt, reason, len(source), len(target), (time.perf_counter() - started) * 1000,
            details,
        )

    if len(source) < 30 or len(target) < 30:
        reject("insufficient_input_points", minimum=30)
        return None

    source = voxel_downsample(source, 0.08)
    target = voxel_downsample(target, 0.08)
    if len(source) < 30 or len(target) < 30:
        reject("insufficient_downsampled_points", minimum=30)
        return None
    if len(source) > 4_000:
        source = source[np.linspace(0, len(source) - 1, 4_000, dtype=np.int64)]
    if len(target) > 20_000:
        target = target[np.linspace(0, len(target) - 1, 20_000, dtype=np.int64)]

    target_xy_spread = np.linalg.eigvalsh(np.cov(target[:, :2], rowvar=False))
    if target_xy_spread[-1] < 0.08 or target_xy_spread[0] < 1e-4:
        reject("degenerate_geometry", xy_variance=target_xy_spread.tolist())
        return None

    original_pose = pose.copy()
    current_pose = pose.copy()
    target_z_range = float(np.ptp(target[:, 2]))
    target_index = _neighbor_index(target)
    for iteration in range(1, 36):
        transformed = _transform_points(source, current_pose)
        neighbor_indices, squared_distances = _nearest_neighbors(transformed, target_index)
        distances = np.sqrt(np.maximum(squared_distances, 0.0))
        distance_limit = 0.60 if target_z_range > 0.25 else 0.30
        accepted = distances <= distance_limit
        accepted_count = int(np.count_nonzero(accepted))
        if accepted_count < 30:
            reject("insufficient_correspondences", iteration=iteration,
                   correspondences=accepted_count, distance_limit_m=distance_limit)
            return None

        accepted_indices = np.flatnonzero(accepted)
        # Trimming limits the effect of unmatched walls, clutter and moving objects.
        keep_count = max(30, int(len(accepted_indices) * 0.82))
        if keep_count < len(accepted_indices):
            closest_order = np.argpartition(distances[accepted_indices], keep_count - 1)[:keep_count]
            accepted_indices = accepted_indices[closest_order]
        paired_source = transformed[accepted_indices]
        paired_target = target[neighbor_indices[accepted_indices]]
        translation, delta_yaw = _fit_planar_pose(paired_source, paired_target)
        next_pose = current_pose.copy()
        cosine, sine = math.cos(delta_yaw), math.sin(delta_yaw)
        delta_rotation = np.array([[cosine, -sine], [sine, cosine]])
        next_pose[0:2] = delta_rotation @ current_pose[0:2] + translation
        next_pose[3] = current_pose[3] + delta_yaw
        next_pose[2] += float(np.median(paired_target[:, 2] - paired_source[:, 2]))
        pose_delta = max(
            float(np.linalg.norm(next_pose[:2] - current_pose[:2])),
            abs(next_pose[2] - current_pose[2]),
            abs(math.atan2(math.sin(next_pose[3] - current_pose[3]), math.cos(next_pose[3] - current_pose[3]))),
        )
        current_pose = next_pose
        if pose_delta < 1e-4:
            break

    correction_xy = float(np.linalg.norm(current_pose[:2] - original_pose[:2]))
    correction_yaw = abs(math.atan2(
        math.sin(current_pose[3] - original_pose[3]),
        math.cos(current_pose[3] - original_pose[3]),
    ))
    correction_z = abs(float(current_pose[2] - original_pose[2]))
    if correction_xy > max_translation_correction or correction_yaw > max_yaw_correction or correction_z > 0.35:
        reject("correction_limit", translation_m=round(correction_xy, 3),
               translation_limit_m=max_translation_correction,
               yaw_deg=round(math.degrees(correction_yaw), 2),
               yaw_limit_deg=math.degrees(max_yaw_correction),
               height_m=round(correction_z, 3), height_limit_m=0.35)
        return None

    transformed = _transform_points(source, current_pose)
    _, squared_distances = _nearest_neighbors(transformed, target_index)
    distances = np.sqrt(np.maximum(squared_distances, 0.0))
    inliers = distances <= 0.22
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < 30:
        reject("insufficient_inliers", inliers=inlier_count, minimum=30)
        return None
    median_error = float(np.median(distances[inliers]))
    if median_error > 0.13:
        reject("high_residual", median_error_m=round(median_error, 4), limit_m=0.13)
        return None
    inlier_ratio = inlier_count / len(source)
    if inlier_ratio < 0.15:
        reject("low_inlier_ratio", inliers=inlier_count, ratio=round(inlier_ratio, 4),
               minimum_ratio=0.15)
        return None
    logger.debug(
        "点云精配准 attempt=%s outcome=accepted source_points=%d target_points=%d "
        "iterations=%d inliers=%d inlier_ratio=%.3f median_error_m=%.3f elapsed_ms=%.1f",
        attempt, len(source), len(target), iteration, inlier_count, inlier_ratio,
        median_error, (time.perf_counter() - started) * 1000,
    )
    return tuple(float(value) for value in current_pose)


def _registration_normals(points: np.ndarray, index) -> np.ndarray:
    normals = np.empty_like(points)
    batch_size = 32_768
    for start in range(0, len(points), batch_size):
        batch = slice(start, start + batch_size)
        neighbors, _ = index.knnSearch(
            np.ascontiguousarray(points[batch], dtype=np.float32), 16, params=dict(checks=64))
        centered = points[neighbors]
        centered -= centered.mean(axis=1, keepdims=True)
        eigenvalues, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / 16)
        planar = ((eigenvalues[:, 0] <= 0.12 * eigenvalues[:, 1])
                  & (eigenvalues[:, 1] >= 0.10 * eigenvalues[:, 2])
                  & (eigenvalues[:, 1] > 1e-10)
                  & (eigenvalues[:, 2] <= 0.20 ** 2))
        normals[batch] = np.where(planar[:, None], axes[:, :, 0], 0.0)
    return normals


def _symmetric_plane_matches(source, target, pose, distance_limit):
    source_points, source_index, source_normals = source
    target_points, target_index, target_normals = target
    cosine, sine = math.cos(pose[3]), math.sin(pose[3])
    rotation = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    moved = source_points @ rotation.T + pose[:3]
    moved_normals = source_normals @ rotation.T
    forward_ids, forward_distances = _nearest_neighbors(moved, target_index)
    reverse_ids, reverse_distances = _nearest_neighbors(
        (target_points - pose[:3]) @ rotation, source_index)
    source_ids = np.concatenate((np.arange(len(source_points)), reverse_ids))
    target_ids = np.concatenate((forward_ids, np.arange(len(target_points))))
    distances = np.concatenate((forward_distances, reverse_distances))
    query_normals = moved_normals[source_ids]
    reference_normals = target_normals[target_ids]
    parallel = np.abs(np.einsum("ij,ij->i", query_normals, reference_normals)) >= 0.8
    matched = (distances <= distance_limit ** 2) & parallel
    # Each direction uses the other cloud's surface as the reference plane.
    normals = np.concatenate((reference_normals[:len(moved)], query_normals[len(moved):]))
    return (moved[source_ids[matched]], target_points[target_ids[matched]], normals[matched],
            int(np.count_nonzero(matched[:len(moved)])),
            int(np.count_nonzero(matched[len(moved):])))


def _plane_fit_system(source, target, normals):
    origin = np.mean(source, axis=0)
    xy = source[:, :2] - origin[:2]
    yaw_jacobian = -xy[:, 1] * normals[:, 0] + xy[:, 0] * normals[:, 1]
    radius = max(0.5, float(np.sqrt(np.mean(np.sum(xy ** 2, axis=1)))))
    jacobian = np.column_stack((normals, yaw_jacobian / radius))
    residuals = np.einsum("ij,ij->i", source - target, normals)
    axis = np.argmax(np.abs(normals), axis=1)
    counts = np.bincount(axis, minlength=3)
    # Balance the supporting surface orientations. Limit the influence of tiny groups.
    balance = counts.max() / np.maximum(counts[axis], counts.max() * 0.10)
    robust = 1.0 / np.maximum(1.0, np.abs(residuals) / 0.035)
    weights = np.sqrt(balance * robust)
    return origin, radius, jacobian * weights[:, None], residuals, weights


def refine_planar_alignment(
    source_points: Any,
    target_points: Any,
    initial_pose: Sequence[float],
    *,
    landmark_pairs: tuple[Any, Any] | None = None,
) -> tuple[float, float, float, float] | None:
    """Refine an approximate pose against local surfaces in both point clouds.

    The fit constrains XYZ translation and yaw. Return None when the matched
    geometry does not constrain all four components or has inadequate overlap.
    Paired landmarks can constrain horizontal motion along featureless surfaces.
    """
    alignment = _refine_planar_alignment(
        source_points, target_points, initial_pose, landmark_pairs=landmark_pairs)
    return None if alignment is None else alignment.pose


@dataclass(frozen=True)
class PlanarRegistration:
    pose: tuple[float, float, float, float]
    constrained: bool


def refine_planar_candidate(source_points, target_points, initial_pose) -> PlanarRegistration | None:
    """Refine a selected coarse pose, retaining any poorly observed component."""
    return _refine_planar_alignment(source_points, target_points, initial_pose, allow_weak_axis=True)


def _planar_surface_models(source, target):
    """Build indexed normals for a validated, full-resolution cloud pair."""
    def surface(points):
        index = _neighbor_index(points)
        return points, index, _registration_normals(points, index)

    return surface(source), surface(target)


def _refine_planar_alignment(
    source_points, target_points, initial_pose, *, landmark_pairs=None, allow_weak_axis=False, models=None, on_reject=None,
):
    started = time.perf_counter()
    attempt = registration_attempt.get()
    seed = np.asarray(initial_pose, dtype=np.float64).reshape(-1)
    if seed.size != 4 or not np.isfinite(seed).all():
        raise ValueError("initial_pose must be (x, y, z, yaw) with finite values")
    if models is None:
        source, target = _as_points(source_points), _as_points(target_points)
    else:
        # The prepared pair owns the validated point snapshots used by its indices.
        source, target = models[0][0], models[1][0]

    def reject(reason, **details):
        if on_reject is not None:
            on_reject(reason)
        logger.info("点云结构精配准 attempt=%s outcome=rejected reason=%s source_points=%d "
                    "target_points=%d elapsed_ms=%.1f details=%s",
                    attempt, reason, len(source), len(target),
                    (time.perf_counter() - started) * 1000, details)

    if min(len(source), len(target)) < 30:
        reject("insufficient_input_points")
        return None
    if landmark_pairs is not None:
        source_marks, target_marks = map(_as_points, landmark_pairs)
        if (len(source_marks) < 2 or len(source_marks) != len(target_marks)
                or any(np.max(np.linalg.norm(marks[:, :2] - marks[:, :2].mean(axis=0), axis=1)) < 0.15
                       for marks in (source_marks, target_marks))):
            reject("invalid_landmark_geometry")
            return None

    def fit_system(paired_source, paired_target, normals, pose):
        origin, radius, system, residuals, weights = _plane_fit_system(
            paired_source, paired_target, normals)
        weighted_residuals = residuals * weights
        if landmark_pairs is not None:
            moved = _transform_points(source_marks, pose)[:, :2]
            xy = (moved - origin[:2]) / radius
            jacobian = np.zeros((len(moved), 2, 4))
            jacobian[:, 0, 0] = jacobian[:, 1, 1] = 1
            jacobian[:, 0, 3], jacobian[:, 1, 3] = -xy[:, 1], xy[:, 0]
            # Keep the clicked points soft while making their weight independent
            # of the number of repeated returns on the same surface.
            weight = 0.20 * np.linalg.norm(weights) / math.sqrt(len(moved))
            system = np.vstack((system, weight * jacobian.reshape(-1, 4)))
            weighted_residuals = np.concatenate((
                weighted_residuals, weight * (moved - target_marks[:, :2]).ravel()))
        return origin, radius, system, residuals, weighted_residuals

    if models is None:
        models = _planar_surface_models(source, target)
    pose = seed.copy()
    constrained = False
    minimum_strength = 0.045
    for distance_limit in (0.65, 0.32, 0.16):
        for _ in range(10):
            paired_source, paired_target, normals, forward, reverse = _symmetric_plane_matches(
                *models, pose, distance_limit)
            if min(forward, reverse) < 30:
                reject("too_few_surface_matches", forward=forward, reverse=reverse)
                return None
            origin, radius, system, _, weighted_residuals = fit_system(
                paired_source, paired_target, normals, pose)
            delta, _, _, singular = np.linalg.lstsq(system, -weighted_residuals, rcond=None)
            if singular[1 if allow_weak_axis else -1] < minimum_strength * singular[0]:
                reject("underconstrained_pose", strength=round(float(singular[-1] / singular[0]), 4))
                return None
            constrained = constrained or bool(singular[-1] < minimum_strength * singular[0])
            if constrained:
                # Anchor weak modes to the selected seed, not to the previous
                # iterate: a direction can lose support as correspondences change.
                # The Jacobian rotates about origin, with yaw scaled by radius.
                dyaw = math.remainder(seed[3] - pose[3], math.tau)
                c, s = math.cos(dyaw), math.sin(dyaw)
                rot = np.array([[c, -s], [s, c]])
                prior = np.r_[seed[:2] + rot @ (origin[:2] - pose[:2]) - origin[:2],
                              seed[2] - pose[2], dyaw * radius]
                innovation = -weighted_residuals - system @ prior
                delta = prior + np.linalg.lstsq(system, innovation, rcond=0.08)[0]
            angle = delta[3] / radius
            if max(np.linalg.norm(delta[:3]), abs(angle)) < 1e-4:
                break
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = np.array([[cosine, -sine], [sine, cosine]])
            pose[:2] = origin[:2] + rotation @ (pose[:2] - origin[:2]) + delta[:2]
            pose[2] += delta[2]
            pose[3] += angle
    paired_source, paired_target, normals, forward, reverse = _symmetric_plane_matches(
        *models, pose, 0.16)
    if min(forward, reverse) < 30 or min(forward / len(source), reverse / len(target)) < 0.12:
        reject("insufficient_bidirectional_overlap", forward=forward, reverse=reverse)
        return None
    _, _, system, residuals, _ = fit_system(paired_source, paired_target, normals, pose)
    singular = np.linalg.svd(system, compute_uv=False)
    errors = np.abs(residuals)
    median_error, p90_error = np.quantile(errors, (0.50, 0.90))
    axis = np.argmax(np.abs(normals), axis=1)
    # Check each well-supported surface orientation independently of the floor.
    surface_errors = [float(np.quantile(errors[axis == index], 0.90))
                      for index, count in enumerate(np.bincount(axis, minlength=3)) if count >= 30]
    worst_surface_error = max(surface_errors, default=p90_error)
    final_rank = int(np.count_nonzero(singular >= minimum_strength * singular[0]))
    if (final_rank < (2 if allow_weak_axis else 4) or median_error > 0.045
            or p90_error > 0.09 or worst_surface_error > 0.09):
        reject("insufficient_surface_fit", median_m=round(float(median_error), 4),
               p90_m=round(float(p90_error), 4), worst_surface_m=round(worst_surface_error, 4))
        return None
    if landmark_pairs is not None:
        mark_errors = np.linalg.norm(
            _transform_points(source_marks, pose)[:, :2] - target_marks[:, :2], axis=1)
        if np.max(mark_errors) > 0.18:
            reject("inconsistent_landmarks", max_error_m=round(float(np.max(mark_errors)), 3))
            return None
    if (np.linalg.norm(pose[:2] - seed[:2]) > 1.5 or abs(pose[2] - seed[2]) > 0.35
            or abs(math.remainder(pose[3] - seed[3], math.tau)) > math.radians(45)):
        reject("correction_limit")
        return None
    constrained |= final_rank < 4
    if constrained:
        feature_sets = []
        elevated_sets = []
        for cloud in (source, target):
            sampled = voxel_downsample(cloud, 0.08)
            ground = np.quantile(voxel_downsample(cloud, 0.10)[:, 2], 0.10)
            heights = sampled[:, 2] - ground
            feature_sets.append([sampled[(heights >= lo) & (heights < hi)]
                                 for lo, hi in ((0.055, 0.30), (0.30, math.inf))])
            elevated_sets.append(sampled[heights >= 0.40])
        band_pairs = [(a, b) for a, b in zip(*feature_sets) if min(len(a), len(b)) >= 30]
        level_seed = (*seed[:2], pose[2], seed[3])
        initial, before, after = max((
            (_registration_overlap(_transform_points(a, seed), b, distance_limit=0.18),
             _registration_overlap(_transform_points(a, level_seed), b, distance_limit=0.18),
             _registration_overlap(_transform_points(a, pose), b, distance_limit=0.18))
            for a, b in band_pairs
        ), default=(0.0, 0.0, 0.0))
        band_supported = initial >= 0.39 and after >= max(0.35, 0.85 * before)
        elevated_supported = False
        if not band_supported and min(map(len, elevated_sets)) >= 300:
            elevated_source, elevated_target = elevated_sets
            elevated_before = _registration_overlap(
                _transform_points(elevated_source, level_seed), elevated_target, distance_limit=0.20)
            elevated_after = _registration_overlap(
                _transform_points(elevated_source, pose), elevated_target, distance_limit=0.20)
            coarse_source, coarse_target = (voxel_downsample(cloud, 0.10) for cloud in (source, target))
            overlap = _registration_overlap(_transform_points(coarse_source, pose), coarse_target)
            elevated_supported = (
                _supports_elevated_alignment(overlap, min(before, after), min(elevated_before, elevated_after))
                and elevated_after >= 0.85 * elevated_before
            )
        if (not (band_supported or elevated_supported)
                or np.linalg.norm(pose[:2] - seed[:2]) > 0.15
                or abs(pose[2] - seed[2]) > 0.15
                or abs(math.remainder(pose[3] - seed[3], math.tau)) > math.radians(8)):
            reject("weak_axis_lacks_coarse_support", seed_overlap=round(initial, 3),
                   leveled_seed_overlap=round(before, 3),
                   refined_overlap=round(after, 3), pose=pose.tolist())
            return None
    pose[3] = math.remainder(pose[3], math.tau)
    logger.info("点云结构精配准 attempt=%s outcome=accepted constrained=%s source_points=%d target_points=%d "
                "forward=%d reverse=%d "
                "median_error_m=%.4f p90_error_m=%.4f worst_surface_error_m=%.4f elapsed_ms=%.1f",
                attempt, constrained, len(source), len(target), forward, reverse, median_error, p90_error, worst_surface_error,
                (time.perf_counter() - started) * 1000)
    return PlanarRegistration(tuple(float(value) for value in pose), constrained)


def _registration_occupancy(xy: np.ndarray, half_size: int, cell_size: float) -> np.ndarray:
    pixels = np.rint(xy / cell_size).astype(np.int64) + half_size
    image = np.zeros((2 * half_size + 1, 2 * half_size + 1), dtype=np.float32)
    visible = np.all((pixels >= 0) & (pixels < image.shape[0]), axis=1)
    x, y = pixels[visible].T
    image[y, x] = 1.0
    return image


def _supports_elevated_alignment(overall, band, elevated):
    # Elevated returns alone can align repeated structures in unrelated crops.
    return overall >= 0.54 and band >= 0.30 and elevated >= 0.25


def _registration_overlap(source: np.ndarray, target: np.ndarray, distance_limit=0.25) -> float:
    # Check both directions to penalize accidental matches to small subsets.
    scores = []
    for sample, reference in ((source, target), (target, source)):
        _, squared_distances = _nearest_neighbors(sample, _neighbor_index(reference))
        distances = np.sqrt(np.maximum(squared_distances, 0.0))
        scores.append(float(np.maximum(0.0, 1.0 - distances / distance_limit).mean()))
    return math.sqrt(scores[0] * scores[1])


def _registration_floor_plane(points, center):
    # Fit the floor to the lower envelope so furniture and taller walls do not
    # determine which returns are considered elevated.
    ordered = points[np.argsort(points[:, 2])]
    _, lowest = np.unique(np.floor(ordered[:, :2] / 0.45), axis=0, return_index=True)
    floor_samples = ordered[lowest]
    if len(floor_samples) < 30:
        return None
    floor_xy = floor_samples[:, :2] - center[:2]
    design = np.column_stack((floor_xy, np.ones(len(floor_samples))))
    height = floor_samples[:, 2]
    best_score, best_plane = 0.0, None
    for sample in np.random.default_rng(12).integers(0, len(design), (768, 3)):
        system = design[sample]
        if abs(np.linalg.det(system)) < 0.15:
            continue
        plane = np.linalg.solve(system, height[sample])
        if np.linalg.norm(plane[:2]) > 0.25:
            continue
        residual = height - design @ plane
        score = np.count_nonzero(np.abs(residual) <= 0.065) - 0.8 * np.count_nonzero(residual < -0.12)
        if score > best_score:
            best_score, best_plane = score, plane
    if best_plane is None:
        return None
    inliers = np.abs(height - design @ best_plane) <= 0.065
    if np.count_nonzero(inliers) < max(24, len(floor_samples) * 0.20):
        return None
    plane, _, rank, _ = np.linalg.lstsq(design[inliers], height[inliers], rcond=None)
    # A dominant tabletop can win the vote when the floor is occluded.
    # At the body center the floor cannot be above the robot, apart from fit noise.
    if rank < 3 or np.linalg.norm(plane[:2]) > 0.25 or plane[2] > center[2] + 0.065:
        return None
    return plane


def _above_ground_returns(points, center, plane):
    xy = points[:, :2] - center[:2]
    height_above_ground = points[:, 2] - (xy @ plane[:2] + plane[2])
    return points[(height_above_ground >= _GO2_STANDING_HEIGHT_M) & (height_above_ground <= 1.35)
                  & (np.linalg.norm(xy, axis=1) >= 0.25)]


def _distinctive_raised_returns(elevated):
    if len(elevated) < 30:
        return elevated[:0]
    elevated_xy = np.ascontiguousarray(elevated[:, :2], dtype=np.float32)
    ids, squared_distances = _neighbor_index(elevated_xy).knnSearch(
        elevated_xy, min(32, len(elevated)), params=dict(checks=64))
    # Line-like wall returns provide little evidence for choosing between
    # poses displaced along the wall.
    nearby = squared_distances <= 0.35 ** 2
    count = nearby.sum(axis=1)
    neighbors = elevated_xy[ids]
    mean = (neighbors * nearby[..., None]).sum(axis=1) / count[:, None]
    offsets = (neighbors - mean[:, None, :]) * nearby[..., None]
    eigenvalues = np.linalg.eigvalsh(offsets.transpose(0, 2, 1) @ offsets)
    distinctive = (count >= 6) & (eigenvalues[:, 0] >= 0.20 * eigenvalues[:, 1]) & (eigenvalues[:, 1] > 0)
    return elevated[distinctive]


def _nearby_raised_xy(cloud, center, plane):
    # In odom coordinates the orientation of either body is unknown. Exclude
    # its enclosing radius, without assuming a heading or a left/right setup.
    xy = cloud[:, :2] - center[:2]
    distance = np.linalg.norm(xy, axis=1)
    nearby = cloud[(distance > _GO2_BODY_RADIUS_M) & (distance <= 2.0)]
    return _above_ground_returns(nearby, center, plane)[:, :2]


def _nearby_landmark_support(source_xy, target_xy, centers, pose):
    """Compare occupied patches in a common frame defined by the two centers."""
    cosine, sine = math.cos(pose[3]), math.sin(pose[3])
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    moved = source_xy @ rotation.T + pose[:2]
    moved_center = centers[0][:2] @ rotation.T + pose[:2]
    baseline = centers[1][:2] - moved_center
    length = np.linalg.norm(baseline)
    if length < _MIN_GO2_CENTER_SEPARATION_M:
        return None
    direction = baseline / length
    axes = np.stack((direction, (-direction[1], direction[0])))
    midpoint = moved_center + baseline * 0.5

    def shared_cells(points, peer):
        distance = np.linalg.norm(points - peer, axis=1)
        xy = (points[(distance > _GO2_BODY_RADIUS_M) & (distance <= 2.0)] - midpoint) @ axes.T
        if not len(xy):
            return xy
        _, ids, counts = np.unique(np.rint(xy / 0.15), axis=0, return_inverse=True, return_counts=True)
        return np.column_stack([np.bincount(ids, coord) / counts for coord in xy.T])

    a, b = shared_cells(moved, centers[1][:2]), shared_cells(target_xy, moved_center)
    if min(len(a), len(b)) < 12:
        return None
    scores, counts = [], []
    for queries, reference in ((a, b), (b, a)):
        _, squared = _nearest_neighbors(queries, _neighbor_index(reference))
        distances = np.sqrt(np.maximum(squared, 0.0))
        scores.append(float(np.maximum(0.0, 1.0 - distances / 0.40).mean()))
        counts.append(int(np.count_nonzero(distances <= 0.20)))
    return min(scores), min(counts)


def _prefer_supported_raised_alignment(source, target, centers, candidates, attempt):
    source_center, target_center = map(np.asarray, centers)
    source_voxels, target_voxels = (voxel_downsample(cloud, 0.10) for cloud in (source, target))
    source_plane = _registration_floor_plane(source_voxels, source_center)
    target_plane = _registration_floor_plane(target_voxels, target_center)
    if source_plane is None or target_plane is None:
        return candidates
    source_structure = _distinctive_raised_returns(_above_ground_returns(source_voxels, source_center, source_plane))
    target_structure = _distinctive_raised_returns(_above_ground_returns(target_voxels, target_center, target_plane))
    if min(len(source_structure), len(target_structure)) < 30:
        return candidates

    scores = []
    supported_cells = []
    for pose in candidates:
        moved = _transform_points(source_structure, pose)
        moved_center = _transform_points(source_center[None, :], pose)[0]
        source_returns = moved[np.linalg.norm(moved[:, :2] - target_center[:2], axis=1) >= 0.25]
        target_returns = target_structure[np.linalg.norm(target_structure[:, :2] - moved_center[:2], axis=1) >= 0.25]
        if min(len(source_returns), len(target_returns)) < 30:
            return candidates
        direction_scores, direction_cells = [], []
        for points, reference in ((source_returns, target_returns), (target_returns, source_returns)):
            _, squared_distances = _nearest_neighbors(points, _neighbor_index(reference))
            distances = np.sqrt(np.maximum(squared_distances, 0.0))
            direction_scores.append(float(np.maximum(0.0, 1.0 - distances / 0.20).mean()))
            matched_xy = points[distances <= 0.12, :2]
            direction_cells.append(len(np.unique(np.floor(matched_xy / 0.20), axis=0)))
        scores.append(direction_scores)
        supported_cells.append(direction_cells)

    scores = np.asarray(scores)
    best = scores[0]
    # Require agreement with the overall geometry and corroboration from both views.
    # Keep alternatives with comparable support or too little shared structure.
    if min(best) < 0.15 or min(supported_cells[0]) < 12:
        return candidates
    weaker = np.all(best - scores[1:] >= np.maximum(0.03, best * 0.15), axis=1)
    kept = [0, *(i for i, discard in enumerate(weaker, start=1) if not discard)]
    if len(kept) > 1:
        # Global 3-D structure remains a guard against matching different
        # objects with a similar footprint in the common near field.
        a = _nearby_raised_xy(source, source_center, source_plane)
        b = _nearby_raised_xy(target, target_center, target_plane)
        local = [_nearby_landmark_support(a, b, (source_center, target_center), candidates[i])
                 for i in kept]
        if all(support is not None for support in local):
            order = sorted(range(len(kept)), key=lambda j: local[j][0], reverse=True)
            j, runner_up = order[:2]
            score, cells = local[j]
            if (j != 0 and cells >= 12 and score >= 0.50 and score - local[runner_up][0] >= 0.08
                    and np.prod(scores[kept[j]]) >= np.prod(best)
                    and np.all(np.asarray(supported_cells[kept[j]]) >= supported_cells[0])):
                kept.insert(0, kept.pop(j))
        logger.debug("点云近场复核 attempt=%s support=%s", attempt, local)
    logger.info("点云离地结构复核 attempt=%s order=%s total=%d directional_scores=%s supported_cells=%s",
                attempt, kept, len(candidates), scores.round(3).tolist(), supported_cells)
    return [candidates[i] for i in kept]


def _registration_distance_likelihood(cv2, source_xy, target_xy):
    """Score occupied cells by their distance to the nearest return in both views."""
    cell_size = 0.08
    max_grid_side = 512
    origin = np.minimum(source_xy.min(axis=0), target_xy.min(axis=0))
    extent = np.maximum(source_xy.max(axis=0), target_xy.max(axis=0)) - origin
    # Keep the physical scale fixed. Far outliers must not coarsen all grid cells.
    if np.any(extent >= cell_size * (max_grid_side - 2)):
        return None
    source_cells = np.unique(np.rint((source_xy - origin) / cell_size).astype(np.int64), axis=0)
    target_cells = np.unique(np.rint((target_xy - origin) / cell_size).astype(np.int64), axis=0)
    grid_shape = np.maximum(source_cells.max(axis=0), target_cells.max(axis=0)) + 1
    scores = []
    for queries, occupied_cells in ((source_cells, target_cells), (target_cells, source_cells)):
        image = np.ones(grid_shape, dtype=np.uint8)
        image[tuple(occupied_cells.T)] = 0
        distance = cv2.distanceTransform(image, cv2.DIST_L2, 5)
        nearest = distance[tuple(queries.T)] * cell_size
        # Use observed endpoints only. Empty grid cells carry no free-space evidence.
        scores.append(float(np.exp(-0.5 * (nearest / 0.12) ** 2).mean()))
    return math.sqrt(scores[0] * scores[1])


def _registration_seeds(cv2, source_xy, target_xy, limit):
    source_center = np.median(source_xy, axis=0)
    target_center = np.median(target_xy, axis=0)
    source_xy = source_xy - source_center
    target_xy = target_xy - target_center
    source_radius = float(np.quantile(np.linalg.norm(source_xy, axis=1), 0.99))
    target_radius = float(np.quantile(np.linalg.norm(target_xy, axis=1), 0.99))
    cell_size = max(0.12, source_radius / 64, target_radius / 64)
    source_half = math.ceil(source_radius / cell_size) + 1
    target_half = math.ceil(target_radius / cell_size) + 1
    target_image = _registration_occupancy(target_xy, target_half, cell_size)
    padding = 2 * source_half
    # Pad for every partial overlap, including a source edge meeting a target edge.
    target_image = np.pad(target_image, padding)
    target_image = cv2.GaussianBlur(target_image, (5, 5), 0.9)

    candidates = []
    exclusion_cells = max(2, math.ceil(0.40 / cell_size))
    for yaw in np.linspace(-math.pi, math.pi, 72, endpoint=False):
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        template = _registration_occupancy(source_xy @ rotation.T, source_half, cell_size)
        occupied = np.count_nonzero(template)
        if occupied < 12:
            continue
        overlap = cv2.matchTemplate(target_image, template, cv2.TM_CCORR)
        for _ in range(3):
            _, score, _, (px, py) = cv2.minMaxLoc(overlap)
            if score <= 0:
                break
            offset = (np.array([px, py]) + source_half - target_half - padding) * cell_size
            candidates.append((float(score) / math.sqrt(occupied), yaw, offset))
            overlap[max(0, py - exclusion_cells):py + exclusion_cells + 1,
                    max(0, px - exclusion_cells):px + exclusion_cells + 1] = 0

    seeds = []
    for _score, yaw, offset in sorted(candidates, key=lambda item: item[0], reverse=True):
        if any(np.linalg.norm(offset - existing_offset) <= max(0.40, 2 * cell_size)
               and abs(math.remainder(yaw - existing_yaw, math.tau)) <= math.radians(10)
               for existing_yaw, existing_offset in seeds):
            continue
        seeds.append((yaw, offset))
        if len(seeds) == limit:
            break
    poses = []
    for yaw, offset in seeds:
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotated_center = np.array([
            cosine * source_center[0] - sine * source_center[1],
            sine * source_center[0] + cosine * source_center[1],
        ])
        x, y = target_center + offset - rotated_center
        poses.append((x, y, yaw))
    return poses, max(0.60, 3 * cell_size)


@dataclass(frozen=True)
class _LayeredSearch:
    # Lattice peaks: (score, heading index, dx, dy); public-to-the-solver
    # peaks: (score, x in metres, y in metres, yaw in radians).
    peaks: tuple
    complete: bool
    nodes: int


def _translation_max_pyramid(field: np.ndarray, width: int) -> list[np.ndarray]:
    """Entry [y,x] bounds the square anchored at (x,y) with side 2**level."""
    levels = [field]
    stride = 1
    while stride < width:
        prev = levels[-1]
        nxt = prev.copy()
        np.maximum(nxt[:-stride, :], prev[stride:, :], out=nxt[:-stride, :])
        np.maximum(nxt[:, :-stride], prev[:, stride:], out=nxt[:, :-stride])
        np.maximum(nxt[:-stride, :-stride], prev[stride:, stride:], out=nxt[:-stride, :-stride])
        levels.append(nxt)
        stride *= 2
    return levels


def _layered_lattice_modes(fields, queries, angles, cell, width, budget, *, limit=4):
    """Best-first translation search on a finite grid, NOT a continuous SE(2) bound.

    queries[h][l] are unique occupied source cells for heading h and height
    layer l, in target image coordinates, shifted by an integer (dx,dy).
    The caller leaves a margin for the complete translation window in fields.
    Each leaf scores the minimum of the two layer means. A block's score uses
    each queried cell's maximum over all shifts in that block; both mean and
    minimum are monotone, so no descendant can exceed that upper bound.
    """
    if width < 2 or width & (width - 1) or budget < len(angles):
        return _LayeredSearch((), False, 0)
    levels = [_translation_max_pyramid(f, width) for f in fields]
    top = len(levels[0]) - 1
    heap = []
    peaks = []
    nodes = 0
    floor = 0.45  # seed proposal gate only: not a registration acceptance threshold

    def push(h, x, y, level):
        nonlocal nodes
        nodes += 1
        means = (pyramid[level][qy + y, qx + x].mean() / 255.0
                 for pyramid, (qx, qy) in zip(levels, queries[h]))
        bound = min(means)
        if bound >= floor:
            heapq.heappush(heap, (-bound, level, h, x, y))

    for h in range(len(angles)):
        push(h, -width // 2, -width // 2, top)
    while heap:
        neg_score, level, h, x, y = heapq.heappop(heap)
        if -neg_score < floor:
            break
        # A whole branch in a stored mode's suppression neighbourhood is
        # already represented. The farthest point of a box is a corner.
        far_x, far_y = x + (1 << level) - 1, y + (1 << level) - 1
        if any(abs(math.remainder(angles[h] - angles[oh], math.tau)) <= math.radians(10) + 1e-12
               and cell * math.hypot(max(abs(x-ox), abs(far_x-ox)),
                                     max(abs(y-oy), abs(far_y-oy))) <= 0.40
               for _, oh, ox, oy in peaks):
            continue
        if level == 0:
            if not peaks:
                floor = max(floor, -neg_score - 0.055)
            peaks.append((-neg_score, h, x, y))
            if len(peaks) > limit:
                # Too many competitive modes: do not return a truncated "winner".
                return _LayeredSearch((), False, nodes)
            continue
        if nodes + 4 > budget:
            return _LayeredSearch((), False, nodes)
        half = 1 << (level - 1)
        for dx, dy in ((0, 0), (half, 0), (0, half), (half, half)):
            push(h, x + dx, y + dy, level - 1)
    return _LayeredSearch(tuple(peaks), True, nodes)


def _layered_registration_search(cv2, bands, *, width=32, budget=12000):
    """Propose modes for jointly aligned low/high off-floor returns.

    Search is limited to 72 headings and width integer translations/axis
    around the height-layer medians. Target image margins include every legal
    source query. The search objective is for the sampled, rasterized returns,
    not for every point in the scene or for continuous pose.
    """
    if not 2 <= width <= 64 or width & (width - 1):
        raise ValueError("translation width must be a power of two in [2,64]")
    if len(bands) != 2 or any(min(len(a), len(b)) < 30 for _, a, b in bands):
        return _LayeredSearch((), False, 0)
    cell = 0.12
    max_radius = 8.0
    # Equal influence for each height layer irrespective of return density.
    source_center, target_center = (
        np.mean([np.median(layer[i][:, :2], axis=0) for layer in bands], axis=0)
        for i in (1, 2)
    )
    half = math.ceil(max_radius / cell) + width // 2 + 2
    side = 2 * half + 1
    fields, sources = [], []
    for _, source, target in bands:
        sxy = source[:, :2] - source_center
        txy = target[:, :2] - target_center
        sxy = sxy[np.linalg.norm(sxy, axis=1) <= max_radius]
        txy = txy[np.max(np.abs(txy), axis=1) <= (half - 1) * cell]
        targets = np.unique(np.rint(txy / cell).astype(np.int32), axis=0) + half
        # One vote per occupied patch, not per height return or duplicated beam.
        if not len(sxy):
            return _LayeredSearch((), False, 0)
        _, ids = np.unique(np.rint(sxy / cell), axis=0, return_index=True)
        if min(len(ids), len(targets)) < 30:
            return _LayeredSearch((), False, 0)
        sources.append(_registration_sample(sxy[ids], 320))
        raster = np.ones((side, side), dtype=np.uint8)
        raster[targets[:, 1], targets[:, 0]] = 0
        distances = cv2.distanceTransform(raster, cv2.DIST_L2, 5)
        fields.append(np.rint(255 * np.exp(-0.5 * (distances * cell / 0.15) ** 2)).astype(np.uint8))
    angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    rotations = [np.array(((math.cos(a), -math.sin(a)), (math.sin(a), math.cos(a)))) for a in angles]
    queries = []
    for rotation in rotations:
        cells = [np.unique(np.rint(points @ rotation.T / cell).astype(np.int32), axis=0) + half
                 for points in sources]
        queries.append([(q[:, 0], q[:, 1]) for q in cells])
    result = _layered_lattice_modes(fields, queries, angles, cell, width, budget)
    poses = []
    for score, h, x, y in result.peaks:
        offset = np.array([x, y]) * cell
        tx, ty = target_center + offset - rotations[h] @ source_center
        poses.append((float(score), float(tx), float(ty), float(angles[h])))
    return _LayeredSearch(tuple(poses), result.complete, result.nodes)


def _reciprocal_layered_seeds(cv2, layers, source, target):
    """Suggest extra high-band ICP starts only when independently found both ways."""
    def strong(search):
        # Soft raster support across each layer; not a probability of a correct pose.
        return search.complete and search.peaks and search.peaks[0][0] >= 0.70

    forward = _layered_registration_search(cv2, layers)
    if not strong(forward):
        return []
    reverse = _layered_registration_search(cv2, [(name, b, a) for name, a, b in layers])
    if not strong(reverse):
        return []

    anchors = [np.array([[*np.median(cloud[:, :2], axis=0), 0.]]) for cloud in (source, target)]

    def cycle_error(anchor, a, b):
        return np.linalg.norm(_transform_points(_transform_points(anchor, a), b) - anchor)

    seeds = []
    for _, x, y, yaw in forward.peaks:
        pose = (x, y, 0., yaw)
        for _, rx, ry, ryaw in reverse.peaks:
            if abs(math.remainder(yaw + ryaw, math.tau)) > math.radians(10):
                continue
            inverse_match = (rx, ry, 0., ryaw)
            if max(cycle_error(anchors[0], pose, inverse_match),
                   cycle_error(anchors[1], inverse_match, pose)) <= 0.40:
                seeds.append((x, y, yaw))
                break
    logger.debug("点云双高度层搜索 attempt=%s forward_nodes=%d reverse_nodes=%d seeds=%d",
                 registration_attempt.get(), forward.nodes, reverse.nodes, len(seeds))
    return seeds


def _registration_sample(points, limit):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit, dtype=np.int64)]


def _project_registration_structure(points, heights):
    # A broad ground sample makes the ground-relative height cutoff and dZ usable.
    if np.count_nonzero(np.abs(heights) <= 0.04) < max(30, len(points) * 0.20):
        return np.empty((0, 3))
    structure = points[heights >= 0.055].copy()
    structure[:, 2] = 0.0
    return _registration_sample(voxel_downsample(structure, 0.10), 2400)


def _new_localization_structure(before_voxels, after_voxels, raw_before):
    """Test absence against the whole prior observation, never the ICP work sample."""
    ground = float(np.quantile(before_voxels[:, 2], 0.10))
    elevated = after_voxels[after_voxels[:, 2] > ground + 0.10]
    if not len(elevated):
        return elevated

    import cv2
    previous = _as_points(raw_before)
    # Missing even one close old neighbour creates *positive* evidence here.
    # Use a single exact-search KD tree rather than approximate 64-check ICP
    # queries. Center before the float32 lookup; measure the returned pair
    # separation in the original float64 coordinates.
    origin = np.median(before_voxels, axis=0)
    index = cv2.flann_Index(np.ascontiguousarray(previous - origin, dtype=np.float32),
                            dict(algorithm=4, leaf_max_size=16))  # FLANN KDTreeSingle
    new = np.zeros(len(elevated), dtype=bool)
    for start in range(0, len(elevated), 32768):
        batch = elevated[start:start + 32768]
        ids, _ = index.knnSearch(np.ascontiguousarray(batch - origin, dtype=np.float32),
                                 1, params=dict(checks=-1))
        delta = batch - previous[ids[:, 0]]
        new[start:start + len(batch)] = np.einsum("ij,ij->i", delta, delta) >= 0.16**2
    return voxel_downsample(elevated[new], 0.075)


def localize_planar_candidates(
    source_before: Any,
    target_before: Any,
    source_after: Any,
    target_after: Any,
    candidates: Sequence[Sequence[float]],
) -> tuple[float, float, float, float] | None:
    """Resolve a source-to-target pose using shared structure revealed by movement.

    The before and after scans must use the same registered frame per device.
    The motion changes coverage, while the transform between registered frames
    remains fixed. Return None without enough new evidence to pick a candidate.
    """
    started = time.perf_counter()
    attempt = registration_attempt.get()

    def finish(reason, result=None, **details):
        logger.info(
            "点云移动定位 attempt=%s outcome=%s reason=%s elapsed_ms=%.1f details=%s",
            attempt, "accepted" if result is not None else "rejected", reason,
            (time.perf_counter() - started) * 1000, details,
        )
        return result

    if len(candidates) < 2:
        return finish("insufficient_candidates")
    before_source, before_target, after_source, after_target = (
        voxel_downsample(points, 0.05)
        for points in (source_before, target_before, source_after, target_after)
    )
    if min(map(len, (before_source, before_target, after_source, after_target))) < 30:
        return finish("insufficient_input_points")

    new_source = _new_localization_structure(before_source, after_source, source_before)
    new_target = _new_localization_structure(before_target, after_target, target_before)
    # Subsampling is a work bound for fitting/scoring, not evidence that an
    # unselected return was absent before the move.
    after_source = _registration_sample(after_source, 12_000)
    after_target = _registration_sample(after_target, 12_000)
    evidence = []
    for points, reference, reverse in ((new_source, after_target, False),
                                       (new_target, after_source, True)):
        if len(points) >= 30:
            evidence.append((_registration_sample(points, 12_000), _neighbor_index(reference), reverse))
    if not evidence:
        return finish("no_new_structure", source_points=len(new_source), target_points=len(new_target))

    def support(pose):
        x, y, z, yaw = pose
        cosine, sine = math.cos(yaw), math.sin(yaw)
        inverse = (-cosine * x - sine * y, sine * x - cosine * y, -z, -yaw)
        scores, supported = [], 0
        for points, index, reverse in evidence:
            moved = _transform_points(points, inverse if reverse else pose)
            _, squared = _nearest_neighbors(moved, index)
            distances = np.sqrt(np.maximum(squared, 0.0))
            scores.append(float(np.maximum(0.0, 1.0 - distances / 0.18).mean()))
            # Count occupied ground cells so a narrow vertical column cannot
            # decide the pose merely by supplying many Z samples.
            inliers = points[distances <= 0.10, :2]
            supported += len(np.unique(np.floor(inliers / 0.15), axis=0))
        return sum(scores) / len(scores), supported

    ranked = []
    for number, seed in enumerate(candidates[:4], 1):
        refined = refine_planar_alignment(after_source, after_target, seed)
        score, cells = support(refined if refined is not None else seed)
        logger.debug(
            "点云移动定位候选 attempt=%s candidate=%d score=%.3f supported_cells=%d refined=%s",
            attempt, number, score, cells, refined is not None,
        )
        ranked.append((score, cells, refined))
    ranked.sort(reverse=True, key=lambda item: item[0])
    (score, cells, pose), (runner_up, _, _) = ranked[:2]
    if score < 0.35 or cells < 4:
        return finish("weak_new_structure", score=round(score, 3), supported_cells=cells)
    if score - runner_up < max(0.12, score * 0.15):
        return finish("ambiguous_new_structure", score=round(score, 3), runner_up=round(runner_up, 3))
    if pose is None:
        return finish("refinement_failed", score=round(score, 3))
    pose = refine_planar_alignment(source_after, target_after, pose)
    if pose is None:
        return finish("full_resolution_refinement_failed", score=round(score, 3))
    full_score, full_cells = support(pose)
    if full_score < 0.35 or full_cells < 4 or full_score - runner_up < max(0.12, full_score * 0.15):
        return finish("refinement_lost_motion_support", score=round(full_score, 3),
                      runner_up=round(runner_up, 3), supported_cells=full_cells)
    return finish("new_structure", pose, score=round(full_score, 3), runner_up=round(runner_up, 3),
                  supported_cells=full_cells, pose=pose)


def estimate_planar_frame(
    source_points: Any, target_points: Any,
) -> tuple[float, float, float, float] | None:
    """Return a source-to-target pose only when the strongest match is unique."""
    candidates = estimate_planar_candidates(source_points, target_points)
    return candidates[0] if len(candidates) == 1 else None


def _singleton_elevated_patches(points):
    """Deterministically thin elevated returns by Euclidean distance, not shared grid cells."""
    height = points[:, 2] - np.quantile(points[:, 2], .10)
    raised = points[(height >= .30 - 1e-9) & (height <= 1.60 + 1e-9)]
    if len(raised) < 30:
        return None
    # Centroid-relative sorting and physical balls avoid voting by an odom grid's phase.
    centered = raised - np.mean(raised, axis=0)
    order = np.argsort(np.round(np.einsum('ij,ij->i', centered, centered), 10), kind='stable')
    keys = np.floor(centered / .10).astype(np.int64).tolist()
    coords = centered.tolist()
    bins, chosen = {}, []
    for i in order:
        x, y, z = coords[i]
        ix, iy, iz = keys[i]
        if any((x-u)**2 + (y-v)**2 + (z-w)**2 < .10**2 - 1e-12
               for dx, dy, dz in _NEARBY_BINS
               for u, v, w in bins.get((ix+dx, iy+dy, iz+dz), ())):
            continue
        bins.setdefault((ix, iy, iz), []).append((x, y, z))
        chosen.append(i)
        if len(chosen) > 4096:  # Cap the downstream exact neighbour search; never veto on overflow.
            return None
    return raised[chosen] if len(chosen) >= 30 else None


_NEARBY_BINS = tuple((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1))


def _without_sparse_tail(points):
    """Remove one high-leverage tail; do not challenge ill-defined axes or tied boundaries."""
    xy = points[:, :2] - np.mean(points[:, :2], axis=0)
    variance, axes = np.linalg.eigh(xy.T @ xy / len(xy))
    if variance[1] < 1e-6 or variance[1] - variance[0] < .10 * variance[1]:
        return None
    along = xy @ axes[:, 1] / math.sqrt(variance[1])
    skew = float(np.mean(along ** 3))
    if abs(skew) < .05:
        return None
    along *= math.copysign(1., skew)
    kept = along <= np.quantile(along, .90)
    return points[kept] if .85 <= np.mean(kept) <= .95 else None


def _unstable_visibility_singleton(source, target, pose, centers, solve, *, conflicting=None):
    """Veto only a weak singleton contradicted by one independent cropped-view solve."""
    if min(len(source), len(target)) < 30 or max(len(source), len(target)) > 100_000:
        return False
    a, b = map(_singleton_elevated_patches, (source, target))
    if a is None or b is None:
        return False
    import cv2
    origin = b.mean(axis=0)
    a = np.ascontiguousarray(_transform_points(a, pose) - origin, dtype=np.float32)
    b = np.ascontiguousarray(b - origin, dtype=np.float32)
    da, ib = cv2.batchDistance(a, b, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    db, ia = cv2.batchDistance(b, a, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    mutual = (ia.ravel()[ib.ravel()] == np.arange(len(a))) & (da.ravel() <= .15)
    votes = np.count_nonzero(mutual) / math.sqrt(len(a) * len(b))
    ca, cb = np.mean(da <= .12), np.mean(db <= .12)
    harmonic = 2 * ca * cb / (ca + cb) if ca + cb else 0.
    if votes >= .15 or harmonic >= .25:
        return False
    cropped_a, cropped_b = map(_without_sparse_tail, (source, target))
    if cropped_a is None or cropped_b is None:
        return False
    # The callback is the raw estimator, never this wrapper. A missing or ambiguous
    # result isn't counterevidence; the challenge pose is never returned as a replacement.
    token = registration_attempt.set(f"{registration_attempt.get()}:visibility")
    try:
        other = solve(cropped_a, cropped_b, robot_centers=centers)
    finally:
        registration_attempt.reset(token)
    if len(other) != 1:
        return False
    anchor = np.asarray([centers[0]], dtype=np.float64)
    p = _transform_points(anchor, pose)[0, :2]
    q = _transform_points(anchor, other[0])[0, :2]
    displacement = np.linalg.norm(p-q)
    angle = abs(math.remainder(pose[3] - other[0][3], math.tau))
    if displacement > .25 and angle > math.radians(8):
        logger.info("点云位置估算 attempt=%s outcome=rejected_unstable_singleton "
                    "mutual=%.3f coverage=%.3f center_m=%.3f yaw_deg=%.2f",
                    registration_attempt.get(), votes, harmonic, displacement, math.degrees(angle))
        if conflicting is not None:
            conflicting.extend((pose, other[0]))
        return True
    return False


def estimate_planar_candidates(
    source_points: Any, target_points: Any, *,
    robot_centers: tuple[Sequence[float], Sequence[float]] | None = None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Return up to four plausible source-to-target poses ordered by match score.

    Coarse searches use several height bands so a dense floor or taller objects
    seen by only one device cannot suppress lower shared features. A projected
    structure search can match the same walls observed at different heights.
    Multiple poses represent distinct matches with similar geometric support.
    When supplied, robot_centers are the source and target Go2 body centers in
    their respective cloud frames. For distinct robots, reject overlapping
    bodies. When coverage differs substantially, use the smaller cloud as
    the query. Matches with insufficient surface constraints can be shown as
    coarse candidates. Do not auto-confirm a weak singleton that changes substantially
    after removing one sparse tail from both robots' observations.
    """
    return _estimate_pair(source_points, target_points, robot_centers, review=False).poses


@dataclass(frozen=True)
class PlanarPosePreview:
    """Source-to-target transforms; provisional poses may only be inspected."""
    poses: tuple[tuple[float, float, float, float], ...]
    provisional: bool = False
    reason: str = ""


def estimate_planar_preview(source_points, target_points, *, robot_centers=None) -> PlanarPosePreview:
    """Like the strict estimator, but expose weak measured fits separately for marking.

    No position is invented when the scans lack shared non-floor structure.
    An odometry-frame transform is not the displacement between two bodies.
    """
    return _estimate_pair(source_points, target_points, robot_centers, review=True)


def _estimate_pair(source_points, target_points, centers, *, review):
    source, target = _as_points(source_points), _as_points(target_points)
    evidence = [] if review else None
    kwargs = {"review_seeds": evidence} if review else {}
    candidates = _estimate_planar_candidates_raw(source, target, robot_centers=centers, **kwargs)
    if not candidates:
        return (PlanarPosePreview(tuple(evidence), True, "underconstrained") if evidence
                else PlanarPosePreview((), reason="insufficient_evidence"))
    from lidar_relief import suggest

    allowed = None if centers is None else lambda p: go2_centers_separated(p, *centers)
    candidates = tuple(suggest(source, target, candidates, allowed=allowed))
    if centers is not None and len(candidates) == 1:
        # The two incompatible fits are useful overlays, but neither vindicates
        # the other. Do not allow them back into the strict result.
        conflict = [] if review else None
        if _unstable_visibility_singleton(source, target, candidates[0], centers,
                                         _estimate_planar_candidates_raw, conflicting=conflict):
            return PlanarPosePreview(tuple(conflict or ()), bool(conflict), "unstable_singleton")
    return PlanarPosePreview(candidates)


def _reviewable_raised_fits(source, target, centers, poses):
    """Rank rejected *underconstrained* ICP seeds by actual shared off-floor returns."""
    if not poses:
        return []
    clouds = []
    for i, points in enumerate((source, target)):
        # A coordinate origin is not a body center when a device did not record one.
        origin = (np.asarray(centers[i]) if centers is not None
                  else np.r_[np.median(points[:, :2], axis=0), points[:, 2].max()])
        plane = _registration_floor_plane(points, origin)
        if plane is None:
            return []
        height = points[:, 2] - ((points[:, :2] - origin[:2]) @ plane[:2] + plane[2])
        mask = (height >= .20) & (height <= 1.60)
        if centers is not None:
            mask &= np.linalg.norm(points[:, :2] - origin[:2], axis=1) > _GO2_BODY_RADIUS_M
        raised = _registration_sample(points[mask], 2400)
        if len(raised) < 30:
            return []
        clouds.append((raised, _neighbor_index(raised)))
    ranked = []
    for pose in poses:
        votes = []
        for i, transform in enumerate((pose, _inverse_planar_pose(pose))):
            points = clouds[i][0]
            moved = _transform_points(points, transform)
            # Also exclude the *other* body before counting shared surroundings.
            if centers is not None:
                moved = moved[np.linalg.norm(moved[:, :2] - np.asarray(centers[1-i])[:2], axis=1)
                              > _GO2_BODY_RADIUS_M]
            if not len(moved):
                break
            _, d2 = _nearest_neighbors(moved, clouds[1-i][1])
            distance = np.sqrt(np.maximum(0., d2))
            xy = moved[distance <= .18, :2]
            if len(xy) < 12:
                break
            cells = np.unique(np.floor((xy - xy.mean(axis=0)) / .25), axis=0)
            if len(cells) < 6 or np.linalg.eigvalsh(np.cov(cells.T))[0] * .25**2 < .02:
                break
            votes.append(float(np.maximum(0., 1. - distance/.25).mean()))
        if len(votes) == 2 and min(votes) >= .10:
            ranked.append((min(votes), pose))
    return [pose for _, pose in sorted(ranked, key=lambda item: -item[0])[:4]]


def _estimate_planar_candidates_raw(full_source, full_target, *, robot_centers=None, review_seeds=None):
    """Search already validated arrays without a recursive visibility check."""
    started = time.perf_counter()
    attempt = registration_attempt.get()
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for point-cloud registration") from exc

    source = voxel_downsample(full_source, 0.10)
    target = voxel_downsample(full_target, 0.10)
    # Directed nearest-neighbor fits favor the better covered search surface.
    # Small coverage differences alone do not justify changing direction.
    swapped = robot_centers is not None and len(target) < 0.80 * len(source)
    if swapped:
        full_source, full_target = full_target, full_source
        source, target = target, source
        robot_centers = robot_centers[::-1]
        logger.debug("点云位置估算 attempt=%s using_smaller_query source_points=%d target_points=%d",
                     attempt, len(source), len(target))
    overlapping_bodies = 0

    def overlaps_bodies(pose):
        nonlocal overlapping_bodies
        if robot_centers is None or go2_centers_separated(pose, *robot_centers):
            return False
        overlapping_bodies += 1
        return True

    if min(len(source), len(target)) < 30:
        logger.info(
            "点云位置估算 attempt=%s outcome=rejected reason=insufficient_downsampled_points "
            "source_points=%d target_points=%d minimum=30 elapsed_ms=%.1f",
            attempt, len(source), len(target), (time.perf_counter() - started) * 1000,
        )
        return ()
    for role, points in (("source", source), ("target", target)):
        spread = np.linalg.eigvalsh(np.cov(points[:, :2], rowvar=False))
        if spread[0] < 1e-4 or spread[1] < 0.08:
            logger.info(
                "点云位置估算 attempt=%s outcome=rejected reason=degenerate_geometry "
                "cloud=%s points=%d xy_variance=%s elapsed_ms=%.1f",
                attempt, role, len(points), spread.tolist(), (time.perf_counter() - started) * 1000,
            )
            return ()

    source_ground = float(np.quantile(source[:, 2], 0.10))
    target_ground = float(np.quantile(target[:, 2], 0.10))
    dz = target_ground - source_ground
    source = _registration_sample(source, 4500)
    target = _registration_sample(target, 6500)
    # Sample each band independently to retain sparse edges and obstacles.
    source_bands = voxel_downsample(full_source, 0.08)
    target_bands = voxel_downsample(full_target, 0.08)
    source_heights = source_bands[:, 2] - source_ground
    target_heights = target_bands[:, 2] - target_ground
    bands = []
    occupied_layers = []
    for band, low, high in (("low", 0.055, 0.30), ("high", 0.30, math.inf)):
        source_band = source_bands[(source_heights >= low) & (source_heights < high)]
        target_band = target_bands[(target_heights >= low) & (target_heights < high)]
        if min(len(source_band), len(target_band)) >= 30:
            occupied_layers.append((band, source_band, target_band))
            bands.append((band, _registration_sample(source_band, 2400),
                          _registration_sample(target_band, 3500)))
        else:
            logger.debug(
                "点云高度段 attempt=%s band=%s outcome=skipped reason=insufficient_points "
                "source_points=%d target_points=%d",
                attempt, band, len(source_band), len(target_band),
            )

    joint_seeds = _reciprocal_layered_seeds(cv2, occupied_layers, source, target)
    weakest_band = {}
    joint_fit_supported = False
    searches = [*bands, ("all", source, target)]
    source_center = np.median(source[:, :2], axis=0)

    def band_overlaps(pose):
        return [_registration_overlap(_transform_points(a, pose), b, distance_limit=0.18)
                for _, a, b in bands]

    def height_band_overlap(pose):
        return max(band_overlaps(pose), default=0.0)

    refined = []
    seed_count = refined_count = 0
    best_overlap = best_feature_overlap = 0.0
    for band, search_source, search_target in searches:
        search_started = time.perf_counter()
        refined_before = refined_count
        passed_before = len(refined)
        seeds, translation_limit = _registration_seeds(
            cv2, search_source[:, :2], search_target[:, :2], limit=6)
        original_seed_count = len(seeds)
        if band == "high":
            seeds.extend(joint_seeds)
        if band == "all":
            # Include near-zero transforms as hypotheses. Registered clouds
            # from different robots can use independent odometry origins.
            seeds.insert(0, (0.0, 0.0, 0.0))
        seed_count += len(seeds)
        for index, (x, y, yaw) in enumerate(seeds):
            joint_start = band == "high" and index >= original_seed_count
            pose = register_planar_frame(
                search_source, search_target, (x, y, dz, yaw),
                max_translation_correction=translation_limit,
                max_yaw_correction=math.radians(16),
            )
            if pose is None:
                continue
            refined_count += 1
            if overlaps_bodies(pose):
                continue
            overlap = _registration_overlap(_transform_points(source, pose), target)
            features = band_overlaps(pose)
            feature_overlap = max(features, default=0.0)
            if joint_seeds:
                weakest_band[pose] = min(features)
            # An extra raster hypothesis must explain both height layers in
            # 3-D, not just a single fortuitously aligned projected surface.
            if joint_start and weakest_band[pose] < 0.38:
                continue
            best_overlap = max(best_overlap, overlap)
            best_feature_overlap = max(best_feature_overlap, feature_overlap)
            if overlap >= 0.23 or (overlap >= 0.12 and feature_overlap >= 0.38):
                refined.append((overlap, feature_overlap, pose, None))
                joint_fit_supported |= joint_start
        logger.debug(
            "点云高度段 attempt=%s band=%s source_points=%d target_points=%d seeds=%d "
            "refined=%d overlap_passed=%d elapsed_ms=%.1f",
            attempt, band, len(search_source), len(search_target), len(seeds),
            refined_count - refined_before, len(refined) - passed_before,
            (time.perf_counter() - search_started) * 1000,
        )

    structure_search = False
    if best_feature_overlap < 0.38:
        source_structure = _project_registration_structure(source_bands, source_heights)
        target_structure = _project_registration_structure(target_bands, target_heights)
        if min(len(source_structure), len(target_structure)) >= 30:
            seeds, translation_limit = _registration_seeds(
                cv2, source_structure[:, :2], target_structure[:, :2], limit=6)
            seed_count += len(seeds)
            structure_matches = []
            for x, y, yaw in seeds:
                planar = register_planar_frame(
                    source_structure, target_structure, (x, y, 0.0, yaw),
                    max_translation_correction=translation_limit,
                    max_yaw_correction=math.radians(16),
                )
                if planar is None:
                    continue
                refined_count += 1
                pose = (planar[0], planar[1], dz, planar[3])
                if overlaps_bodies(pose):
                    continue
                moved_structure = _transform_points(source_structure, planar)
                score = _registration_overlap(moved_structure, target_structure, distance_limit=0.18)
                overlap = _registration_overlap(_transform_points(source, pose), target)
                best_overlap = max(best_overlap, overlap)
                if score >= 0.45 and overlap >= 0.12:
                    likelihood = _registration_distance_likelihood(
                        cv2, moved_structure[:, :2], target_structure[:, :2])
                    structure_matches.append((overlap, score, pose, likelihood))
            if structure_matches:
                refined = structure_matches
                structure_search = True
            logger.debug(
                "点云俯视结构 attempt=%s source_cells=%d target_cells=%d seeds=%d overlap_passed=%d",
                attempt, len(source_structure), len(target_structure), len(seeds), len(structure_matches),
            )

    if not refined:
        if refined_count:
            reason = "weak_overlap"
        else:
            reason = "refinement_failed" if seed_count else "no_seeds"
        logger.info(
            "点云位置估算 attempt=%s outcome=rejected reason=%s seeds=%d refined=%d "
            "best_overlap=%.3f best_feature_overlap=%.3f overlapping_bodies=%d elapsed_ms=%.1f",
            attempt, reason, seed_count, refined_count, best_overlap, best_feature_overlap, overlapping_bodies,
            (time.perf_counter() - started) * 1000,
        )
        return ()
    # Overlap across different views of a floor can favor the wrong crop.
    # Give a strong shared feature match more weight than coverage of the floor.
    feature_weight = 1.5 if max(features for _, features, _, _ in refined) >= 0.38 else 0.0
    overlap_weight = 0.5 if structure_search else 1.0
    ranked = [(overlap_weight * overlap + feature_weight * features, pose, overlap, features, likelihood)
              for overlap, features, pose, likelihood in refined]
    best_score = max(item[0] for item in ranked)
    min_elevated_overlap = 0.0
    elevated_scores = {}
    peak = 0.0
    if robot_centers is not None:
        elevated_source = _registration_sample(source_bands[source_heights >= 0.40], 2400)
        elevated_target = _registration_sample(target_bands[target_heights >= 0.40], 3500)
        elevated_count = min(len(elevated_source), len(elevated_target))
        if elevated_count >= 300:
            def elevated_overlap(pose):
                return _registration_overlap(
                    _transform_points(elevated_source, pose), elevated_target, distance_limit=0.20)

            elevated_scores = {item[1]: elevated_overlap(item[1]) for item in ranked}
            peak = max(elevated_scores.values())
            # Use raised surfaces to disambiguate floor aliases only when the
            # two scans share enough elevated structure at some plausible pose.
            if peak >= 0.25 and peak * elevated_count >= 80:
                min_elevated_overlap = max(0.15, peak * 0.50)
                ranked = [item for item in ranked if elevated_scores[item[1]] >= min_elevated_overlap]
                logger.info("点云离地特征 attempt=%s points=%d peak=%.3f minimum=%.3f kept=%d total=%d",
                            attempt, elevated_count, peak, min_elevated_overlap,
                            len(ranked), len(elevated_scores))
    if robot_centers is None:
        ranked = [item for item in ranked if item[0] >= best_score * 0.92]
    # Supplement the ordering only when the same likelihood evidence is available
    # for every plausible pose. The overlap thresholds still decide plausibility.
    likelihood_weight = 0.5 if all(item[4] is not None for item in ranked) else 0.0

    def ordering_score(item):
        # Only with reciprocal joint evidence, rank surviving 3-D fits by
        # their weaker layer; one widely shared floor edge must not decide.
        score, pose, _, features, likelihood = item
        if joint_fit_supported and not structure_search:
            score += feature_weight * (weakest_band[pose] - features)
        return score + likelihood_weight * (likelihood or 0.0)

    ranked.sort(key=ordering_score, reverse=True)
    source_anchor = np.array([[*source_center, 0.0]])
    centers_apart_at_origin = (
        robot_centers is not None
        and math.dist(robot_centers[0][:2], robot_centers[1][:2]) >= 1.0
    )
    distinct = []
    structural_coarse = []
    full_models = None  # Lazy, owned by this solve, in the canonical search direction.
    for score, pose, overlap, features, likelihood in ranked:
        center = _transform_points(source_anchor, pose)[0, :2]
        yaw = math.remainder(pose[3], math.tau)
        elevated_score = elevated_scores.get(pose, 0.0)
        pose = (*pose[:3], yaw)
        if robot_centers is not None and overlap >= 0.35 and features >= 0.39:
            # Floor coverage varies with the visible crop. Rank coarse choices
            # by the common height-band structure before coverage.
            structural_coarse.append((overlap + 4.0 * features, center, pose))
        if any(np.linalg.norm(center - other_center) <= 0.40
               and abs(math.remainder(yaw - other_pose[3], math.tau)) <= math.radians(12)
               for other_center, other_pose, _, _ in distinct):
            continue
        # Keep the nearly aligned odometry hypothesis available for preview
        # when a broad, low-feature scan produces several floor matches.
        near_origin = (centers_apart_at_origin and bands and overlap >= 0.35
                       and math.hypot(*pose[:2]) <= 0.25 and abs(yaw) <= math.radians(12))
        if len(distinct) >= 4 and not near_origin:
            continue
        elevated_supported = (
            min_elevated_overlap > 0 and elevated_score >= peak * 0.75
            and _supports_elevated_alignment(overlap, features, elevated_score)
        )
        keep_coarse = (near_origin or elevated_supported or (robot_centers is None and features >= 0.38)
                       or (min_elevated_overlap > 0 and overlap >= 0.35 and features >= 0.39))
        distinct.append((center, pose, keep_coarse, elevated_score))
        logger.debug(
            "点云配准候选 attempt=%s candidate=%d score=%.3f overlap=%.3f "
            "feature_overlap=%.3f feature_source=%s distance_likelihood=%s "
            "x_m=%.3f y_m=%.3f z_m=%.3f yaw_deg=%.2f",
            attempt, len(distinct), score, overlap, features, "projected" if structure_search else "height_bands",
            None if likelihood is None else round(likelihood, 3),
            *pose[:3], math.degrees(yaw),
        )
    precise_distinct = []
    coarse_distinct = []
    elevated_candidates = []
    underconstrained = []
    for _, pose, keep_coarse, elevated_score in distinct:
        if full_models is None:
            full_models = _planar_surface_models(full_source, full_target)
        reasons = []
        kwargs = {"on_reject": reasons.append} if review_seeds is not None else {}
        fit = _refine_planar_alignment(full_source, full_target, pose, models=full_models, **kwargs)
        if "underconstrained_pose" in reasons:
            underconstrained.append(pose)
        precise_pose = None if fit is None else fit.pose
        if precise_pose is not None and not overlaps_bodies(precise_pose):
            if min_elevated_overlap:
                score = elevated_overlap(precise_pose)
                if score >= max(min_elevated_overlap, elevated_score * 0.75):
                    elevated_candidates.append(precise_pose)
                    continue
                logger.info("点云位置估算 attempt=%s refined_lost_elevated_support score=%.3f seed=%.3f",
                            attempt, score, elevated_score)
            else:
                precise_distinct.append(precise_pose)
                continue
        if keep_coarse:
            coarse_distinct.append(pose)
            if min_elevated_overlap:
                elevated_candidates.append(pose)
            logger.info("点云位置估算 attempt=%s coarse_fallback pose=%s", attempt, pose)
    if robot_centers is not None and not (precise_distinct or coarse_distinct):
        structure_matches = []
        for _, center, pose in sorted(structural_coarse, key=lambda item: item[0], reverse=True):
            if any(np.linalg.norm(center - other_center) <= 0.40
                   and abs(math.remainder(pose[3] - other_pose[3], math.tau)) <= math.radians(12)
                   for other_center, other_pose in structure_matches):
                continue
            logger.info("点云位置估算 attempt=%s feature_coarse_fallback pose=%s", attempt, pose)
            structure_matches.append((center, pose))
            if len(structure_matches) == 4:
                break
        if structure_matches:
            coarse_distinct = [pose for _, pose in structure_matches]
    candidates = precise_distinct + coarse_distinct
    if elevated_candidates:
        candidates = elevated_candidates
    elif robot_centers is not None and precise_distinct:
        candidates = precise_distinct
    if not candidates and min_elevated_overlap and not structure_search:
        # A different crop can weaken each individual score. In that case
        # require an independently seeded reverse match before showing a preview.
        eligible = [pose for _, pose, overlap, features, _ in ranked
                    if overlap >= 0.49 and features >= 0.23 and elevated_scores[pose] >= 0.25]
        eligible.sort(key=elevated_scores.__getitem__, reverse=True)
        if eligible:
            source_body = np.array([robot_centers[0]])
            reverse_source = _registration_sample(target_bands[target_heights >= 0.30], 2400)
            reverse_target = _registration_sample(source_bands[source_heights >= 0.30], 3500)
            seeds, limit = _registration_seeds(cv2, reverse_source[:, :2], reverse_target[:, :2], limit=6)
            reverse_matches = []
            for x, y, yaw in seeds:
                reverse = register_planar_frame(
                    reverse_source, reverse_target, (x, y, -dz, yaw), max_translation_correction=limit,
                    max_yaw_correction=math.radians(16))
                if reverse is None:
                    continue
                inverse = _inverse_planar_pose(reverse)
                if (elevated_overlap(inverse) >= 0.25 and height_band_overlap(inverse) >= 0.23
                        and _registration_overlap(_transform_points(source, inverse), target) >= 0.49):
                    reverse_matches.append(reverse)
            accepted_centers = []
            for pose in eligible:
                moved = _transform_points(source_body, pose)
                if any(math.dist(moved[0, :2], center) <= 0.40
                       and abs(math.remainder(pose[3] - other[3], math.tau)) <= math.radians(12)
                       for center, other in zip(accepted_centers, candidates)):
                    continue
                for reverse in reverse_matches:
                    return_error = np.linalg.norm(_transform_points(moved, reverse) - source_body)
                    yaw_error = abs(math.remainder(pose[3] + reverse[3], math.tau))
                    if return_error <= 0.25 and yaw_error <= math.radians(8):
                        candidates.append(pose)
                        accepted_centers.append(moved[0, :2])
                        logger.info(
                            "点云位置估算 attempt=%s reciprocal_coarse pose=%s return_m=%.3f return_yaw_deg=%.2f",
                            attempt, pose, return_error, math.degrees(yaw_error))
                        break
    candidates = candidates[:4]
    if robot_centers is not None and len(candidates) > 1:
        candidates = _prefer_supported_raised_alignment(
            full_source, full_target, robot_centers, candidates, attempt)
    logger.info(
        "点云位置估算 attempt=%s outcome=%s candidates=%d source_points=%d target_points=%d "
        "seeds=%d refined=%d overlap_passed=%d best_score=%.3f overlapping_bodies=%d elapsed_ms=%.1f",
        attempt, ("rejected_unverified_geometry" if not candidates
                  else "ambiguous" if len(candidates) > 1 else "unique"), len(candidates),
        len(source), len(target), seed_count, refined_count, len(refined), best_score,
        overlapping_bodies,
        (time.perf_counter() - started) * 1000,
    )
    if not candidates and review_seeds is not None:
        previews = _reviewable_raised_fits(source, target, robot_centers, underconstrained)
        review_seeds.extend(map(_inverse_planar_pose, previews) if swapped else previews)
    return tuple(map(_inverse_planar_pose, candidates)) if swapped else tuple(candidates)


def go2_centers_separated(pose, source_center, target_center):
    """Whether a source-to-target pose keeps two Go2 centers apart in XY."""
    moved = _transform_points(np.asarray([source_center], dtype=np.float64), pose)[0]
    return math.hypot(*(moved[:2] - target_center[:2])) >= _MIN_GO2_CENTER_SEPARATION_M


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
                if value is None or value <= 0:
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
