"""Store point clouds and registration inputs for offline analysis."""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np

from lidar_mapping import PointCloudMap, transform_points


_APP_FILE = sys.executable if getattr(sys, "frozen", False) else __file__
_DEFAULT_ROOT = Path(_APP_FILE).resolve().parent / "data" / "pointcloud"
_STAGE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_CLOUD_NAME = re.compile(r"[^a-zA-Z0-9_-]")
_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pointcloud-archive")
logger = logging.getLogger("unitree.mapping.archive")


class PointCloudArchive:
    """Accumulate per-stage data in a single lazily created run directory."""

    def __init__(self, root: str | Path | None = None) -> None:
        base = Path(root).resolve() if root is not None else _DEFAULT_ROOT
        captured_at = datetime.now().astimezone()
        self.directory = base / f"{captured_at:%Y%m%d-%H%M%S}-{uuid4().hex[:12]}"

    def submit(
        self,
        stage: str,
        clouds: Mapping[str, PointCloudMap | np.ndarray],
        metadata: Mapping[str, Any],
        *,
        poses: Mapping[str, Sequence[float]] | None = None,
    ) -> Future[Path]:
        """Queue frozen maps and snapshot arrays. The future returns the stage directory."""
        if not _STAGE_NAME.fullmatch(stage):
            raise ValueError(f"Invalid point cloud archive stage: {stage!r}")
        pose_snapshot = {key: tuple(float(value) for value in pose)
                         for key, pose in (poses or {}).items()}
        if pose_snapshot.keys() - clouds.keys():
            raise ValueError("Archive poses must refer to submitted clouds")
        cloud_snapshot = {
            key: cloud if isinstance(cloud, PointCloudMap) else np.array(cloud, copy=True)
            for key, cloud in clouds.items()
        }
        return _WRITER.submit(self._write_stage, stage, cloud_snapshot, deepcopy(dict(metadata)),
                              pose_snapshot, datetime.now().astimezone().isoformat())

    def _write_stage(self, stage, clouds, metadata, poses, captured_at) -> Path:
        destination = self.directory / stage
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"Point cloud archive stage already exists: {destination}")
            with TemporaryDirectory(prefix=f".{stage}-", dir=self.directory) as temp_dir:
                temporary = Path(temp_dir)
                entries = {}
                for index, (key, cloud) in enumerate(clouds.items(), start=1):
                    stem = _CLOUD_NAME.sub("_", key)[:48].strip("_-") or "cloud"
                    filename = f"{index:02d}-{stem}.pcd"
                    pose = poses.get(key)
                    if pose is not None or not isinstance(cloud, PointCloudMap):
                        points = cloud.snapshot() if isinstance(cloud, PointCloudMap) else cloud
                        if pose is not None:
                            points = transform_points(points, pose)
                        output = PointCloudMap(voxel_size=None, points=points, max_points=None)
                    else:
                        output = cloud
                    output.export_pcd(temporary / filename)
                    entry = dict(file=filename, points=output.point_count,
                                 frame=getattr(cloud, "coordinate_frame", None))
                    if pose is not None:
                        entry["pose"] = pose
                    entries[key] = entry
                manifest = dict(stage=stage, created_at=captured_at, clouds=entries, metadata=metadata)
                (temporary / "metadata.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary.rename(destination)
        except Exception:
            logger.exception("Point cloud archive failed for %s", destination)
            raise
        logger.info("Saved point cloud archive: %s", destination)
        return destination
