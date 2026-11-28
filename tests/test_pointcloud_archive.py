import json
import math

import numpy as np
import pytest

from lidar_mapping import PointCloudMap
from pointcloud_archive import PointCloudArchive


def test_archive_keeps_raw_and_aligned_clouds_in_one_run(tmp_path):
    archive = PointCloudArchive(tmp_path)
    points = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.5, -1.0, 0.0]])
    cloud = PointCloudMap(voxel_size=None, points=points)
    cloud.coordinate_frame = "odom"
    assert not archive.directory.exists()

    saved = archive.submit(
        "calibration-001",
        {"raw": cloud, "aligned": points},
        {"reference": "robot-a", "markers": [[1.0, 2.0, 3.0]]},
        poses={"aligned": (2.0, -1.0, 0.5, math.pi / 2)},
    ).result(timeout=3)
    combined = archive.submit("combined-001", {"combined": cloud}, {}).result(timeout=3)

    assert saved.parent == combined.parent == archive.directory
    manifest = json.loads((saved / "metadata.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["reference"] == "robot-a"
    assert manifest["clouds"]["raw"]["frame"] == "odom"
    assert manifest["clouds"]["raw"]["points"] == 3
    assert manifest["clouds"]["aligned"]["pose"][3] == pytest.approx(math.pi / 2)
    raw_path = saved / manifest["clouds"]["raw"]["file"]
    aligned_path = saved / manifest["clouds"]["aligned"]["file"]
    np.testing.assert_allclose(PointCloudMap.from_pcd(raw_path).snapshot(), points)
    np.testing.assert_allclose(
        PointCloudMap.from_pcd(aligned_path).snapshot(),
        [[0.0, 0.0, 3.5], [0.0, 0.0, 3.5], [3.0, -0.5, 0.5]],
        atol=1e-12,
    )


def test_archive_publishes_only_complete_stages(tmp_path):
    archive = PointCloudArchive(tmp_path)
    points = np.array([[0.0, 1.0, 2.0]])
    with pytest.raises(ValueError):
        archive.submit(
            "capture-001", {"valid": points, "invalid": np.full((2, 3), np.nan)}, {},
        ).result(timeout=3)
    assert not list(archive.directory.iterdir())

    saved = archive.submit("capture-001", {"valid": points}, {}).result(timeout=3)
    with pytest.raises(FileExistsError):
        archive.submit("capture-001", {"different": points}, {}).result(timeout=3)
    manifest = json.loads((saved / "metadata.json").read_text(encoding="utf-8"))
    assert set(manifest["clouds"]) == {"valid"}


def test_archive_separates_colliding_cloud_names_and_rejects_nested_stages(tmp_path):
    archive = PointCloudArchive(tmp_path)
    points = np.zeros((1, 3))
    with pytest.raises(ValueError):
        archive.submit("../capture", {}, {})

    saved = archive.submit("capture-001", {"robot:a": points, "robot/a": points}, {}).result(timeout=3)
    manifest = json.loads((saved / "metadata.json").read_text(encoding="utf-8"))
    files = [entry["file"] for entry in manifest["clouds"].values()]
    assert len(set(files)) == 2
    assert all((saved / filename).is_file() for filename in files)
