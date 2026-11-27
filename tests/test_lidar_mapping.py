import math
import unittest

import numpy as np

from lidar_mapping import (
    PointCloudMap,
    parse_native_lidar_message,
    parse_pose_message,
    synthetic_demo,
)


class LidarMappingTests(unittest.TestCase):
    def test_add_frame_transforms_points_and_downsamples_voxels(self):
        point_map = PointCloudMap(voxel_size=1.0)

        point_map.add_frame(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.2], [2.0, 0.0, 0.0]],
            pose=(1.0, 2.0, 3.0, math.pi / 2),
        )

        points = point_map.get_points()
        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points, [[1.0, 2.0, 3.0], [1.0, 4.0, 3.0]])

    def test_pcd_ascii_round_trip_and_binary_is_rejected(self):
        point_map = PointCloudMap(voxel_size=None)
        point_map.add_frame([[1, 2, 3], [4, 5, 6]])

        pcd = point_map.to_pcd()
        restored = PointCloudMap.from_pcd(pcd)
        np.testing.assert_allclose(restored.get_points(), [[1, 2, 3], [4, 5, 6]])

        with self.assertRaisesRegex(ValueError, "DATA ascii"):
            PointCloudMap.from_pcd(pcd.replace("DATA ascii", "DATA binary"))

    def test_snapshot_limit_and_point_count_are_safe_copies(self):
        point_map = PointCloudMap(voxel_size=None)
        point_map.add_frame(np.arange(30, dtype=float).reshape(10, 3))

        limited = point_map.snapshot(max_points=3)
        limited[0, 0] = -100

        self.assertEqual(point_map.point_count, 10)
        self.assertEqual(limited.shape, (3, 3))
        self.assertEqual(point_map.snapshot()[0, 0], 0)

    def test_incremental_voxel_insert_caps_points_and_reports_drops(self):
        point_map = PointCloudMap(voxel_size=0.1, max_points=2)

        self.assertEqual(point_map.add_frame([[0, 0, 0], [0.01, 0, 0]]), 1)
        self.assertEqual(point_map.add_frame([[1, 0, 0], [2, 0, 0]]), 2)

        self.assertEqual(point_map.point_count, 2)
        self.assertEqual(point_map.stats()["dropped_points"], 1)
        self.assertTrue(point_map.stats()["cap_reached"])

    def test_pcd_export_ignores_browser_snapshot_sampling(self):
        point_map = PointCloudMap(voxel_size=None)
        point_map.add_frame(np.arange(30, dtype=float).reshape(10, 3))

        pcd = point_map.to_pcd()

        self.assertIn("POINTS 10", pcd)
        self.assertEqual(len(PointCloudMap.from_pcd(pcd).snapshot()), 10)

    def test_pcd_import_can_retain_more_than_the_live_capture_limit(self):
        source = PointCloudMap(voxel_size=None, max_points=None)
        source.add_frame(np.arange(30, dtype=float).reshape(10, 3))

        restored = PointCloudMap.from_pcd(source.to_pcd(), max_points=None)

        self.assertEqual(restored.point_count, 10)
        self.assertEqual(restored.max_points, None)

    def test_parser_handles_native_nested_data_and_robot_pose(self):
        message = {
            "data": {
                "stamp": 12.5,
                "frame_id": "lidar",
                "origin": [1, 2, 3],
                "resolution": 0.05,
                "data": {"points": [[0, 1, 2], [3, 4, 5]]},
            },
            "robot_pose": {"x": 10, "y": 20, "yaw": 0.25},
        }

        points, metadata = parse_native_lidar_message(message)

        np.testing.assert_allclose(points, [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(metadata["frame_id"], "lidar")
        self.assertEqual(metadata["stamp"], 12.5)
        self.assertEqual(metadata["origin"], (1.0, 2.0, 3.0))
        self.assertEqual(metadata["resolution"], 0.05)
        self.assertEqual(metadata["coordinate_frame"], "lidar")
        self.assertEqual(parse_pose_message(message), (10.0, 20.0, 0.0, 0.25))

    def test_parser_rejects_mesh_positions_as_native_lidar_points(self):
        with self.assertRaisesRegex(ValueError, "points"):
            parse_native_lidar_message({"data": {"positions": [0, 1, 2, 3, 4, 5]}})

    def test_pose_parser_accepts_quaternion_orientation(self):
        pose = parse_pose_message(
            {"robot_pose": {"position": {"x": 1, "y": 2}, "orientation": [0, 0, math.sqrt(0.5), math.sqrt(0.5)]}}
        )

        self.assertAlmostEqual(pose[0], 1.0)
        self.assertAlmostEqual(pose[1], 2.0)
        self.assertAlmostEqual(pose[2], 0.0)
        self.assertAlmostEqual(pose[3], math.pi / 2)

    def test_pose_parser_accepts_unitree_position_and_imu_rpy(self):
        pose = parse_pose_message(
            {"data": {"position": [1, 2, 0.5], "imu_state": {"rpy": [0, 0, -0.4]}}}
        )

        self.assertEqual(pose, (1.0, 2.0, 0.5, -0.4))

    def test_synthetic_demo_returns_loop_shaped_xyz_points(self):
        points = synthetic_demo(num_points=120, seed=4)
        replay_points, poses = synthetic_demo(num_points=120, seed=4, return_pose=True)

        self.assertEqual(points.shape, (120, 3))
        self.assertEqual(replay_points.shape, (120, 3))
        self.assertEqual(poses.shape, (120, 4))
        np.testing.assert_array_equal(points, replay_points)
        self.assertTrue(np.isfinite(points).all())
        self.assertGreater(float(points[:, 0].max() - points[:, 0].min()), 4.0)
        self.assertGreater(float(points[:, 1].max() - points[:, 1].min()), 3.0)
        self.assertGreater(float(points[:, 2].max() - points[:, 2].min()), 1.0)


if __name__ == "__main__":
    unittest.main()
