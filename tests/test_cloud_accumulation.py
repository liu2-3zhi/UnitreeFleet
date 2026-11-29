import unittest

import numpy as np

from lidar_mapping import PointCloudMap


class CloudAccumulationTests(unittest.TestCase):
    def test_capped_cloud_retains_coverage_from_later_transformed_frames(self):
        coordinates = np.arange(20, dtype=float) / 10
        local = np.column_stack((coordinates, np.zeros_like(coordinates), np.zeros_like(coordinates)))
        cloud = PointCloudMap(voxel_size=0.05, max_points=12)
        for position in (-10, 0, 10):
            cloud.add_frame(local, pose=(position, 0, 0, 0))
            self.assertLessEqual(cloud.point_count, cloud.max_points)

        points = cloud.snapshot()
        for position in (-10, 0, 10):
            self.assertTrue(np.any((points[:, 0] >= position) & (points[:, 0] < position + 2)))
        self.assertTrue(cloud.cap_reached)

        # Subsequent observations of occupied space leave its representatives intact.
        cloud.add_frame(local, pose=(10, 0, 0, 0))
        np.testing.assert_array_equal(cloud.snapshot(), points)

    def test_capped_selection_is_independent_of_frame_order(self):
        points = np.arange(-75, 75, dtype=float).reshape(-1, 3)
        forward = PointCloudMap(voxel_size=0.05, points=points, max_points=12)
        reverse = PointCloudMap(voxel_size=0.05, max_points=12)
        for frame in np.array_split(points[::-1], 5):
            reverse.add_frame(frame)

        self.assertEqual(forward.point_count, 12)
        self.assertEqual(reverse.point_count, 12)
        self.assertEqual(forward.dropped_points, len(points) - 12)
        self.assertEqual(reverse.dropped_points, len(points) - 12)
        self.assertEqual(set(map(tuple, forward.snapshot())), set(map(tuple, reverse.snapshot())))

    def test_raw_cloud_preserves_input_order_and_copy_semantics(self):
        points = np.arange(30, dtype=float).reshape(10, 3)
        cloud = PointCloudMap(voxel_size=None, max_points=6)
        cloud.add_frame(points[:4])
        cloud.add_frame(points[4:])
        limited = cloud.snapshot(max_points=3)
        np.testing.assert_array_equal(limited, points[[0, 2, 5]])
        limited[:] = -100
        np.testing.assert_array_equal(cloud.snapshot(), points[:6])
        self.assertEqual(cloud.dropped_points, 4)
