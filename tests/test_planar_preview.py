"""Estimated coordinate frames can be previewed without becoming calibrated poses."""
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import lidar_mapping as lm


class PlanarPreviewTests(unittest.TestCase):
    def test_archived_floor_dominated_pair_offers_only_reviewable_positions(self):
        f = (Path(__file__).parent / 'testdata' / 'pointcloud' / 'live-20261129-131922')
        devices = json.loads((f/'metadata.json').read_text())['devices']
        names = ('学校的', '宇凡的')
        clouds = [lm.PointCloudMap.from_pcd(f/devices[n]['file']).snapshot() for n in names]
        centers = [devices[n]['robot_center'] for n in names]
        result = lm.estimate_planar_preview(*clouds, robot_centers=centers)
        self.assertTrue(result.provisional)
        self.assertEqual(result.reason, 'underconstrained')
        self.assertTrue(1 <= len(result.poses) <= 4)
        for pose in result.poses:
            self.assertTrue(np.isfinite(pose).all())
            self.assertTrue(lm.go2_centers_separated(pose, *centers))

    def test_floor_only_or_empty_has_no_metric_preview(self):
        rng = np.random.default_rng(502)
        floor = np.column_stack((rng.uniform(-2., 2., (600, 2)), np.zeros(600)))
        for a, b in ((np.empty((0, 3)), floor), (floor, floor.copy())):
            with self.subTest(size=len(a)):
                self.assertEqual(lm.estimate_planar_preview(a, b).poses, ())
