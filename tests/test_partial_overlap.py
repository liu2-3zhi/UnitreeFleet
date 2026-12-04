"""Offline behavioral checks for two differently cropped views of one scan."""
import math
import unittest
from pathlib import Path

import numpy as np
from lidar_mapping import estimate_planar_candidates, transform_points


class PartialOverlapTests(unittest.TestCase):
    def test_opposite_diagonal_crops_do_not_choose_the_wrong_side_of_the_room(self):
        # The real robots have no surveyed relative pose. Use disjoint returns
        # from ONE of them and apply a known transformation only to the target.
        path = (Path(__file__).parent / 'testdata' / 'pointcloud' /
                'live-20261129-193210-side-by-side-reversed' / '02-cloud.pcd')
        with path.open(encoding='ascii') as stream:
            for header in stream:
                if header.strip() == 'DATA ascii':
                    break
            cloud = np.loadtxt(stream)
        rng = np.random.default_rng(20261129)
        a, b = np.split(rng.permutation(len(cloud)), [len(cloud)//2])
        theta = math.radians(35)
        projection = cloud[:, :2] @ [math.cos(theta), math.sin(theta)]
        low, high = np.quantile(projection, [.35, .65])
        a = cloud[a[projection[a] <= high][:8500]]
        b = cloud[b[projection[b] >= low][:8500]]
        true_pose = (-2.60, .94, -.09, math.radians(58.4))
        poses = estimate_planar_candidates(a, transform_points(b, true_pose))
        # A better independently proposed mode must not silently turn a
        # partially overlapping pair into a statement of absolute uniqueness.
        self.assertGreater(len(poses), 1)
        self.assertLessEqual(len(poses), 4)
        top = poses[0]
        self.assertLessEqual(math.dist(top[:2], true_pose[:2]), .12)
        self.assertLessEqual(abs(top[2] - true_pose[2]), .10)
        self.assertLessEqual(abs(math.remainder(top[3] - true_pose[3], math.tau)), math.radians(3))
