import math
import unittest
from unittest.mock import patch

import numpy as np
import lidar_relief as relief


class ReliefEvidenceTests(unittest.TestCase):
    def test_missing_coverage_and_sloped_floor_keep_original(self):
        rng = np.random.default_rng(180)
        xy = rng.uniform(-3., 3., size=(600, 2))
        floor = np.column_stack((xy, xy @ [.12, -.04]))
        original = [(1., -.2, .1, .2)]
        for a, b, old in ((floor, floor.copy(), original), (floor[:8], floor, original),
                           (floor, floor, [])):
            with self.subTest(points=len(a), previous=len(old)):
                self.assertEqual(relief.suggest(a, b, old), old)
        self.assertFalse(relief._spatial_support(np.column_stack((np.arange(20), np.zeros(20))),
                                                  np.zeros(2)))

    def test_pairing_measures_z_in_local_frames_at_large_absolute_heights(self):
        import cv2

        rng = np.random.default_rng(26)
        xy = rng.uniform(-2., 2., (6400, 2))
        z = .35 * np.sin(3*xy[:, 0]) + .21 * np.cos(5*xy[:, 1])
        a = np.column_stack((xy, z + 1.e7))
        theta = .4
        b = a.copy()
        b[:, :2] = a[:, :2] @ relief._rotation(theta).T + [5., -4.]
        b[:, 2] += .21
        models = [(relief._surface(cv2, a, cell), relief._surface(cv2, b, cell))
                  for cell in relief._FINE_CELLS]
        pose = (5., -4., .21, theta)
        score, dz, cells = relief._evaluate(cv2, models, pose, certify=True)
        self.assertGreater(score, .7)
        self.assertGreater(cells, 20)
        self.assertAlmostEqual(dz, .21, delta=.01)
        self.assertEqual(relief._evaluate(cv2, models, (100., 0., 0., 0.)), (0., 0., 0))

    def test_promotions_respect_physical_constraint_and_leave_a_competing_mode(self):
        rng = np.random.default_rng(28)
        cloud = rng.normal(size=(200, 3))
        old = [(0., 0., 0., 0.)]
        coarse = (.5, 0., 0., 0.)
        corrected = (1.5, 0., .2, math.pi/4)
        with (patch.object(relief, '_coarse_seeds', return_value=[(.8, coarse)]),
              patch.object(relief, '_surface', return_value=None),
              patch.object(relief, '_evaluate', return_value=(.2, 0., 60)),
              patch.object(relief, '_refine', return_value=(.8, corrected, 50))):
            self.assertEqual(relief.suggest(cloud, cloud, old, allowed=lambda p: p[0]<1.), old)
            self.assertEqual(relief.suggest(cloud, cloud, old), [corrected, *old])
