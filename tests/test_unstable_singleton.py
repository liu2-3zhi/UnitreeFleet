import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np
import lidar_mapping as lm


class UnstableSingletonTests(unittest.TestCase):
    def test_sibling_captures_reject_only_the_unstable_unique_position(self):
        archive = Path(__file__).parent / 'testdata' / 'pointcloud' / 'live-20261129-162027'
        for stage, expected in [('last-preview', 0), ('static-capture', 1)]:
            with self.subTest(stage=stage):
                metadata_path, = archive.glob(f'*/{stage}/metadata.json')
                d = json.loads(metadata_path.read_text(encoding='utf-8'))
                devices = ('学校的', '宇凡的')
                a, b = (lm.PointCloudMap.from_pcd(metadata_path.parent / d['clouds'][n]['file']).snapshot()
                        for n in devices)
                centers = tuple(d['metadata']['devices'][n]['frames'][-1]['robot_center'] for n in devices)
                candidates = lm.estimate_planar_candidates(a, b, robot_centers=centers)
                self.assertEqual(len(candidates), expected)
                if candidates:
                    dx, dy, _ = lm.transform_points([centers[0]], candidates[0])[0] - centers[1]
                    self.assertLess(dx, -abs(dy))  # School behind Yufan; observation is not a solver prior.

    def test_visibility_veto_requires_one_independent_contradiction(self):
        # An elongated scan with a sparse tail; two disjoint tentative scene frames.
        rng = np.random.default_rng(72)
        a = np.column_stack((rng.exponential(1.5, 600), rng.uniform(-.6, .6, 600),
                             rng.choice([0., .8], 600)))
        b = a + (6., -2., .15)
        seed = (.4, -.2, 0., 0.)
        centers = ((.1, .2, .3), (4., 4., .3))
        # No alt, ambiguity, only translation, only rotation, both beyond observed tolerance.
        for other, veto in [
            ((), False), ((seed, (2., 3., 0., 0.)), False),
            (((1.4, -.2, 0., 0.),), False), (((.4, -.2, 0., .3),), False),
            (((1.4, -.2, 0., .3),), True),
        ]:
            with self.subTest(other=other):
                solve = Mock(return_value=other)
                self.assertEqual(lm._unstable_visibility_singleton(a, b, seed, centers, solve), veto)
                solve.assert_called_once()
                crop_a, crop_b = solve.call_args.args
                self.assertLess(len(crop_a), len(a))
                self.assertLess(len(crop_b), len(b))
                self.assertEqual(solve.call_args.kwargs['robot_centers'], centers)
        # Strong matched off-ground support must skip the extra solve entirely.
        solve = Mock(side_effect=AssertionError('unnecessary search'))
        self.assertFalse(lm._unstable_visibility_singleton(a, b, (6., -2., .15, 0.), centers, solve))
        solve.assert_not_called()
