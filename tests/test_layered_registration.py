"""Lattice correctness and offline recall; no surveyed two-robot pose assumed."""
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lidar_mapping as lm


class LayeredRegistrationTests(unittest.TestCase):
    def test_branch_bounds_and_competitors_match_exhaustive_translation(self):
        rng = np.random.default_rng(303)
        width = 8
        fields = [rng.integers(65, 256, size=(20, 20), dtype=np.uint8) for _ in range(2)]
        angles = [0., math.pi, math.pi / 2]
        queries = [[(rng.integers(5, 15, size=5), rng.integers(5, 15, size=5))
                    for _ in fields] for _ in angles]
        for field in fields:
            for level, bounds in enumerate(lm._translation_max_pyramid(field, width)):
                size = 1 << level
                # Include blocks near both edges, not just central full blocks.
                for y, x in np.ndindex(field.shape):
                    self.assertEqual(bounds[y, x], field[y:y+size, x:x+size].max())
        leaves = []
        for h, layers in enumerate(queries):
            for dx in range(-4, 4):
                for dy in range(-4, 4):
                    score = min(field[y+dy, x+dx].mean() / 255. for field, (x, y) in zip(fields, layers))
                    leaves.append((score, h, dx, dy))
        threshold = max(.45, max(score for score, *_ in leaves) - .055)
        result = lm._layered_lattice_modes(fields, queries, angles, 1., width, 10000, limit=256)
        self.assertTrue(result.complete)
        self.assertCountEqual(result.peaks, [p for p in leaves if p[0] >= threshold])

    def test_equal_modes_and_unfinished_search_never_claim_one_winner(self):
        field = np.zeros((20, 20), np.uint8)
        field[4, 4] = field[11, 11] = 255
        queries = [[(np.array([8]), np.array([8]))] * 2]
        args = ([field, field], queries, [0.], 1., 8)
        result = lm._layered_lattice_modes(*args, budget=10000)
        self.assertTrue(result.complete)
        self.assertEqual({(x, y) for _, _, x, y in result.peaks}, {(-4, -4), (3, 3)})
        for limited in (lm._layered_lattice_modes(*args, budget=1),
                        lm._layered_lattice_modes(*args, budget=10000, limit=1)):
            self.assertFalse(limited.complete)
            self.assertEqual(limited.peaks, ())

    def test_raster_proposal_rejected_in_3d_does_not_reorder_existing_modes(self):
        xy = np.indices((8, 8)).reshape(2, -1).T * .25
        cloud = np.concatenate([np.column_stack((xy, np.full(len(xy), h))) for h in (0., .15, .65)])

        def overlap(moved, target, distance_limit=.25):
            dx = round(moved[:, 0].mean() - target[:, 0].mean())
            if distance_limit == .25:
                return .7
            # Existing x=1 wins on the stronger layer, x=2 on the weaker
            # layer. The new x=3 looks good only on the lower layer.
            high = target[:, 2].min() > .3
            return {1: (.2 if high else .62), 2: .56, 3: (.1 if high else .75)}[dx]

        def seeds(*args, **kwargs):
            return [(1., 0., 0.), (2., 0., 0.)], .6

        with (patch.object(lm, '_registration_seeds', side_effect=seeds),
              patch.object(lm, 'register_planar_frame', side_effect=lambda a, b, p, **kw: p if p[0] else None),
              patch.object(lm, '_registration_overlap', side_effect=overlap),
              patch.object(lm, '_refine_planar_alignment',
                           side_effect=lambda a, b, p, **kw: lm.PlanarRegistration(p, False)),
              patch.object(lm, '_reciprocal_layered_seeds', return_value=[(3., 0., 0.)])):
            poses = lm.estimate_planar_candidates(cloud, cloud)
        self.assertEqual([p[0] for p in poses], [1., 2.])

    def test_different_crops_of_real_scan_recover_known_transform(self):
        # Different points and opposite crops of ONE scan: truth is imposed here,
        # not inferred from the names or body centers of the archived robots.
        path = (Path(__file__).parent / 'testdata' / 'pointcloud' /
                'live-20261129-181805-side-by-side' / '02-cloud.pcd')
        with path.open(encoding='ascii') as f:
            for header in f:
                if header.strip() == 'DATA ascii':
                    break
            cloud = np.loadtxt(f)
        perm = np.random.default_rng(20261129).permutation(len(cloud))
        left, right = np.split(perm, [len(cloud) // 2])
        lo, hi = np.quantile(cloud[:, 0], (.1, .9))
        source = cloud[left[cloud[left, 0] <= hi][:8500]]
        target = cloud[right[cloud[right, 0] >= lo][:8500]]
        pose = (1.37, -.83, .12, math.radians(27.3))
        candidates = lm.estimate_planar_candidates(source, lm.transform_points(target, pose))
        self.assertTrue(candidates)
        result = candidates[0]
        self.assertLess(math.dist(result[:2], pose[:2]), .12)
        self.assertLess(abs(result[2] - pose[2]), .10)
        self.assertLess(abs(math.remainder(result[3]-pose[3], math.tau)), math.radians(3))
