import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np


class NavImportTests(unittest.TestCase):
    def test_floor_is_observed_and_unknown_is_not_free(self):
        from offline_nav_import import draft_from_points
        pts = np.array([(x + xx, yy, h) for x,h in [(0,2.),(1,2.),(3,2.)]
                        for xx in (.2,.7) for yy in (.2,.7)]
                       + [(1.3,.6,2.7), (3.1,.3,1.5), (4.2,.2,2.)]*2)
        m = draft_from_points(pts, map_id="floor", floor_z=2., resolution=1.)
        self.assertEqual(m.rows, (".#?!?",))
        self.assertEqual(m.positions(), {})

    def test_real_pcd_conversion_round_trip(self):
        from offline_nav_import import convert_pcd
        from offline_nav_map import load_map
        pcd, = (Path(__file__).parent / "testdata" / "pointcloud" /
                "live-20261129-181108-side-by-side").glob("01-*.pcd")
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "floor.json"
            # This odometry frame is not floor-zero (the local lower-envelope
            # fit near the median XY gives Z ~= -0.254 m). This is a draft,
            # not a surveyed or live-certified floor height.
            m = convert_pcd(pcd, output, map_id="recording", floor_z=-.25, resolution=.30)
            self.assertIn(".", "".join(m.rows))
            self.assertIn("?", "".join(m.rows))
            self.assertEqual(load_map(output).rows, m.rows)
            self.assertEqual(load_map(output).robot_ids, ())
            self.assertEqual(load_map(output).source_pcd.name, pcd.name)
            self.assertEqual(load_map(output).source_pcd.sha256, hashlib.sha256(pcd.read_bytes()).hexdigest())
            self.assertEqual(load_map(output).source_pcd.floor_z, -.25)
            previous = output.read_bytes()
            with self.assertRaises(FileExistsError):
                convert_pcd(pcd, output, map_id="recording", floor_z=1., resolution=.30)
            self.assertEqual(output.read_bytes(), previous)

    def test_reject_invalid_scale_or_huge_extents_before_allocating(self):
        from offline_nav_import import draft_from_points
        for pts, z, res in [([(0,0,0)],0.,float('nan')), ([(0,0,0)],float('nan'),.5),
                            ([(0,0,0),(100000,0,0)],0.,.1), ([],0.,.5)]:
            with self.subTest(res=res), self.assertRaises(ValueError):
                draft_from_points(pts, map_id="bad", floor_z=z, resolution=res)
