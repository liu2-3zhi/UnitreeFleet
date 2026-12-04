"""Offline map geometry and virtual-robot localization; no robot transport involved."""
import json
import math
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from offline_nav_map import NavMap, demo_map, load_map, save_map


class OfflineNavMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "map.json"

    def read_modified(self, mutate):
        save_map(demo_map(), self.path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        mutate(data)
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return load_map(self.path)

    def test_demo_localizes_in_map_frame_not_from_raw_odom_difference(self):
        nav = demo_map()
        positions = nav.positions()
        self.assertEqual(nav.robot_ids, ("Go2-A", "Go2-B"))
        for name, xy in (("Go2-A", (0.25, 0.25)), ("Go2-B", (0.25, 1.75))):
            for actual, expected in zip(positions[name], xy):
                self.assertAlmostEqual(actual, expected)
            self.assertAlmostEqual(nav.poses()[name][2], 0.)
        self.assertEqual(nav.localization_issues(), {})

    def test_lower_left_origin_does_not_snap_outside_to_edge(self):
        nav = demo_map()
        self.assertEqual(nav.cell_center(20, 4), (8.25, .25))
        self.assertEqual(nav.world_to_cell(8.25, .25), (20, 4))
        self.assertEqual(nav.world_to_cell(-2., -2.), (0, 0))
        for xy in ((-2.001, -2.), (12., 0.), (0., 6.), (math.nan, 0.)):
            self.assertIsNone(nav.world_to_cell(*xy))
        with self.assertRaises((IndexError, ValueError)):
            nav.cell_center(-1, 0)

    def test_forbidden_edit_survives_save_without_invalidating_same_geometry(self):
        nav = demo_map()
        blocked = nav.with_forbidden(20, 7)
        self.assertEqual(nav.rows[7][20], '.')
        self.assertEqual(blocked.rows[7][20], 'X')
        self.assertEqual(blocked.restrictions_revision, nav.restrictions_revision + 1)
        self.assertEqual(blocked.with_forbidden(20, 7), blocked)
        save_map(blocked, self.path)
        reopened = load_map(self.path)
        self.assertEqual(reopened, blocked)
        self.assertEqual(reopened.positions(), nav.positions())
        self.assertEqual((reopened.map_id, reopened.revision), (nav.map_id, nav.revision))

    def test_missing_or_stale_alignment_cannot_localize_followers(self):
        for mutate, reason in (
            (lambda d: d["virtual_robots"][1].update(alignment=None), "no_alignment"),
            (lambda d: d["virtual_robots"][1].update(odom_pose=None), "no_odometry"),
            (lambda d: d["virtual_robots"][1]["alignment"].update(map_id="other"), "map_mismatch"),
            (lambda d: d["virtual_robots"][1]["alignment"].update(revision=2), "map_mismatch"),
            (lambda d: d["virtual_robots"][1].update(odom_session="reconnected"), "session_mismatch"),
            (lambda d: d["virtual_robots"][1]["alignment"].update(observations={"p1":[0,0]}), "too_few_landmarks"),
            (lambda d: d["virtual_robots"][1]["alignment"]["observations"].update(p2=[20,20]), "inconsistent_landmarks"),
        ):
            with self.subTest(reason=reason):
                nav = self.read_modified(mutate)
                self.assertEqual(set(nav.positions()), {"Go2-A"})
                self.assertEqual(nav.localization_issues()["Go2-B"], reason)

    def test_collinear_or_reflected_correspondences_do_not_authorize_pose(self):
        def collapse(d):
            obs = d["virtual_robots"][1]["alignment"]["observations"]
            for i, name in enumerate(obs):
                obs[name] = [float(i), 0.]
        nav = self.read_modified(collapse)
        self.assertEqual(nav.localization_issues()["Go2-B"], "degenerate_landmarks")

        def reflect(d):
            obs = d["virtual_robots"][1]["alignment"]["observations"]
            for name, (x,y) in obs.items():
                obs[name] = [-x, y]
        nav = self.read_modified(reflect)
        self.assertEqual(nav.localization_issues()["Go2-B"], "inconsistent_landmarks")

    def test_labels_on_one_tiny_feature_do_not_authorize_a_remote_start(self):
        def cluster(d):
            close = {"p1":[0.,0.], "p2":[.2,0.], "p3":[.2,.2], "p4":[0.,.2]}
            d["landmarks"] = close
            d["virtual_robots"][1]["alignment"]["observations"] = close
        nav = self.read_modified(cluster)
        self.assertNotIn("Go2-B", nav.positions())
        self.assertEqual(nav.localization_issues()["Go2-B"], "degenerate_landmarks")

    def test_invalid_map_packages_are_rejected_and_plain_grid_has_no_robots(self):
        empty = NavMap(map_id="plain", revision=1, resolution=.2, origin=(-1., -2.), rows=("?.#!X",))
        save_map(empty, self.path)
        self.assertEqual(load_map(self.path).positions(), {})
        for mutate in (lambda d:d.update(version=2),
                       lambda d:d.update(frame="odom"),
                       lambda d:d["grid"].update(rows=["..","..."]),
                       lambda d:d["grid"].update(rows=["."*257]),
                       lambda d:d["grid"].update(rows=["x"]),
                       lambda d:d["grid"].update(resolution=True),
                       lambda d:d["grid"].update(origin=[0., float('inf')]),
                       lambda d:d["virtual_robots"][1].update(id="Go2-A")):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.read_modified(mutate)
        self.path.write_text('{"version":1,"version":1}')
        with self.assertRaises(ValueError):
            load_map(self.path)

    def test_pcd_provenance_and_assumed_floor_survive_zone_edit_and_save(self):
        from offline_nav_map import PcdSource

        self.assertIsNone(demo_map().source_pcd)
        source = PcdSource("学校的.pcd", "f0" * 32, -.125)
        nav = replace(demo_map(), source_pcd=source)
        with self.assertRaises(FrozenInstanceError):
            source.floor_z = 0.
        save_map(nav.with_forbidden(20, 7), self.path)
        self.assertEqual(load_map(self.path).source_pcd, source)
        # The basename is metadata, not a file that must exist to load a map.
        self.assertFalse((self.path.parent / source.name).exists())

    def test_pcd_provenance_rejects_paths_bad_digest_and_nonfinite_floor(self):
        raw = {"name":"cloud.pcd", "sha256":"ab" * 32, "floor_z": .25}
        for bad in ({"name":"../other.pcd"}, {"name":r"..\other.pcd"}, {"name":"D:cloud.pcd"},
                    {"name":"."}, {"name":".."}, {"name":"cloud\u0000.pcd"},
                    {"sha256":"AB" * 32}, {"sha256":"f" * 63}, {"sha256":"g" * 64},
                    {"floor_z":float('nan')}, {"floor_z":True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read_modified(lambda d: d.update(source_pcd={**raw, **bad}))
