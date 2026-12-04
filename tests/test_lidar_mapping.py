import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lidar_mapping import (
    PointCloudMap,
    PlanarRegistration,
    estimate_planar_candidates,
    estimate_planar_frame,
    go2_centers_separated,
    registration_attempt,
    register_planar_frame,
    parse_native_lidar_message,
    parse_pose_message,
    synthetic_demo,
    transform_points,
)


class LidarMappingTests(unittest.TestCase):
    def test_default_map_preserves_subvoxel_points_and_has_no_point_cap(self):
        point_map = PointCloudMap()
        points = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]])

        point_map.add_frame(points)

        np.testing.assert_array_equal(point_map.snapshot(), points)
        self.assertIsNone(point_map.voxel_size)
        self.assertIsNone(point_map.max_points)

    def test_full_resolution_only_deduplicates_identical_coordinates(self):
        point_map = PointCloudMap.full_resolution()

        point_map.add_frame([[0, 0, 0], [0.025, 0, 0], [0.025, 0, 0]])
        point_map.add_frame([[-0.0, 0, 0], [0.034, 0, 0], [0.025, 0, 0]])

        self.assertEqual(point_map.snapshot().tolist(), [[0, 0, 0], [0.025, 0, 0], [0.034, 0, 0]])

    def test_add_frame_transforms_points_and_downsamples_voxels(self):
        point_map = PointCloudMap(voxel_size=1.0)

        point_map.add_frame(
            [[0.0, 0.0, 0.0], [0.2, 0.0, 0.2], [2.0, 0.0, 0.0]],
            pose=(1.0, 2.0, 3.0, math.pi / 2),
        )

        points = point_map.get_points()
        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points, [[1.0, 2.0, 3.0], [1.0, 4.0, 3.0]])

    def test_planar_cloud_registration_refines_a_coarse_ground_marker_pose(self):
        rng = np.random.default_rng(21)
        local_points = np.column_stack((
            rng.uniform(-3.0, 4.0, 900),
            rng.uniform(-2.0, 2.0, 900),
            rng.uniform(0.0, 1.4, 900),
        ))
        true_pose = (2.0, -1.0, 0.2, math.radians(15))
        target_map = PointCloudMap(voxel_size=0.04)
        target_map.add_frame(local_points, pose=true_pose)

        estimate = register_planar_frame(
            local_points,
            target_map.snapshot(),
            initial_pose=(2.18, -0.86, 0.2, math.radians(18)),
        )

        self.assertIsNotNone(estimate)
        self.assertAlmostEqual(estimate[0], true_pose[0], delta=0.06)
        self.assertAlmostEqual(estimate[1], true_pose[1], delta=0.06)
        self.assertAlmostEqual(estimate[3], true_pose[3], delta=math.radians(1.2))

    def test_planar_cloud_registration_rejects_nonoverlap_and_degenerate_clouds(self):
        rng = np.random.default_rng(14)
        source = np.column_stack((
            rng.uniform(-1.0, 1.0, 400),
            rng.uniform(-1.0, 1.0, 400),
            rng.uniform(0.0, 1.0, 400),
        ))
        distant_target = transform_points(source, (10.0, 0.0, 0.0, 0.0))

        with self.assertLogs("unitree.mapping.solver", level="DEBUG") as logs:
            self.assertIsNone(register_planar_frame(source, distant_target, (0.0, 0.0, 0.0, 0.0)))
        self.assertIn("reason=insufficient_correspondences", "\n".join(logs.output))

        line = np.column_stack((np.linspace(-2.0, 2.0, 100), np.zeros(100), np.linspace(0.0, 1.0, 100)))
        with self.assertLogs("unitree.mapping.solver", level="DEBUG") as logs:
            self.assertIsNone(register_planar_frame(line, line, (0.0, 0.0, 0.0, 0.0)))
        self.assertIn("reason=degenerate_geometry", "\n".join(logs.output))

    def test_fine_registration_aligns_walls_despite_different_dense_floor_crops(self):
        from lidar_mapping import refine_planar_alignment

        rng = np.random.default_rng(42)

        def scan(floor_left, floor_right, wall_left, wall_right):
            floor = rng.uniform((floor_left, -4, -0.009), (floor_right, 4, 0.009), (11000, 3))
            side_wall = rng.uniform((wall_left, 1.82, 0.12), (wall_right, 1.834, 2.0), (900, 3))
            cross_wall = rng.uniform((2.27, -0.5, 0.2), (2.283, 1.75, 1.9), (330, 3))
            return np.concatenate((floor, side_wall, cross_wall))

        pose = (1.7, -0.85, 0.12, math.radians(12))
        source = scan(-5, 4.8, -3, 3)
        target = transform_points(scan(-2, 7, -1.5, 4.5), pose)
        seed = (2.06, -1.07, 0.17, math.radians(18))

        estimate = refine_planar_alignment(source, target, seed)

        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate[:3], pose[:3], atol=0.025)
        self.assertAlmostEqual(estimate[3], pose[3], delta=math.radians(0.5))

    def test_fine_registration_rejects_floor_without_xy_constraints(self):
        from lidar_mapping import refine_planar_alignment, refine_planar_candidate

        rng = np.random.default_rng(43)
        source = rng.uniform((-3, -3, -0.008), (3, 3, 0.008), (900, 3))
        target = rng.uniform((-2, -2, -0.008), (4, 4, 0.008), (900, 3))

        self.assertIsNone(refine_planar_alignment(source, target, (0, 0, 0, 0)))
        self.assertIsNone(refine_planar_candidate(source, target, (0, 0, 0, 0)))

    def test_live_candidate_refines_supported_directions_without_moving_to_the_other_side(self):
        from lidar_mapping import refine_planar_alignment, refine_planar_candidate

        root = Path(__file__).parent / "testdata" / "pointcloud"
        cases = (
            ("live-20261129-190911-refine", ("5403fc59", "5c2cd5b1"),
             (-0.54152286, -0.10235547, 0.0, -0.04092675)),
            ("live-20261129-191204-static", ("学校的", "宇凡的"),
             (-0.63985082, -0.10495915, 0.0, 0.00100812)),
        )
        for fixture, devices, seed in cases:
            with self.subTest(fixture=fixture):
                folder = root / fixture
                capture = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
                source, target = (
                    PointCloudMap.from_pcd(folder / capture["clouds"][name]["file"]).snapshot()
                    for name in devices
                )

                self.assertIsNone(refine_planar_alignment(source, target, seed))
                alignment = refine_planar_candidate(source, target, seed)

                self.assertIsNotNone(alignment)
                self.assertTrue(alignment.constrained)
                self.assertAlmostEqual(alignment.pose[0], seed[0], delta=0.10)
                self.assertAlmostEqual(alignment.pose[1], seed[1], delta=0.10)
                self.assertLess(alignment.pose[2], -0.025)

    def test_live_reversed_pair_prefers_and_refines_the_structure_supported_pose(self):
        from lidar_mapping import refine_planar_candidate

        root = (Path(__file__).parent / "testdata" / "pointcloud"
                / "live-20261129-193210-side-by-side-reversed")
        capture = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        names = ("学校的", "宇凡的")
        source, target = (
            PointCloudMap.from_pcd(root / capture["clouds"][name]["file"]).snapshot()
            for name in names
        )
        centers = tuple(np.asarray(capture["metadata"]["devices"][name]["center"])
                        for name in names)
        candidates = estimate_planar_candidates(source, target, robot_centers=centers)

        self.assertTrue(candidates)
        self.assertLess(candidates[0][0], -0.40)
        result = refine_planar_candidate(source, target, candidates[0])
        self.assertIsNotNone(result)
        dx, dy, _ = transform_points([centers[0]], result.pose)[0] - centers[1]
        self.assertLess(dy, -abs(dx))
        self.assertLess(abs(math.degrees(result.pose[3])), 15)

    def test_live_sparse_overlap_returns_a_reciprocally_supported_candidate(self):
        root = Path(__file__).parent / "testdata" / "pointcloud" / "live-20261129-194749-static"
        capture = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        devices = ("学校的", "宇凡的")
        source, target = (PointCloudMap.from_pcd(root / capture["clouds"][name]["file"]).snapshot()
                          for name in devices)
        centers = tuple(np.asarray(capture["metadata"]["devices"][name]["center"])
                        for name in devices)

        with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
            candidates = estimate_planar_candidates(source, target, robot_centers=centers)

        self.assertEqual(len(candidates), 1)
        self.assertTrue(go2_centers_separated(candidates[0], *centers))
        self.assertIn("reciprocal_coarse", "\n".join(logs.output))

    def test_live_side_by_side_alignment_survives_switching_the_reference(self):
        from lidar_mapping import refine_planar_candidate

        root = (Path(__file__).parent / "testdata" / "pointcloud"
                / "live-20261129-201737-side-by-side-reversed")
        capture = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        devices = ("学校的", "宇凡的")
        source, target = (PointCloudMap.from_pcd(root / capture["clouds"][name]["file"]).snapshot()
                          for name in devices)
        centers = tuple(np.asarray(capture["metadata"]["devices"][name]["center"])
                        for name in devices)

        forward = estimate_planar_candidates(source, target, robot_centers=centers)
        reverse = estimate_planar_candidates(target, source, robot_centers=centers[::-1])
        self.assertEqual(len(forward), 1)
        self.assertEqual(len(reverse), 1)
        source_in_target = transform_points([centers[0]], forward[0])
        dx, dy, _ = source_in_target[0] - centers[1]
        self.assertLess(dy, -abs(dx))
        np.testing.assert_allclose(transform_points(source_in_target, reverse[0])[0], centers[0], atol=0.03)
        self.assertAlmostEqual(forward[0][3] + reverse[0][3], 0.0, delta=math.radians(1))
        self.assertIsNotNone(refine_planar_candidate(target, source, reverse[0]))

    def test_fine_registration_uses_markers_along_an_underconstrained_wall(self):
        from lidar_mapping import refine_planar_alignment

        rng = np.random.default_rng(62)
        floor = rng.uniform((-3, -2, -0.01), (3, 2, 0.01), (2200, 3))
        wall = rng.uniform((-3, 1.8, 0.1), (3, 1.806, 1.2), (450, 3))
        source = np.concatenate((floor, wall))
        pose = (-0.8, -0.12, -0.04, math.radians(4))
        target = transform_points(source, pose)
        marks = np.array(((-1.5, 1.80, 0.4), (0.9, 1.80, 0.8), (2.0, 1.80, 0.5)))
        paired_marks = transform_points(marks, pose)
        seed = (-0.68, -0.16, 0.0, math.radians(5))

        self.assertIsNone(refine_planar_alignment(source, target, seed))
        estimate = refine_planar_alignment(source, target, seed, landmark_pairs=(marks, paired_marks))
        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate, pose, atol=0.025)

        paired_marks[1, 0] += 0.6
        self.assertIsNone(refine_planar_alignment(
            source, target, seed, landmark_pairs=(marks, paired_marks)))

    def test_fine_registration_uses_all_centimeter_spaced_points(self):
        from lidar_mapping import _registration_normals, refine_planar_alignment

        u, v = np.indices((72, 72)).reshape(2, -1) * 0.01
        zero = np.zeros_like(u)
        source = np.concatenate((np.column_stack((u, v, zero)),
                                 np.column_stack((u, zero, v)),
                                 np.column_stack((zero, u, v))))
        pose = (0.023, -0.035, 0.018, math.radians(2))
        target = transform_points(source, pose)

        with patch("lidar_mapping._registration_normals", wraps=_registration_normals) as normals:
            estimate = refine_planar_alignment(source, target, (0, 0, 0, 0))

        self.assertEqual([len(call.args[0]) for call in normals.call_args_list],
                         [len(source), len(target)])
        np.testing.assert_allclose(estimate, pose, atol=0.001)

    @staticmethod
    def _localization_fixture():
        rng = np.random.default_rng(77)
        floor = rng.uniform((-3, -3, -0.007), (3, 3, 0.007), (3000, 3))
        corner = np.concatenate((
            rng.uniform((0.8, 1.47, 0.12), (2.8, 1.48, 1.8), (600, 3)),
            rng.uniform((2.8, 0.25, 0.12), (2.81, 1.47, 1.8), (450, 3)),
        ))
        common = np.concatenate((floor, corner, corner * (-1, -1, 1)))
        hidden = rng.uniform((0.35, -1.05, 0.34), (1.24, -1.04, 1.78), (420, 3))
        return common, hidden

    def test_moved_view_resolves_rotation_using_new_structure(self):
        from lidar_mapping import localize_planar_candidates

        common, hidden = self._localization_fixture()
        pose = (1.33, -0.64, 0.08, math.radians(17))
        candidates = ((1.31, -0.66, 0.07, math.radians(198)),
                      (1.36, -0.60, 0.08, math.radians(16)))
        source_after = np.concatenate((common, hidden))
        target = transform_points(source_after, pose)

        estimate = localize_planar_candidates(common, target, source_after, target, candidates)

        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate, pose, atol=0.025)

    def test_moved_view_preserves_tied_candidates(self):
        from lidar_mapping import localize_planar_candidates

        common, hidden = self._localization_fixture()
        symmetric = np.concatenate((common, hidden, hidden * (-1, -1, 1)))
        with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
            estimate = localize_planar_candidates(
                common, symmetric, symmetric, symmetric,
                ((0, 0, 0, 0), (0, 0, 0, math.pi)),
            )

        self.assertIsNone(estimate)
        self.assertIn("reason=ambiguous_new_structure", "\n".join(logs.output))

    def test_moved_view_ignores_new_floor_and_unchanged_structure(self):
        from lidar_mapping import localize_planar_candidates

        common, _ = self._localization_fixture()
        rng = np.random.default_rng(12)
        new_floor = rng.uniform((4, -3, -0.007), (6, 3, 0.007), (1500, 3))
        changed = np.concatenate((common, new_floor))
        with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
            estimate = localize_planar_candidates(
                common, common, changed, common,
                ((0, 0, 0, 0), (0, 0, 0, math.pi)),
            )

        self.assertIsNone(estimate)
        self.assertIn("reason=no_new_structure", "\n".join(logs.output))

    def test_moved_view_does_not_select_unshared_new_structure(self):
        from lidar_mapping import localize_planar_candidates

        common, hidden = self._localization_fixture()
        source_after = np.concatenate((common, hidden))

        with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
            estimate = localize_planar_candidates(
                common, common, source_after, common,
                ((0, 0, 0, 0), (0, 0, 0, math.pi)),
            )

        self.assertIsNone(estimate)
        self.assertIn("reason=weak_new_structure", "\n".join(logs.output))

    def test_estimate_logs_sparse_cloud_rejection_with_attempt(self):
        token = registration_attempt.set("test-pair")
        try:
            with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
                self.assertEqual(estimate_planar_candidates([], []), ())
        finally:
            registration_attempt.reset(token)

        summary = "\n".join(logs.output)
        self.assertIn("attempt=test-pair", summary)
        self.assertIn("reason=insufficient_downsampled_points", summary)
        self.assertIn("source_points=0 target_points=0", summary)

    def test_automatic_planar_estimate_finds_offset_and_heading_with_partial_overlap(self):
        rng = np.random.default_rng(27)
        landmarks = ((-3.0, -1.0, 0.4), (0.0, 0.0, 0.8),
                     (2.0, 2.3, 0.5), (3.0, -2.0, 1.2))
        points = np.concatenate([
            rng.normal(center, (0.36, 0.23, 0.18), size=(240, 3))
            for center in landmarks
        ])
        pose = (4.3, -2.1, 0.24, math.radians(72))
        source = points[:820]
        target = transform_points(points[170:], pose)

        estimate = estimate_planar_frame(source, target)

        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate[:3], pose[:3], atol=0.12)
        self.assertAlmostEqual(estimate[3], pose[3], delta=math.radians(2.0))

    def test_live_pcd_estimate_with_distinct_robots_rejects_floor_dominated_matches(self):
        root = (Path(__file__).parent / "testdata" / "pointcloud"
                / "live-20261129-131922")
        devices = json.loads((root / "metadata.json").read_text(encoding="utf-8"))["devices"]
        school, yufan = (devices[name] for name in ("学校的", "宇凡的"))
        school_cloud, yufan_cloud = (PointCloudMap.from_pcd(root / item["file"]).snapshot()
                                     for item in (school, yufan))

        for source, target, centers in (
            (school_cloud, yufan_cloud, (school["robot_center"], yufan["robot_center"])),
            (yufan_cloud, school_cloud, (yufan["robot_center"], school["robot_center"])),
        ):
            with self.subTest(centers=centers), self.assertLogs("unitree.mapping.solver") as logs:
                self.assertEqual(estimate_planar_candidates(source, target, robot_centers=centers), ())
                self.assertIn("outcome=rejected_unverified_geometry", "\n".join(logs.output))

    def test_estimate_keeps_coarse_pose_for_shared_floor_and_one_wall(self):
        rng = np.random.default_rng(831)
        floor = rng.uniform((-3, -2, 0), (3, 2, 0), (2000, 3))
        wall = rng.uniform((-2.6, 1.8, 0.20), (2.7, 1.8, 1.2), (350, 3))
        points = np.concatenate((floor, wall))
        centers = ((-1.6, 0.2, 0.32), (0.0, 0.0, 0.32))

        with self.assertLogs("unitree.mapping.solver") as logs:
            candidates = estimate_planar_candidates(points, points, robot_centers=centers)

        self.assertEqual(len(candidates), 1)
        np.testing.assert_allclose(candidates[0], (0, 0, 0, 0), atol=0.05)
        self.assertIn("coarse_fallback", "\n".join(logs.output))

    def test_estimate_does_not_keep_coarse_pose_for_floor_alone(self):
        rng = np.random.default_rng(832)
        floor = rng.uniform((-3, -2, 0), (3, 2, 0), (800, 3))
        centers = ((-1.6, 0.2, 0.32), (0.0, 0.0, 0.32))

        self.assertEqual(estimate_planar_candidates(floor, floor, robot_centers=centers), ())

    def test_estimate_keeps_feature_match_with_separate_odom_origins(self):
        rng = np.random.default_rng(833)
        floor = rng.uniform((-3, -2, 0), (3, 2, 0), (2000, 3))
        wall = rng.uniform((-2.6, 1.8, 0.20), (2.7, 1.8, 1.2), (600, 3))
        points = np.concatenate((floor, wall))
        pose = (-0.8, -0.12, -0.04, math.radians(4))
        center = (-0.29, 0.0, 0.32)

        candidates = estimate_planar_candidates(
            points, transform_points(points, pose), robot_centers=(center, center))

        self.assertTrue(candidates)
        np.testing.assert_allclose(candidates[0], pose, atol=0.06)

    def test_estimate_prefers_elevated_structure_over_a_floor_dominated_refinement(self):
        rng = np.random.default_rng(834)
        floor = rng.uniform((-2, -2, 0), (2, 2, 0), (2800, 3))
        obstacles = np.concatenate((
            rng.uniform((1.1, 0.8, 0.45), (1.8, 1.5, 0.95), (430, 3)),
            rng.uniform((-1.4, 1.3, 0.40), (-0.7, 1.9, 1.1), (390, 3)),
        ))
        source = np.concatenate((floor, obstacles))
        alongside = (0.06, 0.65, 0.0, 0.0)
        quarter_turn = (0.75, 0.0, 0.0, math.pi / 2)
        target = transform_points(source, alongside)
        seeds = ([(pose[0], pose[1], pose[3]) for pose in (quarter_turn, alongside)], 0.6)
        center = (-0.29, 0.0, 0.32)

        def refine(_source, _target, pose, *, models):
            return PlanarRegistration(quarter_turn, False) if pose[3] else None

        with (patch("lidar_mapping._registration_seeds", return_value=seeds),
              patch("lidar_mapping.register_planar_frame", side_effect=lambda _s, _t, pose, **kw: pose),
              patch("lidar_mapping._refine_planar_alignment", side_effect=refine)):
            candidates = estimate_planar_candidates(source, target, robot_centers=(center, center))

        self.assertEqual(candidates, (alongside,))

    def test_live_side_by_side_capture_prefers_the_observed_lateral_position(self):
        from lidar_mapping import _registration_normals

        root = Path(__file__).parent / "testdata" / "pointcloud"
        for fixture in ("live-20261129-181108-side-by-side", "live-20261129-181805-side-by-side"):
            folder = root / fixture
            capture = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            metadata = capture["metadata"]
            placement = metadata["observed_placement"]
            left, right = placement["left_robot"], placement["right_robot"]
            clouds = {name: PointCloudMap.from_pcd(folder / capture["clouds"][name]["file"]).snapshot()
                      for name in (left, right)}
            centers = {name: np.asarray(metadata["devices"][name]["center"]) for name in (left, right)}

            # The observed placement is a qualitative oracle, not a prior to the solver.
            # 181108 exercises both reference choices. On 181805 a localized high-return
            # alias must not outrank the globally supported lateral pose.
            directions = [(left, right, 1)]
            if fixture == "live-20261129-181108-side-by-side":
                directions.append((right, left, -1))
            for source, target, sign in directions:
                with self.subTest(fixture=fixture, source=source):
                    pair = (centers[source], centers[target])
                    with patch("lidar_mapping._registration_normals", wraps=_registration_normals) as normals:
                        candidates = estimate_planar_candidates(clouds[source], clouds[target],
                                                                robot_centers=pair)
                    self.assertCountEqual([len(c.args[0]) for c in normals.call_args_list],
                                          [len(clouds[source]), len(clouds[target])])
                    # The ranking should improve the preview, not silently turn these
                    # ambiguous scans into an automatically accepted unique match.
                    self.assertGreater(len(candidates), 1)
                    dx, dy, _ = transform_points([pair[0]], candidates[0])[0] - pair[1]
                    self.assertGreater(sign * dy, abs(dx))
                    self.assertLess(abs(math.degrees(candidates[0][3])), 15)

    def test_landmarks_use_local_floor_height_and_exclude_the_body(self):
        from lidar_mapping import _nearby_raised_xy, _registration_floor_plane

        center = np.array([10., -6., 2.31])
        x, y = np.meshgrid(np.arange(-4, 4, 0.4), np.arange(-4, 4, 0.4))
        floor = np.column_stack((10 + x.ravel(), -6 + y.ravel(), 2 + 0.12*x.ravel() - 0.06*y.ravel()))
        # A dense tabletop must not be mistaken for the floor.
        table = floor[::3] + (0, 0, 0.90)
        plane = _registration_floor_plane(np.concatenate((table, floor)), center)
        np.testing.assert_allclose(plane, (0.12, -0.06, 2.0), atol=1e-8)
        points = np.array([[11.0, -6., 2.12 + 0.45],  # outside the footprint and above body height
                           [11.0, -6., 2.12 + 0.35],  # high world Z but low relative to this ramp
                           [10.2, -6., 2.75], [13., -6., 3.0]])
        np.testing.assert_array_equal(_nearby_raised_xy(points, center, plane), points[:1, :2])
        self.assertIsNone(_registration_floor_plane(floor[:8], center))
        # When only a few ground returns get through, don't accept a surface
        # above the body as the ground plane just because it has more support.
        occluded = np.concatenate((floor[:8], floor + (0, 0, 0.80)))
        self.assertIsNone(_registration_floor_plane(occluded, center))

    def test_shared_landmark_votes_ignore_scan_density_and_reference_choice(self):
        from lidar_mapping import _inverse_planar_pose, _nearby_landmark_support

        centers = (np.array([0., 0., 0.3]), np.array([8., -5., 0.3]))
        pose = (8., -6., 0.0, math.pi / 2)
        offsets = np.array([(x, y) for x in np.arange(-2, 3)*0.16 for y in np.arange(-2, 3)*0.16
                            if math.hypot(x, y) < 0.36])
        source = np.array([1., 0.78]) + offsets
        target = np.column_stack((-source[:, 1], source[:, 0])) + pose[:2]
        score, count = _nearby_landmark_support(source, target, centers, pose)
        self.assertGreater(score, .99)
        self.assertGreaterEqual(count, 12)
        duplicate = np.concatenate((source, np.repeat(source[:1], 500, axis=0)))
        np.testing.assert_allclose(_nearby_landmark_support(duplicate, target, centers, pose),
                                   (score, count), atol=1e-6)
        np.testing.assert_allclose(_nearby_landmark_support(target, source, centers[::-1],
                                                            _inverse_planar_pose(pose)),
                                   (score, count), atol=1e-6)
        # These returns match perfectly but all lie on the other robot.
        source = np.array([1., 0.]) + offsets
        target = np.column_stack((-source[:, 1], source[:, 0])) + pose[:2]
        self.assertIsNone(_nearby_landmark_support(source, target, centers, pose))

    def test_distinct_robots_can_be_located_from_shared_surfaces(self):
        rng = np.random.default_rng(30)
        floor = rng.uniform((-2, -2, -0.005), (3, 2, 0.005), (1500, 3))
        wall = rng.uniform((-2, 1.99, 0), (3, 2, 1.6), (750, 3))
        cross = rng.uniform((2.99, -1.4, 0), (3, 2, 1.1), (600, 3))
        source = np.concatenate((floor, wall, cross))
        pose = (0.88, -0.1, 0.03, math.radians(7))
        centers = ((-0.28, 0, 0.32), (-0.28, 0, 0.32))

        candidates = estimate_planar_candidates(
            source, transform_points(source, pose), robot_centers=centers)

        self.assertTrue(candidates)
        np.testing.assert_allclose(candidates[0], pose, atol=0.025)

    def test_automatic_planar_estimate_rejects_symmetric_geometry(self):
        rng = np.random.default_rng(11)
        corner = rng.normal((2.0, 1.2, 0.5), (0.3, 0.15, 0.2), (260, 3))
        mirrored = corner * (-1.0, -1.0, 1.0)
        points = np.concatenate((corner, mirrored))
        target = transform_points(points, (0.6, -2.0, 0.15, math.radians(38)))

        self.assertIsNone(estimate_planar_frame(points, target))
        with self.assertLogs("unitree.mapping.solver", level="INFO") as logs:
            candidates = estimate_planar_candidates(points, target)
        self.assertEqual(len(candidates), 2)
        self.assertIn("outcome=ambiguous candidates=2", "\n".join(logs.output))
        for x, y, z, _ in candidates:
            np.testing.assert_allclose((x, y, z), (0.6, -2.0, 0.15), atol=0.05)
        separation = math.remainder(candidates[0][3] - candidates[1][3], math.tau)
        self.assertAlmostEqual(abs(separation), math.pi, delta=math.radians(2))

    def test_automatic_planar_estimate_uses_shared_low_features_on_different_floor_crops(self):
        rng = np.random.default_rng(124)
        low_features = np.concatenate([
            rng.normal(center, scale, (180, 3))
            for center, scale in (
                ((-1.0, 1.1, 0.13), (0.25, 0.06, 0.012)),
                ((2.8, -1.2, 0.13), (0.05, 0.36, 0.013)),
                ((0.7, -2.2, 0.12), (0.23, 0.06, 0.012)),
            )
        ])
        source_only = rng.normal((-5.0, 2.2, 0.72), (0.07, 0.16, 0.16), (220, 3))
        target_only = rng.normal((7.2, 1.9, 0.55), (0.22, 0.09, 0.16), (220, 3))
        source_floor = rng.uniform((-7.0, -3.1, -0.02), (3.8, 4.6, 0.02), (8000, 3))
        target_floor = rng.uniform((-2.9, -4.8, -0.02), (8.0, 3.0, 0.02), (7700, 3))
        source = np.concatenate((source_floor, low_features[:400], source_only))
        pose = (2.6, -1.9, 0.15, math.radians(22))
        target = transform_points(np.concatenate((target_floor, low_features[70:], target_only)), pose)

        estimate = estimate_planar_frame(source, target)

        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate[:3], pose[:3], atol=0.14)
        self.assertAlmostEqual(estimate[3], pose[3], delta=math.radians(4))

    def test_automatic_planar_estimate_matches_walls_observed_at_different_heights(self):
        rng = np.random.default_rng(212)

        def scan(floor_low, floor_high, wall_low, wall_high):
            floor = rng.uniform((*floor_low, -0.009), (*floor_high, 0.009), (7000, 3))
            walls = [
                rng.uniform((x0, y0, wall_low), (x1, y1, wall_high), (450, 3))
                for x0, y0, x1, y1 in (
                    (-2.8, 1.1, 2.1, 1.115),
                    (2.1, -0.8, 2.115, 1.1),
                    (-1.2, -1.9, 0.4, -1.885),
                )
            ]
            return np.concatenate((floor, *walls))

        pose = (1.8, -0.63, 0.11, math.radians(19))
        source = scan((-5.1, -3.8), (3.7, 3.3), 0.08, 0.24)
        target = transform_points(scan((-2.6, -4.0), (5.3, 2.8), 0.59, 1.12), pose)

        estimate = estimate_planar_frame(source, target)

        self.assertIsNotNone(estimate)
        np.testing.assert_allclose(estimate[:3], pose[:3], atol=0.12)
        self.assertAlmostEqual(estimate[3], pose[3], delta=math.radians(2))

    def test_projected_distance_likelihood_prefers_complete_structure_over_decoy_wall(self):
        import cv2

        from lidar_mapping import _registration_distance_likelihood

        # The decoy exactly matches the dominant wall, but omits the shorter
        # cross-wall. The bidirectional field checks the complete structure.
        rng = np.random.default_rng(93)
        dominant = np.column_stack((
            rng.normal(2.0, 0.018, 260),
            rng.uniform(-2.0, 2.0, 260),
        ))
        cross_wall = np.column_stack((
            rng.uniform(-0.8, 0.8, 120),
            rng.normal(-1.2, 0.018, 120),
        ))
        source = np.concatenate((dominant, cross_wall))
        target = source + rng.normal(0.0, 0.025, source.shape)
        decoy = dominant.copy()

        complete_score = _registration_distance_likelihood(cv2, source, target)
        decoy_score = _registration_distance_likelihood(cv2, decoy, target)
        oversized = np.column_stack((np.linspace(0, 50, 30), np.zeros(30)))

        self.assertGreater(complete_score, decoy_score + 0.08)
        self.assertIsNone(_registration_distance_likelihood(cv2, oversized, oversized))

    def test_automatic_planar_estimate_rejects_weak_3d_overlap(self):
        rng = np.random.default_rng(18)
        volume = rng.uniform((-2.0, -2.0, 0.0), (2.0, 2.0, 4.0), size=(620, 3))
        floor = rng.uniform((-2.0, -2.0, 0.0), (2.0, 2.0, 0.0), size=(620, 3))

        self.assertEqual(estimate_planar_candidates(volume, floor), ())

    def test_pcd_ascii_round_trip_and_binary_is_rejected(self):
        point_map = PointCloudMap(voxel_size=None)
        point_map.add_frame([[1, 2, 3], [4, 5, 6]])

        pcd = point_map.to_pcd()
        restored = PointCloudMap.from_pcd(pcd)
        np.testing.assert_allclose(restored.get_points(), [[1, 2, 3], [4, 5, 6]])

        with self.assertRaisesRegex(ValueError, "DATA ascii"):
            PointCloudMap.from_pcd(pcd.replace("DATA ascii", "DATA binary"))

    def test_pcd_ascii_round_trip_preserves_float64_precision(self):
        point = np.array([[0.12345678912345678, -0.9876543219876543, 1.000000000000001]])
        point_map = PointCloudMap(voxel_size=None, points=point, max_points=None)

        pcd = point_map.to_pcd()
        restored = PointCloudMap.from_pcd(pcd)

        self.assertIn("SIZE 8 8 8\n", pcd)
        np.testing.assert_array_equal(restored.snapshot(), point)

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

    def test_cap_counts_every_point_from_rejected_voxels(self):
        point_map = PointCloudMap(voxel_size=0.1, max_points=1)

        point_map.add_frame([[0, 0, 0], [1, 0, 0], [1.01, 0, 0]])

        self.assertEqual(point_map.point_count, 1)
        self.assertEqual(point_map.dropped_points, 2)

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

    def test_pcd_import_default_preserves_more_than_old_capture_limit(self):
        point_map = PointCloudMap.full_resolution()
        points = np.column_stack((np.arange(300_001), np.zeros(300_001), np.zeros(300_001)))
        point_map.add_frame(points)

        restored = PointCloudMap.from_pcd(point_map.to_pcd())

        self.assertEqual(restored.point_count, 300_001)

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
