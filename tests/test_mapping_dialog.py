import math
import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotManager
from lidar_frames import LidarFrameMetadata
from lidar_mapping import PlanarPosePreview, PointCloudMap, transform_points
from mapping_dialog import GroundCloudCanvas, MappingDialog


class MappingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self._test_source_ns = 0
        self.archive = self.enterContext(patch("mapping_dialog.PointCloudArchive", autospec=True)).return_value
        self.dialog = MappingDialog(self.manager)

    def tearDown(self):
        self.dialog.close()
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def test_offline_demo_can_be_viewed_without_connected_robot(self):
        self.dialog._load_demo()
        self.assertIsNotNone(self.dialog._map)
        self.assertGreater(self.dialog._map.point_count, 0)
        with patch("mapping_dialog.open_point_cloud_viewer", return_value=None) as viewer:
            self.dialog._open_viewer()
        viewer.assert_called_once()

    def test_viewer_logs_why_unmerged_point_clouds_are_blocked(self):
        self._add_mock_robot("a", "Alpha")
        self._add_mock_robot("b", "Beta")
        for robot_id in ("a", "b"):
            self.dialog._target_rows[robot_id][0].setChecked(True)
        self.dialog._capture_maps = {
            "a": PointCloudMap(points=[(0, 0, 0)]),
            "b": PointCloudMap(),
        }
        with patch("mapping_dialog.QMessageBox.information"), self.assertLogs("unitree.mapping", "INFO") as logs:
            self.dialog._open_viewer()
        log = "\n".join(logs.output)
        self.assertIn("pointcloud_output_blocked operation=view reason=unmerged", log)
        self.assertIn("'name': 'Alpha'", log)
        self.assertIn("'points': 0", log)

    def _add_mock_robot(self, robot_id="go2", name="Go2"):
        self.manager.robots[robot_id] = SimpleNamespace(
            id=robot_id, display_name=name, robot_type=ROBOT_TYPE_GO2, status=STATUS_CONNECTED,
            conn=None,
        )
        self.addCleanup(self.manager.robots.pop, robot_id)
        self.dialog._refresh_targets()

    def test_joint_capture_requires_confirmation_and_merges_only_completed_scans(self):
        self._add_mock_robot("go2-a", "设备甲")
        self._add_mock_robot("go2-b", "设备乙")
        dialog = self.dialog
        dialog._target_rows["go2-b"][0].setChecked(True)
        robot_ids = ("go2-a", "go2-b")
        dialog._capture_maps = {rid: PointCloudMap(points=[(100, 100, 100)]) for rid in robot_ids}
        for cloud in dialog._capture_maps.values():
            cloud.coordinate_frame = "odom"
        dialog._pair_root = "go2-a"
        dialog._pair_edges[robot_ids] = (2, 3, 0, math.pi / 2)
        dialog._update_mark_views()
        started = Future()
        started.set_result(None)

        with patch.object(self.manager, "start_lidar_capture", return_value=started) as capture:
            self.assertTrue(dialog._apply_alignment_btn.isEnabled())
            self.assertFalse(dialog._start_btn.isEnabled())
            dialog._start_capture()
            capture.assert_not_called()
            dialog._apply_alignment_btn.click()
            self.assertIsNone(dialog._current_points())
            self.assertIsNone(dialog._merged_map)
            self.assertTrue(dialog._start_btn.isEnabled())
            dialog._start_btn.click()

        calls = {call.args[0]: call for call in capture.call_args_list}
        self.assertEqual(len(calls["go2-a"].args), 2)
        self.assertEqual(len(calls["go2-b"].args), 2)
        self.assertIsNot(calls["go2-a"].args[1], calls["go2-b"].args[1])
        self.assertIs(dialog._scan_maps["go2-a"], calls["go2-a"].args[1])
        self.assertIs(dialog._scan_maps["go2-b"], calls["go2-b"].args[1])
        self.assertFalse(dialog._merge_btn.isEnabled())
        for rid in robot_ids:
            cloud = dialog._scan_maps[rid]
            cloud.coordinate_frame = "odom"
            cloud.add_frame([(1, 0, 0), (1.01, 0, 0)])
        with patch.object(self.manager, "stop_lidar_capture", return_value=started) as stop:
            dialog._stop_btn.click()
            self.assertEqual(stop.call_count, 2)
            for rid in robot_ids:
                self.manager.lidar_capture_status.emit(rid, dialog._scan_maps[rid], False, "stop")
        self.assertTrue(dialog._merge_btn.isEnabled())
        self.assertIsNone(dialog._current_points())
        _, captured, capture_metadata = self.archive.submit.call_args.args
        self.assertEqual(captured, dialog._scan_maps)
        sampling = capture_metadata["devices"][0]["sampling"]
        self.assertIsNone(sampling["voxel_size"])
        self.assertIsNone(sampling["max_points"])
        dialog._merge_btn.click()
        dialog._alignment_future.result(timeout=3)
        dialog._poll_alignment()
        np.testing.assert_allclose(dialog._current_points(),
                                   [(1, 0, 0), (1.01, 0, 0), (2, 4, 0), (2, 4.01, 0)])
        stage, clouds, metadata = self.archive.submit.call_args.args
        self.assertTrue(stage.startswith("combined-"))
        self.assertIs(clouds["combined"], dialog._merged_map)
        self.assertIn("go2-b", metadata["poses"])
        self.assertEqual(metadata["sampling"]["point_count"], 4)

    def test_three_device_merge_keeps_close_points_after_pose_transforms(self):
        maps = {
            "a": PointCloudMap.full_resolution(),
            "b": PointCloudMap.full_resolution(),
            "c": PointCloudMap.full_resolution(),
        }
        for point_map in maps.values():
            point_map.add_frame([[0, 0, 0], [0.025, 0, 0]])
        poses = {
            "a": (0, 0, 0, 0),
            "b": (0.001, 0, 0, math.pi / 4),
            "c": (0.002, 0, 0, -math.pi / 4),
        }

        merged = MappingDialog._merge_scanned_clouds(maps, poses)

        self.assertEqual(merged.point_count, 6)
        self.assertIsNone(merged.max_points)
        self.assertIsNone(merged.voxel_size)

    def test_joint_scan_cannot_merge_if_data_is_missing_or_frame_changes(self):
        for rid in ("a", "b"):
            self._add_mock_robot(rid, rid)
            self.dialog._target_rows[rid][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {rid: PointCloudMap(points=[(0, 0, 0)]) for rid in ("a", "b")}
        for cloud in dialog._capture_maps.values():
            cloud.coordinate_frame = "odom"
        dialog._pair_root = "a"
        dialog._pair_edges[("a", "b")] = (1, 2, 0, 0)
        dialog._apply_alignment()
        started = Future()
        started.set_result(None)
        with patch.object(self.manager, "start_lidar_capture", return_value=started):
            dialog._start_capture()
        dialog._scan_maps["a"].add_frame([(1, 0, 0)])
        dialog._scan_maps["a"].coordinate_frame = "map"
        for rid in ("a", "b"):
            self.manager.lidar_capture_status.emit(rid, dialog._scan_maps[rid], False, "stop")
        self.assertFalse(dialog._merge_btn.isEnabled())
        self.assertIn("a、b", dialog._status.text())
        self.assertIsNone(dialog._current_points())

    def test_stop_failure_can_be_retried_before_finishing_capture(self):
        self._add_mock_robot()
        completed = Future()
        completed.set_result(None)
        with patch.object(self.manager, "start_lidar_capture", return_value=completed):
            self.dialog._start_capture()
        failed = Future()
        failed.set_exception(RuntimeError("stop failed"))
        with patch.object(self.manager, "stop_lidar_capture", side_effect=[failed, completed]) as stop:
            self.dialog._stop_capture()
            self.dialog._poll_operation()
            self.assertTrue(self.dialog._stop_btn.isEnabled())
            self.assertFalse(self.dialog._scan_finished)
            self.dialog._stop_capture()
            self.dialog._poll_operation()
        self.assertEqual(stop.call_count, 2)
        self.assertTrue(self.dialog._scan_finished)

    def test_ground_cloud_canvas_mouse_click_marks_nearest_xyz_point(self):
        canvas = GroundCloudCanvas()
        canvas.resize(320, 240)
        points = np.array([[-1.0, 0.0, 0.2], [1.0, 0.0, 0.4], [1.0, 0.0, 1.4]])
        canvas.set_cloud(points)
        canvas.set_marking(True)
        selected = []
        canvas.landmark_clicked.connect(lambda x, y, z: selected.append((x, y, z)))

        pixel = canvas._project(points[[2]])[0][0]
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(int(pixel[0]), int(pixel[1])))

        self.assertEqual(selected, [(1.0, 0.0, 1.4)])

    def test_ground_cloud_canvas_keeps_full_points_for_display_and_marking(self):
        canvas = GroundCloudCanvas()
        points = np.column_stack((np.arange(25_001), np.zeros(25_001), np.zeros(25_001)))

        canvas.set_cloud(points, overlay=points)

        self.assertIs(canvas._points, points)
        self.assertIs(canvas._overlay, points)

    def test_initial_pair_estimation_receives_full_captured_clouds(self):
        count = 30_001
        points = np.column_stack((np.arange(count), np.zeros(count), np.zeros(count)))
        self.dialog._capture_maps = {
            "a": PointCloudMap(voxel_size=None, points=points, max_points=None),
            "b": PointCloudMap(voxel_size=None, points=points + [0, 1, 0], max_points=None),
        }
        with patch.object(self.dialog, "_calibration_connection_changed", return_value=False), \
                patch.object(self.dialog, "_submit_alignment") as submit:
            self.dialog._start_pair_alignment(("a", "b"))

        np.testing.assert_array_equal(submit.call_args.args[4], points + [0, 1, 0])
        np.testing.assert_array_equal(submit.call_args.args[5], points)

    def test_live_point_cloud_button_previews_without_capture_and_freezes_scan(self):
        self._add_mock_robot()
        points = np.array([[0.0, 0.0, 0.2], [1.0, 1.0, 0.4]])
        with patch.object(self.manager, "set_mapping_preview") as preview, \
                patch.object(self.manager, "start_lidar_capture") as capture:
            self.dialog._preview_btn.click()
            preview.assert_called_once_with({"go2"})
            self.manager.mapping_preview_cloud.emit("go2", points, self._frame("go2"))
            np.testing.assert_array_equal(self.dialog._mark_canvas._points, points)
            self.dialog._preview_btn.click()
            preview.assert_called_with([])
            capture.assert_not_called()
        self.assertEqual(self.dialog._capture_maps["go2"].coordinate_frame, "odom")
        np.testing.assert_array_equal(self.dialog._capture_maps["go2"].snapshot(), points)

    def test_live_cloud_keeps_updating_after_left_drag_or_click(self):
        for rid in ("a", "b"):
            self._add_mock_robot(rid, rid)
            self.dialog._target_rows[rid][0].setChecked(True)
        dialog = self.dialog
        points = np.array([[0, 0, 0.1], [1, 1, 0.2]])
        canvas = dialog._mark_canvas
        canvas.resize(320, 240)
        with patch.object(self.manager, "set_mapping_preview"):
            dialog._preview_btn.click()
            self.manager.mapping_preview_cloud.emit("b", points, self._frame("b"))
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(150, 130))
            QTest.mouseMove(canvas, QPoint(180, 105))
            latest = points + [0, 0, 0.25]
            self.manager.mapping_preview_cloud.emit("b", latest, self._frame("b"))
            np.testing.assert_array_equal(canvas._points, latest)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(180, 105))
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(160, 120))
            latest = points + [0, 0, 0.5]
            self.manager.mapping_preview_cloud.emit("b", latest, self._frame("b"))

        self.assertEqual(dialog._preview_ids, {"a", "b"})
        self.assertEqual(dialog.manual_landmarks, {})
        np.testing.assert_array_equal(canvas._points, latest)
        self.assertNotEqual(canvas._yaw, 0.0)

    def test_single_device_cloud_disables_calibration_marking(self):
        self._add_mock_robot()
        dialog = self.dialog
        dialog._capture_maps["go2"] = PointCloudMap(points=[(1, 0, 0.1)])
        dialog._landmarks["go2", "other"] = [(1, 0, 0.1)]
        dialog._update_mark_views()

        self.assertIsNone(dialog._mark_robot_combo.currentData())
        self.assertFalse(dialog._mark_number.isEnabled())
        self.assertFalse(dialog._mark_clear_btn.isEnabled())
        self.assertFalse(dialog._mark_canvas._marking)
        self.assertEqual(dialog._mark_canvas._landmarks, [])
        dialog._on_landmark_clicked(2, 0, 0.1)
        self.assertEqual(dialog.manual_landmarks, {})
        self.assertEqual(dialog._landmarks, {("go2", "other"): [(1, 0, 0.1)]})

    def test_repeated_clicks_replace_the_selected_marker(self):
        self._add_mock_robot("reference")
        self._add_mock_robot("go2")
        dialog = self.dialog
        dialog._target_rows["go2"][0].setChecked(True)
        points = np.array([[0, 0, 0.1], [1, 1, 0.2], [2, 2, 0.3]])
        dialog._capture_maps["reference"] = PointCloudMap(points=points)
        dialog._capture_maps["go2"] = PointCloudMap(voxel_size=None, points=points)
        dialog._update_mark_views()
        canvas = dialog._mark_canvas
        canvas.resize(320, 240)

        def click(index):
            x, y = canvas._project(points[[index]], canvas._scene_radius)[0][0]
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(round(x), round(y)))

        click(0)
        click(1)
        self.assertEqual(dialog.manual_landmarks["go2"], ((1.0, 1.0, 0.2),))
        dialog._mark_number.setValue(2)
        click(2)
        click(0)
        expected = ((1.0, 1.0, 0.2), (0.0, 0.0, 0.1))
        self.assertEqual(dialog.manual_landmarks["go2"], expected)
        self.assertEqual(canvas._landmarks, list(expected))

    def test_reference_is_excluded_from_current_devices_and_can_be_marked_separately(self):
        for robot_id in ("a", "b", "c"):
            self._add_mock_robot(robot_id, robot_id)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {rid: PointCloudMap(points=[(0, 0, 0)]) for rid in ("a", "b", "c")}
        self.assertEqual(dialog._reference_combo.currentData(), "a")
        self.assertEqual(dialog._mark_robot_combo.findData("a"), -1)
        self.assertEqual(dialog._mark_robot_combo.currentData(), "b")

        dialog._reference_combo.setCurrentIndex(dialog._reference_combo.findData("b"))
        self.assertEqual(dialog._mark_robot_combo.findData("b"), -1)
        self.assertEqual(dialog._selected_pair(), ("b", "a"))
        dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData("c"))
        dialog._on_landmark_clicked(1, 2, 3)
        dialog._mark_reference_check.click()
        self.assertEqual(dialog._mark_canvas._owner_name, "b")
        dialog._on_landmark_clicked(4, 5, 6)
        self.assertEqual(dialog.manual_landmarks["b"], ((4, 5, 6),))
        self.assertEqual(dialog.manual_landmarks["c"], ((1, 2, 3),))
        self.assertEqual(dialog._selected_pair(), ("b", "c"))

        dialog._target_rows["a"][0].setChecked(False)
        dialog._target_rows["c"][0].setChecked(False)
        self.assertIsNone(dialog._mark_robot_combo.currentData())
        self.assertFalse(dialog._mark_robot_combo.isEnabled())
        self.assertEqual(dialog._mark_canvas._owner_name, "b")
        self.assertFalse(dialog._guess_btn.isEnabled())

    def test_landmark_names_peer_while_cloud_keeps_its_owner(self):
        for robot_id, name in (("a", "宇凡的"), ("b", "学校的")):
            self._add_mock_robot(robot_id, name)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {
            "a": PointCloudMap(points=[(1, 0, 0)]),
            "b": PointCloudMap(points=[(2, 0, 0)]),
        }
        dialog._update_mark_views()

        dialog._on_landmark_clicked(2, 0, 0)
        self.assertEqual(dialog._mark_canvas._owner_name, "学校的")
        self.assertIn("对应 宇凡的", dialog._mark_title.text())
        self.assertEqual(dialog._mark_canvas._landmark_name, "宇凡的")
        self.assertEqual(dialog.manual_landmarks, {"b": ((2, 0, 0),)})

        dialog._mark_reference_check.click()
        dialog._on_landmark_clicked(1, 0, 0)
        self.assertEqual(dialog._mark_canvas._owner_name, "宇凡的")
        self.assertIn("对应 学校的", dialog._mark_title.text())
        self.assertEqual(dialog._mark_canvas._landmark_name, "学校的")
        self.assertEqual(dialog.manual_landmarks, {"a": ((1, 0, 0),), "b": ((2, 0, 0),)})

    def test_landmark_pairs_are_preserved_without_leaking_into_other_pairs(self):
        for robot_id in ("a", "b", "c"):
            self._add_mock_robot(robot_id, robot_id)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {rid: PointCloudMap(points=[(0, 0, 0)]) for rid in ("a", "b", "c")}
        dialog._update_mark_views()
        dialog.set_manual_landmarks("a", ((1, 0, 0), (2, 0, 0)))
        dialog.set_manual_landmarks("b", ((3, 0, 0), (4, 0, 0)))
        original = dialog.manual_landmarks

        dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData("c"))
        self.assertEqual(dialog.manual_landmarks, {})
        dialog.set_manual_landmarks("c", ((5, 0, 0), (6, 0, 0)))
        self.assertEqual(dialog.manual_landmarks, {"c": ((5, 0, 0), (6, 0, 0))})
        with patch.object(dialog, "_start_pair_alignment") as refine:
            dialog._compare_clouds()
        refine.assert_not_called()

        dialog._reference_combo.setCurrentIndex(dialog._reference_combo.findData("b"))
        dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData("a"))
        self.assertEqual(dialog.manual_landmarks, original)
        pose = (2.0, 0.0, 0.0, 0.0)
        with patch("mapping_dialog.refine_planar_alignment", return_value=pose) as refine:
            dialog._compare_clouds()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        refine.assert_called_once()
        self.assertEqual(refine.call_args.args[2], pose)
        self.assertEqual(refine.call_args.kwargs.get("landmark_pairs"), (original["a"], original["b"]))

    def test_ground_cloud_canvas_renders_origin_at_center_and_supports_orbit(self):
        canvas = GroundCloudCanvas()
        canvas.resize(320, 240)
        canvas.set_cloud(np.array([[1.0, 0.0, 0.0]]),
                         origins=(("Go2", (0.0, 0.0, 0.0), "#74c7ec"),))
        canvas.show()
        self.app.processEvents()

        projected, _depth, _radius = canvas._project(np.zeros((1, 3)))
        np.testing.assert_allclose(projected[0], [160.0, 120.0])
        image = canvas.grab().toImage()
        self.assertEqual(image.pixelColor(160, 120).name(), "#74c7ec")

        initial, _depth, _radius = canvas._project(np.array([[1.0, 0.0, 0.0]]))
        canvas.set_marking(True)
        clicked = []
        canvas.landmark_clicked.connect(lambda *point: clicked.append(point))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
        QTest.mouseMove(canvas, QPoint(130, 80))
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(130, 80))
        rotated, _depth, _radius = canvas._project(np.array([[1.0, 0.0, 0.0]]))

        self.assertNotEqual(canvas._yaw, 0.0)
        self.assertFalse(np.allclose(initial, rotated))
        self.assertEqual(clicked, [])

        angles = canvas._yaw, canvas._pitch
        QTest.mousePress(canvas, Qt.MouseButton.RightButton, pos=QPoint(100, 80))
        QTest.mouseMove(canvas, QPoint(130, 100))
        QTest.mouseRelease(canvas, Qt.MouseButton.RightButton, pos=QPoint(130, 100))
        moved, _depth, _radius = canvas._project(np.array([[1.0, 0.0, 0.0]]))
        np.testing.assert_allclose(moved - rotated, [[30, 20]])
        self.assertEqual((canvas._yaw, canvas._pitch), angles)
        self.assertEqual(clicked, [])
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.CrossCursor)
        x, y = moved[0]
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(round(x), round(y)))
        self.assertEqual(clicked, [(1.0, 0.0, 0.0)])
        canvas.close()

    def test_ground_cloud_canvas_does_not_invent_device_center_without_pose(self):
        canvas = GroundCloudCanvas()
        canvas.set_cloud(np.array([[1.0, 0.0, 0.0]]))

        self.assertEqual(canvas._origins, ())

    def test_mark_view_uses_captured_robot_body_center(self):
        self._add_mock_robot("go2-a", "设备甲")
        self.dialog._target_rows["go2-a"][0].setChecked(True)
        point_map = PointCloudMap(points=[(1.0, 0.0, 0.0)])
        point_map.capture_metadata = {
            "last": {"robot_center": (0.42, -0.13, 0.08, 0.7)}
        }
        self.dialog._capture_maps = {"go2-a": point_map}

        self.dialog._update_mark_views()

        self.assertEqual(self.dialog._mark_canvas._origins,
                         (("设备甲", (0.42, -0.13, 0.08), "#74c7ec"),))

    def test_three_robot_landmark_and_comparison_views_show_device_names(self):
        self._add_mock_robot("go2-a", "设备甲")
        self._add_mock_robot("go2-b", "设备乙")
        self._add_mock_robot("go2-c", "设备丙")
        self.dialog._target_rows["go2-b"][0].setChecked(True)
        self.dialog._target_rows["go2-c"][0].setChecked(True)
        self.dialog._capture_maps = {
            robot_id: PointCloudMap(voxel_size=None, points=[[index, 0, 0]])
            for index, robot_id in enumerate(("go2-a", "go2-b", "go2-c"))
        }
        self.dialog._pair_edges[("go2-a", "go2-c")] = (0, 0, 0, 0)
        self.dialog._mark_robot_combo.setCurrentIndex(
            self.dialog._mark_robot_combo.findData("go2-c"))

        self.assertEqual(self.dialog._mark_title.text(),
                         "点云 设备丙 · 对应 设备甲")
        self.assertEqual(self.dialog._mark_canvas._owner_name, "设备丙")
        self.assertIn("蓝色 设备甲", self.dialog._comparison_title.text())
        self.assertIn("红色 设备丙", self.dialog._comparison_title.text())
        self.assertIn("设备甲", self.dialog._comparison_canvas._owner_name)
        self.assertIn("设备丙", self.dialog._comparison_canvas._owner_name)

    def test_pair_guesses_display_named_origins_and_chain_to_first_reference(self):
        for robot_id, name in (("a", "设备甲"), ("b", "设备乙"), ("c", "设备丙")):
            self._add_mock_robot(robot_id, name)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {
            robot_id: PointCloudMap(voxel_size=None, points=[(0, 0, 0), (1, 1, 1)])
            for robot_id in ("a", "b", "c")
        }
        dialog._capture_maps["a"].capture_metadata = {
            "last": {"robot_center": (0.2, 0.1, 0.0, 0.0)}}
        dialog._capture_maps["b"].capture_metadata = {
            "last": {"robot_center": (0.4, 0.3, 0.0, 0.0)}}
        dialog._capture_maps["c"].capture_metadata = {
            "last": {"robot_center": (0.7, -0.1, 0.0, 0.0)}}
        for cloud in dialog._capture_maps.values():
            cloud.coordinate_frame = "odom"
        dialog._update_mark_views()
        results = [(1.0, 2.0, 0.2, math.pi / 2), (2.0, 0.0, 0.1, -math.pi / 2)]
        with patch("mapping_dialog.estimate_planar_preview",
                   side_effect=[PlanarPosePreview((pose,)) for pose in results]) as solver:
            for target, source, pose in zip(("a", "b"), ("b", "c"), results):
                dialog._reference_combo.setCurrentIndex(dialog._reference_combo.findData(target))
                dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData(source))
                self.assertTrue(dialog._guess_btn.isEnabled())
                dialog._guess_btn.click()
                dialog._alignment_future.result(timeout=3)
                dialog._poll_alignment()
                origins = dialog._comparison_canvas._origins
                self.assertIn(self.manager.robots[source].display_name, origins[1][0])
                reference_center = dialog._capture_maps[target].capture_metadata["last"]["robot_center"]
                source_center = dialog._capture_maps[source].capture_metadata["last"]["robot_center"]
                expected_source_center = transform_points([source_center[:3]], pose)[0]
                np.testing.assert_allclose(origins[0][1], reference_center[:3])
                np.testing.assert_allclose(origins[1][1], expected_source_center)
                self.assertFalse(dialog._confirm_pair_btn.isEnabled())
                self.assertIsNone(self.manager.ground_alignment)
                result = SimpleNamespace(pose=pose, constrained=False)
                with patch("mapping_dialog.refine_planar_candidate", return_value=result) as refine:
                    dialog._compare_btn.click()
                    dialog._alignment_future.result(timeout=3)
                    dialog._poll_alignment()
                self.assertEqual(refine.call_args.args[2], pose)
                self.assertIn("精配准已完成", dialog._status.text())
                self.assertTrue(dialog._confirm_pair_btn.isEnabled())
                dialog._confirm_pair_btn.click()
        self.assertEqual(solver.call_count, 2)
        self.assertIsNone(dialog._alignment_future)
        self.assertTrue(dialog._apply_alignment_btn.isEnabled())
        dialog._apply_alignment_btn.click()
        reference, poses, _frames = self.manager.ground_alignment
        self.assertEqual(reference, "a")
        np.testing.assert_allclose(poses["b"], results[0], atol=1e-9)
        np.testing.assert_allclose(poses["c"], (1, 4, 0.3, 0), atol=1e-9)

        dialog._reference_combo.setCurrentIndex(dialog._reference_combo.findData("a"))
        dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData("c"))
        dialog._set_pair_options(("a", "c"), ((2.0, 4.0, 0.3, 0.0),), "bad-loop", refined=True)
        with self.assertLogs("unitree.mapping", "INFO") as logs:
            dialog._confirm_pair()
        self.assertIn("consistent=False translation_m=1.000", "\n".join(logs.output))
        self.assertIn("闭环偏差过大", dialog._status.text())
        dialog._set_pair_options(("a", "c"), ((1.04, 4.0, 0.3, 0.02),), "good-loop", refined=True)
        dialog._confirm_pair()
        self.assertIn("闭环校验通过", dialog._status.text())
        self.assertEqual(set(dialog._pair_edges), {("a", "b"), ("b", "c")})
        dialog._reference_combo.setCurrentIndex(dialog._reference_combo.findData("b"))
        dialog._mark_robot_combo.setCurrentIndex(dialog._mark_robot_combo.findData("c"))

        for rid in ("b", "c"):
            dialog.set_manual_landmarks(rid, [(0, 0, 0), (1, 0, 0)])
        with patch("mapping_dialog.refine_planar_alignment", return_value=(1, 0, 0, 0)) as refine:
            dialog._compare_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        refine.assert_called_once()
        self.assertEqual(dialog._pair_candidate[:2], ("b", "c"))
        self.assertTrue(dialog._confirm_pair_btn.isEnabled())
        self.assertFalse(dialog._apply_alignment_btn.isEnabled())
        dialog._discard_pair_btn.click()
        self.assertFalse(dialog._confirm_pair_btn.isEnabled())
        self.assertTrue(dialog._start_btn.isEnabled())

    def test_unreliable_pair_guess_cannot_be_confirmed(self):
        for robot_id in ("a", "b"):
            self._add_mock_robot(robot_id, robot_id)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {rid: PointCloudMap(points=[(0, 0, 0)]) for rid in ("a", "b")}
        dialog._update_mark_views()
        with self.assertLogs("unitree.mapping", "INFO") as logs:
            dialog._guess_btn.click()
            attempt = dialog._alignment_job[2]
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        log = "\n".join(logs.output)
        self.assertIn(f"pointcloud_alignment_started attempt={attempt}", log)
        self.assertIn(f"attempt={attempt} outcome=rejected reason=insufficient_downsampled_points", log)
        self.assertIn(f"pointcloud_alignment_finished attempt={attempt} kind=pair candidates=0", log)
        self.assertFalse(dialog._confirm_pair_btn.isEnabled())
        self.assertFalse(dialog._apply_alignment_btn.isEnabled())
        self.assertIn("无法可靠估算", dialog._status.text())
        self.assertEqual(dialog._comparison_canvas._origins, ())

    def _prepare_motion_candidates(self):
        dialog = self.dialog
        for rid in ("a", "b"):
            self._add_mock_robot(rid, rid)
            self.manager.robots[rid].conn = object()
            dialog._target_rows[rid][0].setChecked(True)
            dialog._capture_maps[rid] = PointCloudMap(points=[(0, 0, 0)])
            dialog._capture_maps[rid].coordinate_frame = "odom"
            dialog._calibration_connections[rid] = self.manager.robots[rid].conn
            self.addCleanup(setattr, self.manager.robots[rid], "conn", None)
        poses = ((0.0, 0.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.1))
        dialog._set_pair_options(("a", "b"), poses, "initial")
        dialog._update_mark_views()
        return poses

    def _frame(self, rid, *, captured=None, received=None, source_ns=None):
        now = monotonic()
        self._test_source_ns += 1
        source_ns = self._test_source_ns if source_ns is None else source_ns
        return LidarFrameMetadata(
            "odom", source_ns, "device", source_ns, now if received is None else received,
            now if captured is None else captured, None,
            getattr(self.manager.robots[rid], "conn", None))

    def _feed_motion_frames(self, point, *, captured=None):
        cloud = np.repeat(np.array([point]), 40, axis=0)
        cloud[:, 1] += np.arange(40) * 0.1
        for _ in range(4):
            for rid in ("a", "b"):
                self.dialog._on_preview_cloud(rid, cloud, self._frame(rid, captured=captured))

    def test_move_localization_reads_both_samples_and_selects_a_pose_automatically(self):
        poses = self._prepare_motion_candidates()
        dialog = self.dialog
        moved = Future()
        self.assertFalse(dialog._localize_btn.isEnabled())
        with patch.object(self.manager, "set_mapping_preview") as preview, \
                patch.object(self.manager, "start_precision_move", return_value=moved) as move, \
                patch("mapping_dialog.localize_planar_candidates", return_value=poses[1]) as solve:
            dialog._localize_btn.click()
            move.assert_not_called()
            preview.assert_not_called()
            dialog._allow_motion.click()
            dialog._motion_distance.setValue(40)
            dialog._motion_direction.setCurrentIndex(1)
            dialog._localize_btn.click()
            preview.assert_called_once_with({"a", "b"})
            move.assert_not_called()
            self._feed_motion_frames((9.0, 0.0, 0.0), captured=dialog._motion.collect_after - 0.01)
            self.assertEqual(dialog._preview_history, {})
            self._feed_motion_frames((1.0, 0.0, 0.0))
            dialog._poll_operation()
            self.assertEqual(move.call_args.args, ("b", -0.4, 0))
            self._feed_motion_frames((9.0, 0.0, 0.0))
            moved.set_result(None)
            dialog._poll_operation()
            self._feed_motion_frames((9.0, 0.0, 0.0), captured=dialog._motion.collect_after - 0.01)
            self.assertEqual(dialog._preview_history, {})
            # Advance the simulated scan boundary to avoid sleeping through the real settle delay.
            dialog._motion.collect_after = monotonic()
            self._feed_motion_frames((2.0, 0.0, 0.0))
            dialog._poll_operation()
            if dialog._alignment_future is not None:
                dialog._alignment_future.result(timeout=3)
                dialog._poll_operation()
            preview.assert_called_with([])
        self.assertEqual(dialog._pair_options, (poses[1],))
        self.assertFalse(dialog._confirm_pair_btn.isEnabled())
        self.assertTrue(dialog._compare_btn.isEnabled())
        self.assertEqual(solve.call_args.args[-1], poses)
        np.testing.assert_array_equal(solve.call_args.args[0][:, 0], np.full(40, 1))
        np.testing.assert_array_equal(solve.call_args.args[2][:, 0], np.full(40, 2))

    def test_cancel_motion_localization_stops_the_current_device(self):
        poses = self._prepare_motion_candidates()
        dialog = self.dialog
        dialog._allow_motion.click()
        with patch.object(self.manager, "set_mapping_preview") as preview, \
                patch.object(self.manager, "start_precision_move", return_value=Future()), \
                patch.object(self.manager, "cancel_precision_move", return_value=Future()) as cancel:
            dialog._localize_btn.click()
            self._feed_motion_frames((1.0, 0.0, 0.0))
            dialog._poll_operation()
            dialog._cancel_localize_btn.click()
            cancel.assert_called_once_with("b")
            cancel.return_value.set_result(None)
            dialog._poll_operation()
            preview.assert_called_with([])
        self.assertIsNone(dialog._motion)
        self.assertEqual(dialog._pair_options, poses)
        self.assertTrue(dialog._localize_btn.isEnabled())

    def test_switching_alignment_alternatives_moves_the_estimated_origin(self):
        for robot_id in ("a", "b"):
            self._add_mock_robot(robot_id, robot_id)
            self.dialog._target_rows[robot_id][0].setChecked(True)
        dialog = self.dialog
        dialog._capture_maps = {rid: PointCloudMap(points=[(0, 0, 0)]) for rid in ("a", "b")}
        for cloud in dialog._capture_maps.values():
            cloud.capture_metadata = {"last": {"robot_center": (0.0, 0.0, 0.0, 0.0)}}
        dialog._update_mark_views()
        poses = ((1.0, 2.0, 0.0, 0.0), (2.0, 4.0, 0.0, 0.1))
        with patch("mapping_dialog.estimate_planar_preview", return_value=PlanarPosePreview(poses)):
            dialog._guess_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        self.assertEqual(dialog._candidate_combo.count(), 2)
        np.testing.assert_allclose(dialog._comparison_canvas._origins[1][1], poses[0][:3])
        dialog._candidate_combo.setCurrentIndex(1)
        np.testing.assert_allclose(dialog._comparison_canvas._origins[1][1], poses[1][:3])
        self.assertFalse(dialog._apply_alignment_btn.isEnabled())
        constrained = SimpleNamespace(pose=poses[1], constrained=True)
        with patch("mapping_dialog.refine_planar_candidate",
                   side_effect=[None, constrained]) as refine:
            dialog._compare_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
            self.assertFalse(dialog._confirm_pair_btn.isEnabled())
            self.assertEqual(dialog._candidate_combo.currentIndex(), 1)
            dialog._compare_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        self.assertEqual(refine.call_count, 2)
        self.assertEqual(refine.call_args.args[2], poses[1])
        self.assertIn("弱约束方向保留估算值", dialog._status.text())
        self.assertIn("对比点云后确认", dialog._status.text())
        self.assertTrue(dialog._confirm_pair_btn.isEnabled())
        self.assertEqual(dialog._pair_edges, {})
        archive_metadata = self.archive.submit.call_args.args[2]
        self.assertTrue(archive_metadata["refinement_constrained"])
        dialog._confirm_pair_btn.click()
        self.assertEqual(dialog._pair_edges[("a", "b")], poses[1])

    def test_provisional_preview_persists_without_confirming_or_authorizing_motion(self):
        self._prepare_motion_candidates()
        dialog = self.dialog
        for rid, x in (("a", .1), ("b", .6)):
            dialog._capture_maps[rid].capture_metadata = {"last": {"robot_center": (x, 0, .3)}}
        poses = ((1.1, 0., 0., 0.), (-1., .2, .02, 0.))
        dialog._allow_motion.setChecked(True)
        with patch("mapping_dialog.estimate_planar_preview",
                   return_value=PlanarPosePreview(poses, True, "weak_evidence")):
            dialog._guess_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        self.assertIn("机身中心 ΔX 1.60", dialog._comparison_title.text())
        self.assertIn("仅供核查", dialog._status.text())
        self.assertTrue(self.archive.submit.call_args.args[2]["provisional"])
        self.assertEqual(self.archive.submit.call_args.args[2]["preview_reason"], "weak_evidence")
        self.assertFalse(dialog._allow_motion.isEnabled())
        self.assertFalse(dialog._localize_btn.isEnabled())
        self.assertFalse(dialog._confirm_pair_btn.isEnabled())
        self.assertFalse(dialog._apply_alignment_btn.isEnabled())
        dialog._candidate_combo.setCurrentIndex(1)
        self.assertIn("仅供核查", dialog._comparison_title.text())
        self.assertIn("机身中心 ΔX -0.50", dialog._comparison_title.text())
        self.assertIn("仅供核查", dialog._comparison_canvas._origins[1][0])
        with patch("mapping_dialog.refine_planar_candidate") as auto:
            dialog._compare_btn.click()
            dialog._start_pair_alignment(("a", "b"), poses[1], seed_kind="candidate")
            auto.assert_not_called()
        dialog._start_motion_localization()
        dialog._confirm_pair()
        dialog._apply_alignment()
        self.assertIsNone(dialog._motion)
        self.assertIsNone(dialog._alignment_future)
        self.assertFalse(dialog._pair_edges)
        self.assertIsNone(self.manager.ground_alignment)
        self.assertIn("至少两对", dialog._status.text())

    def test_provisional_without_centers_requires_successful_independent_marker_refinement(self):
        self._prepare_motion_candidates()
        dialog = self.dialog
        pose = (1.25, -.2, 0., 0.)
        with patch("mapping_dialog.estimate_planar_preview",
                   return_value=PlanarPosePreview((pose,), True, "weak_evidence")):
            dialog._guess_btn.click()
            dialog._alignment_future.result(timeout=3)
            dialog._poll_alignment()
        self.assertIn("点云坐标变换", dialog._comparison_title.text())
        self.assertIn("odom", dialog._comparison_title.text())
        self.assertIn("X 1.25", dialog._comparison_title.text())
        self.assertIn("不是两机相对位置", dialog._comparison_title.text())
        source_marks = [(0., 0., .2), (1., 0., .3), (0., 1., .4)]
        target_marks = [(x+.75, y, z) for x, y, z in source_marks]
        dialog.set_manual_landmarks("a", target_marks)
        dialog.set_manual_landmarks("b", source_marks)
        verified = (.75, 0., 0., 0.)
        with patch("mapping_dialog.refine_planar_alignment", side_effect=[None, verified]) as solver:
            for success in (False, True):
                dialog._compare_btn.click()
                dialog._alignment_future.result(timeout=3)
                dialog._poll_alignment()
                self.assertEqual(dialog._confirm_pair_btn.isEnabled(), success)
                self.assertEqual(dialog._pair_provisional, not success)
            self.assertEqual(solver.call_args.kwargs["landmark_pairs"],
                             (tuple(source_marks), tuple(target_marks)))
            np.testing.assert_allclose(solver.call_args.args[2], verified, atol=1e-10)
        self.assertFalse(self.archive.submit.call_args.args[2]["provisional"])
        self.assertEqual(self.archive.submit.call_args.args[2]["seed_kind"], "markers")
        self.assertEqual(self.archive.submit.call_args.args[2]["preceding_preview_reason"], "weak_evidence")
        dialog._confirm_pair_btn.click()
        self.assertEqual(dialog._pair_edges[("a", "b")], verified)

    def test_mouse_landmark_pairs_provide_planar_seed(self):
        source = [(0.0, 0.0, 0.1), (1.0, 0.0, 0.2), (0.0, 1.0, 0.3)]
        target = [(2.0, -1.0, 0.4), (2.0, 0.0, 0.5), (1.0, -1.0, 0.6)]

        pose = self.dialog._initial_pose(source, target)

        self.assertAlmostEqual(pose[0], 2.0)
        self.assertAlmostEqual(pose[1], -1.0)
        self.assertAlmostEqual(pose[2], 0.3)
        self.assertAlmostEqual(pose[3], np.pi / 2)

    def test_apply_alignment_emits_transforms_before_building_the_map(self):
        self._add_mock_robot("go2-a", "设备甲")
        self._add_mock_robot("go2-b", "设备乙")
        self.dialog._selected_robot_ids = {"go2-a", "go2-b"}
        self.dialog._capture_maps = {
            robot_id: PointCloudMap(voxel_size=None, points=[[0, 0, 0]])
            for robot_id in self.dialog._selected_robot_ids
        }
        self.dialog._pair_root = "go2-a"
        self.dialog._pair_edges[("go2-a", "go2-b")] = (1, 2, 0, 0.2)
        observed = []
        self.dialog.alignment_confirmed.connect(lambda *args: observed.append(args))

        self.dialog._apply_alignment()
        self.assertFalse(observed)
        for cloud in self.dialog._capture_maps.values():
            cloud.coordinate_frame = "odom"
        previous_connection = object()
        self.dialog._calibration_connections["go2-b"] = previous_connection
        self.dialog._apply_alignment()
        self.assertFalse(observed)
        self.assertIsNone(self.manager.ground_alignment)
        del self.dialog._calibration_connections["go2-b"]
        self.dialog._apply_alignment()

        self.assertEqual(len(observed), 1)
        reference_id, aligned_map, transforms, frames = observed[0]
        self.assertEqual(reference_id, "go2-a")
        self.assertIsNone(aligned_map)
        self.assertEqual(transforms["go2-b"], (1, 2, 0, 0.2))
        self.assertEqual(frames["go2-b"], "odom")

    def test_close_and_escape_stop_capture_and_reopened_dialog_receives_frames(self):
        self._add_mock_robot()
        for close_with_escape in (False, True):
            with self.subTest(escape=close_with_escape):
                self.dialog.show()
                started, stopped = Future(), Future()
                with patch.object(self.manager, "start_lidar_capture", return_value=started):
                    self.dialog._start_capture()
                with patch.object(self.manager, "stop_lidar_capture", return_value=stopped) as stop:
                    if close_with_escape:
                        QTest.keyClick(self.dialog, Qt.Key.Key_Escape)
                    else:
                        self.dialog.close()
                stop.assert_called_once_with("go2")
                self.assertFalse(self.dialog.isVisible())
                self.dialog.show()
                started.set_exception(RuntimeError("old start"))
                stopped.set_result(None)
                QTest.qWait(100)
                self.assertTrue(self.dialog._start_btn.isEnabled())
                self.assertNotIn("old start", self.dialog._status.text())

        started = Future()
        started.set_result(None)
        with patch.object(self.manager, "start_lidar_capture", return_value=started):
            self.dialog._start_capture()
        current_map = self.dialog._map
        self.manager.lidar_capture_frame.emit("go2", current_map, 37, 52)
        self.assertIn("52", self.dialog._stats.text())
        self.manager.lidar_capture_status.emit("go2", current_map, False, "已停止")

    def test_auto_stop_unlocks_controls_and_ignores_stale_signals(self):
        self._add_mock_robot()
        started = Future()
        started.set_result(None)
        with patch.object(self.manager, "start_lidar_capture", return_value=started):
            self.dialog._start_capture()
            previous_map = self.dialog._map
            self.manager.lidar_capture_status.emit("go2", previous_map, False, "连接已断开")
            self.assertTrue(self.dialog._start_btn.isEnabled())
            self.assertTrue(self.dialog._demo_btn.isEnabled())
            self.assertEqual(self.dialog._status.text(), "连接已断开")
            self.dialog._start_capture()

        self.manager.lidar_capture_status.emit("go2", previous_map, False, "上一轮已停止")
        self.manager.lidar_capture_frame.emit("go2", previous_map, 37, 52)
        self.assertTrue(self.dialog._stop_btn.isEnabled())
        self.assertNotIn("上一轮", self.dialog._status.text())
        self.assertNotIn("52", self.dialog._stats.text())
        self.manager.lidar_capture_status.emit("go2", self.dialog._map, False, "已停止")

    def test_capture_keeps_sampling_notice_when_another_device_reports_a_frame(self):
        self._add_mock_robot("a", "设备甲")
        self._add_mock_robot("b", "设备乙")
        sampled = PointCloudMap(voxel_size=0.05, points=[(0, 0, 0), (1, 1, 1)], max_points=1)
        unsampled = PointCloudMap(points=[(0, 0, 0)])
        self.dialog._active_robot_ids = {"a", "b"}
        self.dialog._scan_maps = {"a": sampled, "b": unsampled}
        self.addCleanup(self.dialog._active_robot_ids.clear)

        self.manager.lidar_capture_frame.emit("b", unsampled, 1, 1)

        self.assertIn("已按空间采样", self.dialog._stats.text())
        self.assertIn("设备甲", self.dialog._stats.text())
        self.assertNotIn("设备乙", self.dialog._stats.text())

    def test_viewer_and_pcd_export_keep_points_above_previous_sample_limit(self):
        points = [[float(index), 0.0, 0.0] for index in range(100_001)]
        self.dialog._map = PointCloudMap(voxel_size=None, points=points, max_points=None)
        with patch("mapping_dialog.open_point_cloud_viewer") as view:
            self.dialog._open_viewer()
        self.assertEqual(len(view.call_args.args[0]), 100_001)

        with tempfile.TemporaryDirectory() as temp_dir:
            output = str(Path(temp_dir) / "full.pcd")
            with patch("mapping_dialog.QFileDialog.getSaveFileName", return_value=(output, "PCD")):
                self.dialog._export_pcd()
            pcd = Path(output).read_text(encoding="utf-8")

        self.assertIn("POINTS 100001", pcd)


if __name__ == "__main__":
    unittest.main()
