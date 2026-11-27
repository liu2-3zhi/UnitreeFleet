import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotManager
from lidar_mapping import PointCloudMap
from mapping_dialog import MappingDialog


class MappingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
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

    def _add_mock_robot(self):
        self.manager.robots["go2"] = SimpleNamespace(
            id="go2", display_name="Go2", robot_type=ROBOT_TYPE_GO2, status=STATUS_CONNECTED,
        )
        self.addCleanup(self.manager.robots.pop, "go2")
        self.dialog._refresh_targets()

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

    def test_pcd_export_keeps_points_above_preview_sample_limit(self):
        points = [[float(index), 0.0, 0.0] for index in range(100_001)]
        self.dialog._map = PointCloudMap(voxel_size=None, points=points, max_points=None)

        with tempfile.TemporaryDirectory() as temp_dir:
            output = str(Path(temp_dir) / "full.pcd")
            with patch("mapping_dialog.QFileDialog.getSaveFileName", return_value=(output, "PCD")):
                self.dialog._export_pcd()
            pcd = Path(output).read_text(encoding="utf-8")

        self.assertIn("POINTS 100001", pcd)


if __name__ == "__main__":
    unittest.main()
