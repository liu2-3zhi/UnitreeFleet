import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from backend import RobotManager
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

    def test_close_during_capture_does_not_leave_deleted_qt_receiver(self):
        self.dialog._active_robot_id = "go2"
        with patch.object(self.manager, "stop_lidar_capture") as stop:
            self.dialog.close()
        stop.assert_called_once_with("go2")
        self.assertTrue(self.dialog._closing)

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
