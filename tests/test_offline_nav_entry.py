"""The offline preview entry does not acquire control of the robot manager."""
import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from mapping_dialog import MappingDialog


class OfflineEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_mapping_entry_works_without_robot_and_never_calls_manager(self):
        manager = Mock()
        manager.robots = {}
        window = MappingDialog(manager)
        self.addCleanup(window.close)
        manager.reset_mock()
        self.assertTrue(window._offline_nav_btn.isEnabled())
        QTest.mouseClick(window._offline_nav_btn, Qt.MouseButton.LeftButton)
        preview = window._offline_nav_window
        self.assertTrue(preview.isVisible())
        self.assertIsNone(window._map)
        window._offline_nav_btn.click()
        self.assertIs(window._offline_nav_window, preview)
        preview.close()
        self.assertFalse(preview.isVisible())
        self.assertEqual(manager.mock_calls, [])
