import logging
import logging.handlers
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    from backend import ROBOT_TYPE_GO2, RobotInfo, RobotManager
    from main_window import RobotListPanel


class RobotSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self.manager._thread.join, 3)
        self.addCleanup(self.manager.shutdown)
        self.panel = RobotListPanel(self.manager, None)
        self.addCleanup(self.panel.close)
        for robot_id in ("a", "b", "c", "d"):
            self.manager._robots[robot_id] = RobotInfo(robot_id, robot_id, ROBOT_TYPE_GO2)
            self.manager.robot_added.emit(robot_id)
        self.panel.resize(430, 550)
        self.panel.show()
        self.app.processEvents()
        self.selections = []
        self.panel.selectionChanged.connect(self.selections.append)

    def click_row(self, robot_id, modifiers=Qt.KeyboardModifier.NoModifier):
        label = self.panel._widget_map[robot_id]._name_lbl
        QTest.mouseClick(label, Qt.MouseButton.LeftButton, modifiers, label.rect().center())

    def test_ctrl_click_toggles_nonadjacent_rows_then_plain_click_replaces_selection(self):
        self.click_row("a")
        self.click_row("c", Qt.KeyboardModifier.ControlModifier)
        self.click_row("a", Qt.KeyboardModifier.ControlModifier)
        self.click_row("b")

        self.assertEqual(self.selections, [["a"], ["a", "c"], ["c"], ["b"]])

    def test_shift_selects_range_and_checkbox_toggles_independently(self):
        self.click_row("a")
        self.click_row("c", Qt.KeyboardModifier.ShiftModifier)
        checkbox = self.panel._widget_map["b"]._select_cb
        QTest.mouseClick(checkbox, Qt.MouseButton.LeftButton, pos=checkbox.rect().center())

        self.assertEqual(self.selections, [["a"], ["a", "b", "c"], ["a", "c"]])

    def test_mouse_press_on_selected_row_keeps_selection_until_release(self):
        self.click_row("a")
        self.click_row("c", Qt.KeyboardModifier.ControlModifier)
        label = self.panel._widget_map["c"]._name_lbl

        QTest.mousePress(label, Qt.MouseButton.LeftButton, pos=label.rect().center())
        self.assertEqual(self.panel._selected_ids(), ["a", "c"])
        QTest.mouseRelease(label, Qt.MouseButton.LeftButton, pos=label.rect().center())
        self.assertEqual(self.panel._selected_ids(), ["c"])
