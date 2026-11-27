import logging
import logging.handlers
import os
import unittest
from concurrent.futures import Future
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
    from main_window import ControlPanel, LogPanel


class ManualPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self.manager._thread.join, 3)
        self.addCleanup(self.manager.shutdown)
        self.robot = RobotInfo("go2", "Go2", ROBOT_TYPE_GO2)
        self.robot.status = STATUS_CONNECTED
        self.manager._robots[self.robot.id] = self.robot
        self.panel = ControlPanel(self.manager, LogPanel())
        self.addCleanup(self.panel.close)
        self.panel.on_selection_changed([self.robot.id])

    def test_manual_precision_starts_with_requested_values_and_uses_normal_stop(self):
        future = Future()
        with patch.object(self.manager, "start_precision_move", return_value=future, create=True) as start, patch.object(
            self.manager, "cancel_precision_move", create=True
        ) as stop, patch.object(self.manager, "emergency_stop_go2") as emergency, patch.object(
            self.manager, "send_joystick"
        ) as joystick:
            self.panel._precision_inputs.set_values(-2.5, -720, 1.25)
            self.panel._precision_start_btn.click()
            start.assert_called_once_with("go2", -2.5, -720, lateral_m=1.25, speed_mps=None)
            self.panel._tick_joystick()
            joystick.assert_not_called()
            self.panel._precision_stop_btn.click()
            stop.assert_called_once_with("go2")
            emergency.assert_not_called()
            future.cancel()
            self.panel._tick_joystick()

        self.assertTrue(self.panel._precision_start_btn.isEnabled())
        self.assertFalse(self.panel._precision_stop_btn.isEnabled())

    def test_manual_precision_passes_custom_speed_to_the_manager(self):
        self.panel._precision_inputs.set_values(-1, 0, speed=0.32)
        with patch.object(self.manager, "start_precision_move", return_value=Future()) as start:
            self.panel._precision_start_btn.click()
            start.assert_called_once_with("go2", -1, 0, lateral_m=0, speed_mps=0.32)
