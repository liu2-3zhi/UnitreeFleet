import os
import unittest
from concurrent.futures import Future
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

with patch("logging.handlers.RotatingFileHandler",
           return_value=__import__("logging").NullHandler()):
    from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
    from main_window import ControlPanel, LogPanel

from test_relative_position_backend import _FakeRobot


class ManualHoldUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self.manager._thread.join, timeout=3)
        self.addCleanup(self.manager.shutdown)
        self.ids = ["reference", "follower"]
        for rid in self.ids:
            robot = RobotInfo(rid, rid, ROBOT_TYPE_GO2)
            robot.status = STATUS_CONNECTED
            robot.conn = _FakeRobot(rid)
            self.manager.robots[rid] = robot
        self.panel = ControlPanel(self.manager, LogPanel())
        self.addCleanup(self.panel.close)
        self.panel.on_selection_changed(self.ids)
        self.transforms = {"reference": (0, 0, 0, 0), "follower": (0, 1, 0, 0)}
        self.frames = dict.fromkeys(self.ids, "odom")

    def test_confirmed_calibration_enables_hold_after_clearing_old_input(self):
        movement_panel = self.panel.get_active_panel()
        movement_panel.key_press("forward")
        self.assertGreater(self.panel._ly, 0)
        context = self.panel._input_context
        startup = Future()

        def start_hold(ids):
            self.assertEqual(ids, self.ids)
            self.assertEqual((self.panel._lx, self.panel._ly, self.panel._rx, self.panel._ry),
                             (0.0, 0.0, 0.0, 0.0))
            self.assertFalse(movement_panel._held)
            send.assert_called_once_with(self.ids, 0.0, 0.0, 0.0, 0.0, context=context)
            return startup

        with patch.object(self.manager, "send_joystick") as send, \
                patch.object(self.manager, "start_manual_relative_position_hold",
                             side_effect=start_hold) as start:
            self.manager.set_ground_alignment("reference", self.transforms, self.frames)
            self.panel._on_ground_alignment_confirmed(
                "reference", None, self.transforms, self.frames)
            self.assertTrue(self.panel._manual_hold_check.isChecked())
            start.assert_called_once_with(self.ids)
            self.panel._manual_hold_check.setChecked(False)
            self.panel._on_joystick_changed(0.0, 0.5, 0.0, 0.0)
            self.panel._tick_joystick()
            send.assert_called_with(self.ids, 0.0, 0.5, 0.0, 0.0, context=self.panel._input_context)

    def test_deselect_sends_zero_to_previously_controlled_devices(self):
        self.panel.get_active_panel().key_press("forward")
        self.assertGreater(self.panel._ly, 0)
        context = self.panel._input_context
        with patch.object(self.manager, "send_joystick") as send:
            self.panel.on_selection_changed([])
        send.assert_called_once_with(self.ids, 0.0, 0.0, 0.0, 0.0, context=context)
        self.assertEqual(self.panel._ly, 0.0)

    def test_held_key_timer_cannot_reauthorize_after_reconnect(self):
        movement = self.panel.get_active_panel()
        movement.key_press("forward")
        self.manager.robots["reference"].conn = _FakeRobot("reference")
        with patch.object(self.manager, "send_joystick") as send:
            movement._emit_values()  # repeat from the button's own timer, not a new press
            self.panel._tick_joystick()
            self.assertFalse(any(any(call.args[1:]) for call in send.call_args_list))
            self.assertFalse(movement._held)
            movement.key_press("forward")
            self.panel._tick_joystick()
            self.assertGreater(send.call_args.args[2], 0)
            self.assertTrue(self.manager.motion_context_current(send.call_args.kwargs["context"]))

    def test_failed_hold_clears_input_before_ordinary_control_resumes(self):
        self.manager.set_ground_alignment("reference", self.transforms, self.frames)
        with patch.object(self.manager, "start_manual_relative_position_hold",
                          return_value=Future()), \
                patch.object(self.manager, "cancel_relative_position_hold") as cancel, \
                patch.object(self.manager, "send_joystick") as send:
            self.panel._manual_hold_check.setChecked(True)
            self.panel.get_active_panel().key_press("forward")
            self.assertGreater(self.panel._ly, 0)
            self.panel._on_manual_hold_failed("manual", "feedback unavailable")
            self.panel._tick_joystick()
        cancel.assert_called_once_with("manual")
        self.assertFalse(self.panel._manual_hold_check.isChecked())
        self.assertEqual(self.panel._ly, 0.0)
        self.assertIn("feedback unavailable", self.panel._manual_hold_status.text())
        send.assert_called_with(self.ids, 0.0, 0.0, 0.0, 0.0, context=self.panel._input_context)
