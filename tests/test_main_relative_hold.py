import json
import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

with patch("logging.handlers.RotatingFileHandler",
           return_value=__import__("logging").NullHandler()):
    from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
    from main_window import ControlPanel, LogPanel
from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD

from test_relative_position_backend import _FakeRobot


class MainRelativeHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.robots = {}
        for robot_id in ("reference", "follower"):
            robot = RobotInfo(robot_id, robot_id, ROBOT_TYPE_GO2)
            robot.status = STATUS_CONNECTED
            robot.conn = _FakeRobot(robot_id)
            self.manager.robots[robot_id] = robot
            self.robots[robot_id] = robot

    def tearDown(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def _wait_for_subscriptions(self):
        topic = RTC_TOPIC["LIDAR_LOCALIZATION_ODOM"]
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if all(topic in robot.conn.datachannel.pub_sub.subscriptions
                   for robot in self.robots.values()):
                return
            time.sleep(0.01)
        self.fail("manual relative hold telemetry did not start")

    def _publish_pose(self, robot_id, x=0.0, y=0.0):
        callback = self.robots[robot_id].conn.datachannel.pub_sub.subscriptions[
            RTC_TOPIC["LIDAR_LOCALIZATION_ODOM"]]
        callback({"header": {"frame_id": "odom"}, "pose": {"pose": {
            "position": {"x": x, "y": y, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }}})

    def _sport_payloads(self, robot_id, api_id):
        entries = self.robots[robot_id].conn.datachannel.pub_sub.published
        return [
            json.loads(data["parameter"])
            for topic, data, *_ in entries
            if topic == RTC_TOPIC["SPORT_MOD"]
            and data["header"]["identity"]["api_id"] == api_id
        ]

    def test_calibrated_multi_robot_hold_propagates_input_and_stops_group(self):
        self.manager.set_ground_alignment(
            "reference",
            {"reference": (0.0, 0.0, 0.0, 0.0),
             "follower": (0.0, -1.0, 0.0, 0.0)},
            {"reference": "odom", "follower": "odom"},
        )
        startup = self.manager.start_manual_relative_position_hold(
            ["reference", "follower"], "reference")
        self._wait_for_subscriptions()
        self._publish_pose("reference")
        self._publish_pose("follower")
        self.assertEqual(startup.result(timeout=2), "manual")

        self.manager.update_manual_relative_position_input(
            ["reference", "follower"], 0.0, 0.5, 0.0).result(timeout=1)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            self._publish_pose("reference")
            self._publish_pose("follower", y=-0.18)
            if self._sport_payloads("follower", SPORT_CMD["Move"]):
                break
            time.sleep(0.02)

        self.assertGreater(self._sport_payloads("reference", SPORT_CMD["Move"])[-1]["x"], 0)
        follower_move = self._sport_payloads("follower", SPORT_CMD["Move"])[-1]
        self.assertGreater(follower_move["x"], 0)
        self.assertGreater(follower_move["y"], 0)

        self.manager.update_manual_relative_position_input(
            ["reference", "follower"], 0.0, 0.0, 0.0).result(timeout=1)
        self.manager.cancel_relative_position_hold("manual").result(timeout=2)
        for robot_id in self.robots:
            self.assertTrue(self._sport_payloads(robot_id, SPORT_CMD["StopMove"]))

    def test_manual_hold_requires_current_calibration_for_all_selected_robots(self):
        self.manager.set_ground_alignment(
            "reference", {"reference": (0, 0, 0, 0)}, {"reference": "odom"})
        with self.assertRaisesRegex(RuntimeError, "校准"):
            self.manager.start_manual_relative_position_hold(
                ["reference", "follower"], "reference").result(timeout=1)

    def test_reference_slows_for_a_lagging_follower_and_resumes_when_it_catches_up(self):
        ids = ["reference", "follower"]
        self.manager.set_ground_alignment(
            "reference", {"reference": (0, 0, 0, 0), "follower": (0, 0.5, 0, 0)},
            dict.fromkeys(ids, "odom"))
        startup = self.manager.start_manual_relative_position_hold(ids)
        self._wait_for_subscriptions()
        for rid in ids:
            self._publish_pose(rid)
        startup.result(timeout=2)

        def drive_at_positions(leader_x, follower_x, throttle=1.0):
            previous_count = len(self._sport_payloads("follower", SPORT_CMD["Move"]))
            deadline = time.monotonic() + 0.4
            while time.monotonic() < deadline:
                self._publish_pose("reference", x=leader_x)
                self._publish_pose("follower", x=follower_x)
                self.manager.update_manual_relative_position_input(ids, 0, throttle, 0).result(timeout=1)
                follower_commands = self._sport_payloads("follower", SPORT_CMD["Move"])
                if len(follower_commands) > previous_count:
                    return (self._sport_payloads("reference", SPORT_CMD["Move"])[-1]["x"],
                            follower_commands[-1]["x"])
                time.sleep(0.01)
            self.fail("manual hold did not publish motion commands")

        default_speed, _ = drive_at_positions(0, 0, throttle=0.6)
        normal, aligned_follower = drive_at_positions(0, 0)
        cruise, catching_up = drive_at_positions(0.09, 0)
        slower, correction = drive_at_positions(0.21, 0)
        paused, catch_up = drive_at_positions(0.35, 0)
        resumed, _ = drive_at_positions(0.35, 0.35)
        self.assertAlmostEqual(default_speed, 0.36)
        self.assertAlmostEqual(normal, 0.60)
        self.assertAlmostEqual(aligned_follower, normal)
        self.assertAlmostEqual(cruise, normal)
        self.assertGreater(catching_up, normal)
        self.assertLessEqual(catching_up, 0.75)
        self.assertGreater(normal, slower)
        self.assertGreater(slower, paused)
        self.assertEqual(paused, 0)
        self.assertGreater(correction, slower)
        self.assertGreater(catch_up, 0)
        self.assertAlmostEqual(resumed, normal)

    def test_control_panel_enables_hold_only_for_current_calibrated_multi_selection(self):
        panel = ControlPanel(self.manager, LogPanel())
        self.addCleanup(panel.close)
        ids = ["reference", "follower"]
        panel.on_selection_changed(ids)
        self.assertFalse(panel._manual_hold_check.isEnabled())
        self.manager.set_ground_alignment(
            "reference", {"reference": (0, 0, 0, 0), "follower": (0, 1, 0, 0)},
            dict.fromkeys(ids, "odom"))
        self.assertTrue(panel._manual_hold_check.isEnabled())
        panel.on_selection_changed(ids[:1])
        self.assertTrue(panel._manual_hold_check.isHidden())
        panel.on_selection_changed(ids)
        self.robots["follower"].conn = _FakeRobot("follower")
        self.manager.robot_status_changed.emit("follower", STATUS_CONNECTED, "")
        self.assertFalse(panel._manual_hold_check.isEnabled())

    def test_missing_follower_pose_stops_entire_group_with_input_still_active(self):
        ids = ["reference", "follower"]
        self.manager.set_ground_alignment(
            "reference", {"reference": (0, 0, 0, 0), "follower": (0, 1, 0, 0)},
            dict.fromkeys(ids, "odom"))
        startup = self.manager.start_manual_relative_position_hold(ids)
        self._wait_for_subscriptions()
        for rid in ids:
            self._publish_pose(rid)
        startup.result(timeout=2)
        deadline = time.monotonic() + 1.5
        pub = self.robots["reference"].conn.datachannel.pub_sub
        topic = RTC_TOPIC["LIDAR_LOCALIZATION_ODOM"]
        while time.monotonic() < deadline:
            # An unsubscribed mock transport must stop delivering samples, just
            # as the real transport does when the feedback-loss path completes.
            callback = pub.subscriptions.get(topic)
            if callback is not None:
                callback({"header": {"frame_id": "odom"}, "pose": {"pose": {
                    "position": {"x": 0., "y": 0., "z": 0.},
                    "orientation": {"x": 0., "y": 0., "z": 0., "w": 1.},
                }}})
            self.manager.update_manual_relative_position_input(ids, 0.0, 0.5, 0.0).result(timeout=1)
            if topic not in pub.subscriptions:
                break
            time.sleep(0.025)
        self.assertNotIn("manual", self.manager._relative_position_hold_tasks)
        for rid in ids:
            self.assertNotIn(topic, self.robots[rid].conn.datachannel.pub_sub.subscriptions)
            self.assertTrue(self._sport_payloads(rid, SPORT_CMD["Move"]))
            self.assertTrue(self._sport_payloads(rid, SPORT_CMD["StopMove"]))
        self.assertFalse(self._sport_payloads("reference", SPORT_CMD["Damp"]))


if __name__ == "__main__":
    unittest.main()
