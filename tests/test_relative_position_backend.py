import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

with patch("logging.handlers.RotatingFileHandler", return_value=__import__("logging").NullHandler()):
    from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
from unitree_webrtc_connect.constants import RTC_TOPIC, SPORT_CMD


class _FakePubSub:
    def __init__(self):
        self.channel = type("Channel", (), {"readyState": "open"})()
        self.subscriptions = {}
        self.published = []

    def subscribe(self, topic, callback=None):
        self.subscriptions[topic] = callback

    def unsubscribe(self, topic):
        self.published.append(("unsubscribe", topic))

    def publish_without_callback(self, topic, data=None, msg_type=None):
        self.published.append((topic, data, msg_type))


class _FakeRobot:
    def __init__(self, robot_id):
        self.datachannel = type("DataChannel", (), {"pub_sub": _FakePubSub()})()


class RelativePositionBackendTests(unittest.TestCase):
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
        topic = RTC_TOPIC["LF_SPORT_MOD_STATE"]
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if all(topic in robot.conn.datachannel.pub_sub.subscriptions
                   for robot in self.robots.values()):
                return topic
            time.sleep(0.01)
        self.fail("relative-position telemetry subscriptions did not start")

    def _publish_pose(self, robot_id, x, y=0.0, yaw=0.0):
        topic = RTC_TOPIC["LF_SPORT_MOD_STATE"]
        callback = self.robots[robot_id].conn.datachannel.pub_sub.subscriptions[topic]
        callback({"data": {"position": [x, y], "imu_state": {"rpy": [0.0, 0.0, yaw]}}})

    def _publish_lidar_pose(self, robot_id, x, y=0.0, yaw=0.0):
        topic = RTC_TOPIC["LIDAR_LOCALIZATION_ODOM"]
        callback = self.robots[robot_id].conn.datachannel.pub_sub.subscriptions[topic]
        callback({"pose": {"pose": {
            "position": {"x": x, "y": y, "z": 0.0},
            "orientation": {
                "x": 0.0, "y": 0.0,
                "z": __import__("math").sin(yaw / 2),
                "w": __import__("math").cos(yaw / 2),
            },
        }}})

    def test_hold_waits_for_poses_corrects_followers_and_cleans_up_on_cancel(self):
        markers = {
            "reference": {"x_m": 0, "y_m": 0, "z_m": 0, "yaw_rad": 0},
            "follower": {"x_m": 1, "y_m": 0, "z_m": 0, "yaw_rad": 0},
        }
        startup = self.manager.start_relative_position_hold(
            ["reference", "follower"], markers, "reference", "test-hold")
        topic = self._wait_for_subscriptions()

        competing = self.manager.start_relative_position_hold(
            ["reference", "follower"], markers, "reference", "competing-hold")
        with self.assertRaisesRegex(RuntimeError, "设备已参与"):
            competing.result(timeout=2)

        self._publish_pose("reference", 0)
        self._publish_pose("follower", 0)
        self.assertEqual(startup.result(timeout=2), "test-hold")

        deadline = time.monotonic() + 1
        follower_pub = self.robots["follower"].conn.datachannel.pub_sub
        while time.monotonic() < deadline:
            self._publish_pose("reference", 0)
            self._publish_pose("follower", -0.5)
            if any(entry[0] == RTC_TOPIC["SPORT_MOD"] for entry in follower_pub.published):
                break
            time.sleep(0.04)

        move_requests = [entry for entry in follower_pub.published
                         if entry[0] == RTC_TOPIC["SPORT_MOD"]
                         and entry[1]["header"]["identity"]["api_id"] == SPORT_CMD["Move"]]
        self.assertTrue(move_requests)

        self.manager.cancel_relative_position_hold("test-hold").result(timeout=2)

        stop_requests = [entry for entry in follower_pub.published
                         if entry[0] == RTC_TOPIC["SPORT_MOD"]
                         and entry[1]["header"]["identity"]["api_id"] == SPORT_CMD["StopMove"]]
        self.assertTrue(stop_requests)
        self.assertNotIn(topic, follower_pub.subscriptions)
        self.assertNotIn(topic, self.robots["reference"].conn.datachannel.pub_sub.subscriptions)
        self.assertNotIn("test-hold", self.manager._relative_position_hold_robots)

    def test_cancel_during_initial_pose_wait_releases_the_reserved_robots(self):
        markers = {
            "reference": (0, 0, 0, 0),
            "follower": (1, 0, 0, 0),
        }
        startup = self.manager.start_relative_position_hold(
            ["reference", "follower"], markers, "reference", "pending-hold")
        topic = self._wait_for_subscriptions()

        self.manager.cancel_relative_position_hold("pending-hold").result(timeout=2)

        with self.assertRaises(Exception):
            startup.result(timeout=2)
        self.assertNotIn(topic, self.robots["reference"].conn.datachannel.pub_sub.subscriptions)
        self.assertNotIn(topic, self.robots["follower"].conn.datachannel.pub_sub.subscriptions)
        self.assertNotIn("pending-hold", self.manager._relative_position_hold_robots)

    def test_emergency_stop_cancels_relative_hold_before_damping(self):
        markers = {"reference": (0, 0, 0, 0), "follower": (1, 0, 0, 0)}
        startup = self.manager.start_relative_position_hold(
            ["reference", "follower"], markers, "reference", "emergency-hold")
        self._wait_for_subscriptions()
        self._publish_pose("reference", 0)
        self._publish_pose("follower", 0)
        self.assertEqual(startup.result(timeout=2), "emergency-hold")
        self.manager.emergency_stop_go2(["reference", "follower"])
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and "emergency-hold" in self.manager._relative_position_hold_tasks:
            time.sleep(0.02)
        self.assertNotIn("emergency-hold", self.manager._relative_position_hold_tasks)

    def test_lidar_localization_odometry_is_preferred_when_available(self):
        markers = {"reference": (0, 0, 0, 0), "follower": (1, 0, 0, 0)}
        startup = self.manager.start_relative_position_hold(
            ["reference", "follower"], markers, "reference", "lidar-hold")
        self._wait_for_subscriptions()
        for robot_id in self.robots:
            self._publish_pose(robot_id, 0)
            self._publish_lidar_pose(robot_id, 0)
        startup.result(timeout=2)

        follower_pub = self.robots["follower"].conn.datachannel.pub_sub
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            self._publish_pose("reference", 0)
            self._publish_pose("follower", 0)
            self._publish_lidar_pose("reference", 0)
            self._publish_lidar_pose("follower", -0.5)
            if any(entry[0] == RTC_TOPIC["SPORT_MOD"] for entry in follower_pub.published):
                break
            time.sleep(0.04)

        self.assertTrue(any(
            entry[0] == RTC_TOPIC["SPORT_MOD"]
            and entry[1]["header"]["identity"]["api_id"] == SPORT_CMD["Move"]
            for entry in follower_pub.published
        ))
        self.manager.cancel_relative_position_hold("lidar-hold").result(timeout=2)

    def test_hold_shares_existing_sport_pose_subscription(self):
        robot = self.robots["follower"]
        pub = robot.conn.datachannel.pub_sub
        topic = RTC_TOPIC["LF_SPORT_MOD_STATE"]
        received = []
        existing_callback = lambda message: received.append(message)
        pub.subscriptions[topic] = existing_callback

        startup = self.manager.start_relative_position_hold(
            ["reference", "follower"],
            {"reference": (0, 0, 0, 0), "follower": (1, 0, 0, 0)},
            "reference", "shared-sport-topic")
        self._wait_for_subscriptions()
        self._publish_pose("reference", 0)
        self._publish_pose("follower", 0)
        self.assertEqual(startup.result(timeout=2), "shared-sport-topic")

        self.assertTrue(received)
        self.manager.cancel_relative_position_hold("shared-sport-topic").result(timeout=2)
        self.assertIs(pub.subscriptions[topic], existing_callback)


if __name__ == "__main__":
    unittest.main()
