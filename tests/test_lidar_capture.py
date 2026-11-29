import os
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
from lidar_frames import LidarSourceClock
from lidar_mapping import PointCloudMap


class _FakePubSub:
    def __init__(self):
        self.channel = type("Channel", (), {"readyState": "open"})()
        self.subscriptions = {}
        self.published = []

    def subscribe(self, topic, callback=None):
        self.subscriptions[topic] = callback
        self.published.append(("subscribe", topic))

    def unsubscribe(self, topic):
        self.published.append(("unsubscribe", topic))

    def publish_without_callback(self, topic, data=None, msg_type=None):
        self.published.append((topic, data, msg_type))


class _FakeDataChannel:
    def __init__(self):
        self.pub_sub = _FakePubSub()
        self.decoder = object()
        self.decoder_types = []

    def set_decoder(self, decoder_type):
        self.decoder_types.append(decoder_type)
        self.decoder = object()

    async def disableTrafficSaving(self, _switch):
        return True


class _StopDataChannel(_FakeDataChannel):
    def __init__(self):
        super().__init__()
        self.traffic_restored = threading.Event()

    async def disableTrafficSaving(self, switch):
        import asyncio

        if not switch:
            await asyncio.sleep(0.2)
            self.traffic_restored.set()
        else:
            self.traffic_restored.clear()
        return True


class _FakeConnection:
    def __init__(self):
        self.datachannel = _FakeDataChannel()


class _DelayedDataChannel(_FakeDataChannel):
    async def disableTrafficSaving(self, _switch):
        import asyncio

        await asyncio.sleep(1)
        return True


class _DelayedConnection(_FakeConnection):
    def __init__(self):
        self.datachannel = _DelayedDataChannel()


class _StopConnection(_FakeConnection):
    def __init__(self):
        self.datachannel = _StopDataChannel()
        self.disconnected_before_traffic_restore = False

    async def disconnect(self):
        self.disconnected_before_traffic_restore = not self.datachannel.traffic_restored.is_set()


class LidarCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.robot = RobotInfo("go2", "测试 Go2", ROBOT_TYPE_GO2)
        self.robot.status = STATUS_CONNECTED
        self.robot.conn = _FakeConnection()
        self.manager._robots[self.robot.id] = self.robot

    def tearDown(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def test_capture_switches_to_native_decoder_accumulates_and_restores(self):
        previous_decoder = self.robot.conn.datachannel.decoder
        point_map = PointCloudMap(voxel_size=0.05)
        self.manager.start_lidar_capture(self.robot.id, point_map).result(timeout=2)

        pub = self.robot.conn.datachannel.pub_sub
        lidar_topic = "rt/utlidar/voxel_map_compressed"
        pub.subscriptions[lidar_topic]({
            "data": {
                "frame_id": "odom",
                "data": {"points": [[0, 0, 0], [1, 0, 0]]},
            }
        })
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)

        points = point_map.snapshot()
        self.assertEqual(points.shape, (2, 3))
        self.assertEqual(points[0].tolist(), [0.0, 0.0, 0.0])
        self.assertIn("native", self.robot.conn.datachannel.decoder_types)
        self.assertIs(self.robot.conn.datachannel.decoder, previous_decoder)
        self.assertNotIn(lidar_topic, pub.subscriptions)
        self.assertNotIn("rt/utlidar/robot_pose", pub.subscriptions)

    def test_capture_keeps_one_registered_coordinate_frame(self):
        point_map = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, point_map).result(timeout=2)
        pub = self.robot.conn.datachannel.pub_sub
        lidar_topic = "rt/utlidar/voxel_map_compressed"
        callback = pub.subscriptions[lidar_topic]
        callback({"data": {"frame_id": "odom", "data": {"points": [[4, 5, 6]]}}})
        callback({"data": {"frame_id": "map", "data": {"points": [[1, 2, 3]]}}})
        callback({"data": {"frame_id": "odom", "data": {"points": [[7, 8, 9]]}}})
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)

        self.assertEqual(point_map.point_count, 2)
        self.assertEqual(point_map.snapshot().tolist(), [[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    def test_default_capture_preserves_native_detail_and_records_source_resolution(self):
        from lz4.block import compress
        from unitree_webrtc_connect.lidar.lidar_decoder_native import LidarDecoder

        self.manager.start_lidar_capture(self.robot.id).result(timeout=2)
        point_map = self.manager._lidar_sessions[self.robot.id]["map"]
        callback = self.robot.conn.datachannel.pub_sub.subscriptions["rt/utlidar/voxel_map_compressed"]

        for resolution in (0.025, 0.025, 0.01):
            data = {"frame_id": "odom", "resolution": resolution, "origin": [0, 0, 0], "src_size": 1}
            compressed = compress(bytes([0b11000000]), store_size=False)
            data["data"] = LidarDecoder().decode(compressed, data)
            callback({"data": data})

        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        self.assertEqual(point_map.snapshot().tolist(), [[0, 0, 0], [0.025, 0, 0], [0.01, 0, 0]])
        self.assertEqual(point_map.capture_metadata["first"]["resolution_m"], 0.025)
        self.assertEqual(point_map.capture_metadata["last"]["resolution_m"], 0.01)
        self.assertEqual(point_map.capture_metadata["source_resolutions_m"], (0.01, 0.025))
        self.assertIsNone(point_map.max_points)

    def test_capture_drops_replayed_frames_until_connection_changes(self):
        topic = "rt/utlidar/voxel_map_compressed"

        def packet(z, sec, nanosec=0):
            return {"data": {"header": {"frame_id": "odom", "stamp": {"sec": sec, "nanosec": nanosec}},
                             "pose": {"position": {"x": 1, "y": 2, "z": 3}, "yaw": 0.2},
                             "data": {"points": [[1, 2, z]]}}}

        first = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, first, map_pose=(2, 0, 0, 0)).result(timeout=2)
        callback = self.robot.conn.datachannel.pub_sub.subscriptions[topic]
        callback(packet(1, 12, 100))
        callback(packet(2, 12, 100))
        callback(packet(3, 11))
        callback(packet(4, 12, 200))
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        self.assertEqual(first.snapshot().tolist(), [[3.0, 2.0, 1.0], [3.0, 2.0, 4.0]])
        self.assertEqual(first.capture_metadata["source_frames"], 2)
        self.assertEqual(first.capture_metadata["first"]["stamp"], {"sec": 12, "nanosec": 100})
        self.assertEqual(first.capture_metadata["last"]["source_ns"], 12_000_000_200)
        self.assertEqual(first.capture_metadata["last"]["pose"], (1.0, 2.0, 3.0, 0.2))

        second = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, second).result(timeout=2)
        next_callback = self.robot.conn.datachannel.pub_sub.subscriptions[topic]
        next_callback(packet(5, 12, 200))
        next_callback(packet(6, 13))
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        self.assertEqual(second.snapshot().tolist(), [[1.0, 2.0, 6.0]])

        self.robot.conn = _FakeConnection()
        restarted = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, restarted).result(timeout=2)
        next_callback(packet(7, 20))
        self.robot.conn.datachannel.pub_sub.subscriptions[topic](packet(8, 1))
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        self.assertEqual(restarted.snapshot().tolist(), [[1.0, 2.0, 8.0]])

    def test_capture_accepts_frames_when_source_stamp_has_only_second_precision(self):
        self.manager.start_lidar_capture(self.robot.id).result(timeout=2)
        time.sleep(0.01)
        point_map = self.manager._lidar_sessions[self.robot.id]["map"]
        callback = self.robot.conn.datachannel.pub_sub.subscriptions[
            "rt/utlidar/voxel_map_compressed"]

        for z in (1.0, 2.0, 3.0):
            callback({"data": {"frame_id": "odom", "stamp": 1795928000.0,
                               "data": {"points": [[0.0, 0.0, z]]}}})

        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)

        self.assertEqual(point_map.point_count, 3)
        self.assertEqual(point_map.capture_metadata["source_frames"], 3)

    def test_first_epoch_stamp_uses_exact_receive_time(self):
        received = 3134.218
        metadata = LidarSourceClock().observe(
            frame_id="odom", source_frame_id="odom", stamp=1795928000.0,
            pose=None, received=received, connection=object(),
        )
        self.assertEqual(metadata.captured_monotonic, received)

    def test_capture_tracks_robot_center_behind_lidar_pose(self):
        from math import pi

        self.manager.start_lidar_capture(self.robot.id).result(timeout=2)
        time.sleep(0.01)
        pub = self.robot.conn.datachannel.pub_sub
        pose_topic = "rt/utlidar/robot_pose"
        pub.subscriptions[pose_topic]({
            "data": {"frame_id": "odom", "position": [1.0, 2.0, 0.5],
                     "imu_state": {"rpy": [0.0, 0.0, pi / 2]}}
        })
        pub.subscriptions["rt/utlidar/voxel_map_compressed"]({
            "data": {"frame_id": "odom", "stamp": 1795928000.0,
                     "data": {"points": [[0.0, 0.0, 0.0]]}}
        })
        point_map = self.manager._lidar_sessions[self.robot.id]["map"]
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)

        center = point_map.capture_metadata["last"]["robot_center"]
        self.assertAlmostEqual(center[0], 1.0)
        self.assertAlmostEqual(center[1], 2.0 - 0.28945)
        self.assertEqual(center[2], 0.5)
        self.assertNotIn(pose_topic, pub.subscriptions)

    def test_capture_tracks_the_pose_embedded_in_each_cloud(self):
        point_map = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, point_map).result(timeout=2)
        callback = self.robot.conn.datachannel.pub_sub.subscriptions[
            "rt/utlidar/voxel_map_compressed"]

        first_pose = {"position": [1.0, 2.0, 0.5], "yaw": 0.0}
        second_pose = {"position": [2.0, 3.0, 0.5], "yaw": 0.0}
        for pose in (first_pose, second_pose):
            callback({"data": {"frame_id": "odom", "pose": pose,
                               "data": {"points": [[0, 0, 0]]}}})

        first = point_map.capture_metadata["first"]["robot_center"]
        second = point_map.capture_metadata["last"]["robot_center"]
        self.assertAlmostEqual(first[0], 1.0 - 0.28945)
        self.assertAlmostEqual(second[0], 2.0 - 0.28945)
        self.assertEqual(second[1:], (3.0, 0.5))

        callback({"data": {"frame_id": "odom", "data": {"points": [[0, 0, 0]]}}})
        self.assertIsNone(point_map.capture_metadata["last"]["robot_center"])

    def test_capture_omits_mismatched_or_stale_robot_pose(self):
        point_map = PointCloudMap(voxel_size=None)
        self.manager.start_lidar_capture(self.robot.id, point_map).result(timeout=2)
        subscriptions = self.robot.conn.datachannel.pub_sub.subscriptions
        pose_callback = subscriptions["rt/utlidar/robot_pose"]
        cloud_callback = subscriptions["rt/utlidar/voxel_map_compressed"]
        cloud = {"data": {"frame_id": "odom", "data": {"points": [[0, 0, 0]]}}}

        with patch("backend.time") as backend_time:
            start = time.monotonic()
            backend_time.monotonic.return_value = start
            pose_callback({"data": {"frame_id": "map", "position": [1, 2, 3], "yaw": 0}})
            cloud_callback(cloud)
            mismatched_center = point_map.capture_metadata["last"]["robot_center"]

            pose_callback({"data": {"frame_id": "odom", "position": [4, 5, 6], "yaw": 0}})
            cloud_callback(cloud)
            matching_center = point_map.capture_metadata["last"]["robot_center"]

            backend_time.monotonic.return_value = start + 2.0
            cloud_callback(cloud)
            stale_center = point_map.capture_metadata["last"]["robot_center"]

        self.assertIsNone(mismatched_center)
        self.assertAlmostEqual(matching_center[0], 4.0 - 0.28945)
        self.assertEqual(matching_center[1:], (5.0, 6.0))
        self.assertIsNone(stale_center)

    def test_stop_during_start_cancels_partial_capture_setup(self):
        self.robot.conn = _DelayedConnection()
        previous_decoder = self.robot.conn.datachannel.decoder
        self.manager._robots[self.robot.id].conn = self.robot.conn
        start = self.manager.start_lidar_capture(self.robot.id, PointCloudMap())
        time.sleep(0.05)
        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        with self.assertRaises(Exception):
            start.result(timeout=2)

        self.assertNotIn(self.robot.id, self.manager._lidar_sessions)
        self.assertEqual(self.robot.conn.datachannel.pub_sub.subscriptions, {})
        self.assertIs(self.robot.conn.datachannel.decoder, previous_decoder)

    def test_global_disconnect_waits_for_capture_stop_cleanup(self):
        self.robot.conn = _StopConnection()
        self.manager._robots[self.robot.id].conn = self.robot.conn
        self.manager.start_lidar_capture(self.robot.id, PointCloudMap()).result(timeout=2)
        stop = self.manager.stop_lidar_capture(self.robot.id)
        time.sleep(0.05)

        self.manager._submit(self.manager._disconnect_all()).result(timeout=2)
        stop.result(timeout=2)

        self.assertTrue(self.robot.conn.datachannel.traffic_restored.is_set())
        self.assertFalse(self.robot.conn.disconnected_before_traffic_restore)


if __name__ == "__main__":
    unittest.main()
