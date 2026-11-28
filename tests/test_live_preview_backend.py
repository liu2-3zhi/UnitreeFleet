import asyncio
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from av import VideoFrame

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from backend import RTC_TOPIC, ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager
from lidar_mapping import PointCloudMap
from unitree_webrtc_connect.webrtc_video import WebRTCVideoChannel


class FakeConnection:
    def __init__(self):
        self.datachannel = self
        self.pub_sub = self
        self.channel = SimpleNamespace(readyState="open")
        self.subscriptions = {}
        self.calls = []
        self.decoder = object()
        self.video = self
        self.pc = self
        self.track = SimpleNamespace(kind="video", recv=self.recv)
        self.waiting = threading.Event()

    def getReceivers(self):
        return [SimpleNamespace(track=self.track)]

    async def recv(self):
        if not self.waiting.is_set():
            self.waiting.set()
            return VideoFrame.from_ndarray(np.full((6, 8, 3), 160, dtype=np.uint8), format="rgb24")
        await asyncio.Future()

    def switchVideoChannel(self, enabled):
        self.calls.append(("video", enabled))

    def set_decoder(self, decoder_type):
        self.calls.append(("decoder", decoder_type))
        self.decoder = object()

    async def disableTrafficSaving(self, enabled):
        self.calls.append(("traffic_saving_disabled", enabled))

    def publish_without_callback(self, topic, value):
        self.calls.append((topic, value))

    def subscribe(self, topic, callback):
        self.calls.append(("subscribe", topic))
        self.subscriptions[topic] = callback

    def unsubscribe(self, topic):
        self.calls.append(("unsubscribe", topic))

    async def disconnect(self):
        self.channel.readyState = "closed"


class LivePreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.robot = RobotInfo("go2", "Go2", ROBOT_TYPE_GO2)
        self.robot.status = STATUS_CONNECTED
        self.robot.conn = FakeConnection()
        self.manager._robots[self.robot.id] = self.robot
        self.preview_frames = []
        self.preview_clouds = []
        self.frame_received = threading.Event()
        self.lidar_topic = RTC_TOPIC["ULIDAR_ARRAY"]
        self.lidar_switch = RTC_TOPIC["ULIDAR_SWITCH"]
        self.manager.live_preview_frame.connect(self.receive_frame, Qt.ConnectionType.DirectConnection)
        self.manager.live_preview_cloud.connect(
            lambda robot_id, points: self.preview_clouds.append((robot_id, points)),
            Qt.ConnectionType.DirectConnection)

    def tearDown(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def receive_frame(self, robot_id, frame):
        self.preview_frames.append((robot_id, frame))
        self.frame_received.set()

    def test_video_callback_can_start_after_track_arrives_and_be_removed(self):
        channel = WebRTCVideoChannel(SimpleNamespace(addTransceiver=lambda *_args, **_kwargs: None), None)
        track = object()
        received = []

        async def callback(current_track):
            received.append(current_track)

        async def run():
            await channel.track_handler(track)
            channel.add_track_callback(callback)
            await asyncio.sleep(0)
            channel.remove_track_callback(callback)

        asyncio.run(run())
        self.assertEqual(received, [track])
        self.assertEqual(channel.track_callbacks, [])

    def test_removing_video_callback_cancels_reader_owned_by_track_handler(self):
        channel = WebRTCVideoChannel(SimpleNamespace(addTransceiver=lambda *_args, **_kwargs: None), None)
        started = asyncio.Event()
        release = asyncio.Event()
        received = []

        async def callback(_track):
            received.append(_track)
            started.set()
            await release.wait()

        async def run():
            channel.add_track_callback(callback)
            handler = asyncio.create_task(channel.track_handler(object()))
            await asyncio.wait_for(started.wait(), timeout=1)
            existing_task = next(iter(channel._callback_tasks[callback]))
            self.assertIs(channel.add_track_callback(callback), existing_task)
            self.assertEqual(len(received), 1)
            channel.remove_track_callback(callback)
            await asyncio.wait_for(handler, timeout=1)
            self.assertFalse(channel._callback_tasks)

        asyncio.run(run())

    def emit_points(self, callback):
        async def emit():
            callback({"data": {"frame_id": "odom", "data": {"points": [[0, 0, 0], [1, 0, 0]]}}})

        self.manager._submit(emit()).result(timeout=2)

    def test_single_preview_delivers_media_and_releases_connection(self):
        original_decoder = self.robot.conn.decoder
        self.manager.set_live_preview(self.robot.id).result(timeout=2)
        self.assertTrue(self.frame_received.wait(timeout=2))
        callback = self.robot.conn.subscriptions[self.lidar_topic]
        self.emit_points(callback)

        robot_id, image = self.preview_frames[0]
        self.assertEqual((robot_id, image.width(), image.height()), (self.robot.id, 8, 6))
        self.assertEqual(image.pixelColor(0, 0).red(), 160)
        self.assertEqual(self.preview_clouds[0][0], self.robot.id)
        self.assertEqual(self.preview_clouds[0][1].tolist(), [[0, 0, 0], [1, 0, 0]])
        self.manager.set_live_preview(None).result(timeout=2)

        self.assertNotIn(self.lidar_topic, self.robot.conn.subscriptions)
        self.assertIs(self.robot.conn.decoder, original_decoder)
        self.assertIn(("video", False), self.robot.conn.calls)
        self.assertIn((self.lidar_switch, "off"), self.robot.conn.calls)
        self.emit_points(callback)
        self.assertEqual(len(self.preview_clouds), 1)

    def test_manager_cancels_video_channel_callback_task_when_preview_stops(self):
        conn = self.robot.conn
        channel = WebRTCVideoChannel(
            SimpleNamespace(addTransceiver=lambda *_args, **_kwargs: None), conn)
        channel.track = conn.track
        conn.video = channel

        self.manager.set_live_preview(self.robot.id).result(timeout=2)
        self.assertTrue(self.frame_received.wait(timeout=2))
        self.assertTrue(channel._callback_tasks)

        self.manager.set_live_preview(None).result(timeout=2)

        self.assertFalse(channel._callback_tasks)
        self.assertEqual(channel.track_callbacks, [])

    def test_preview_reselection_waits_for_previous_lidar_stop(self):
        stop_started = threading.Event()
        restart_started = threading.Event()
        release_stop = asyncio.Event()
        start_count = 0

        async def start_lidar(robot_id, *_args, **kwargs):
            nonlocal start_count
            start_count += 1
            if start_count == 2:
                restart_started.set()
            self.manager._lidar_sessions[robot_id] = {
                "preview_only": kwargs.get("_preview_only", False),
                "preview_callbacks": set(),
            }

        async def stop_lidar(robot_id):
            stop_started.set()
            await release_stop.wait()
            self.manager._lidar_sessions.pop(robot_id, None)

        with patch.object(self.manager, "_start_lidar_capture_async", side_effect=start_lidar), \
                patch.object(self.manager, "_stop_lidar_capture_async", side_effect=stop_lidar):
            self.manager.set_live_preview(self.robot.id).result(timeout=2)
            stopping = self.manager.set_live_preview(None)
            self.assertTrue(stop_started.wait(timeout=2))
            restarting = self.manager.set_live_preview(self.robot.id)
            self.assertFalse(restart_started.wait(timeout=0.1))

            self.manager._loop.call_soon_threadsafe(release_stop.set)
            stopping.result(timeout=2)
            restarting.result(timeout=2)
            self.assertTrue(restart_started.is_set())
            self.assertIn(self.robot.id, self.manager._live_preview)
            self.assertEqual(self.robot.conn.calls[-1], ("video", True))
            self.manager.set_live_preview(None).result(timeout=2)

    def test_preview_and_capture_share_lidar_until_last_consumer_stops(self):
        conn = self.robot.conn
        self.manager.set_live_preview(self.robot.id).result(timeout=2)
        point_map = PointCloudMap(voxel_size=0.05)
        self.manager.start_lidar_capture(self.robot.id, point_map).result(timeout=2)

        callback = conn.subscriptions[self.lidar_topic]
        self.emit_points(callback)
        self.assertEqual(point_map.point_count, 2)
        self.assertEqual(len(self.preview_clouds), 1)
        self.assertEqual(conn.calls.count(("subscribe", self.lidar_topic)), 1)
        self.manager.set_live_preview(None).result(timeout=2)
        self.assertIn(self.lidar_topic, conn.subscriptions)
        self.assertNotIn((self.lidar_switch, "off"), conn.calls)

        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        self.assertNotIn(self.lidar_topic, conn.subscriptions)
        self.assertEqual(conn.calls.count((self.lidar_switch, "off")), 1)

    def test_preview_stops_shared_lidar_when_capture_was_started_first(self):
        conn = self.robot.conn
        original_decoder = conn.decoder
        self.manager.start_lidar_capture(
            self.robot.id, PointCloudMap(voxel_size=0.05)).result(timeout=2)
        self.manager.set_live_preview(self.robot.id).result(timeout=2)
        self.assertTrue(self.frame_received.wait(timeout=2))

        self.manager.stop_lidar_capture(self.robot.id).result(timeout=2)
        session = self.manager._lidar_sessions[self.robot.id]
        self.assertTrue(session["preview_only"])
        self.assertIn(self.lidar_topic, conn.subscriptions)

        self.manager.set_live_preview(None).result(timeout=2)

        self.assertNotIn(self.robot.id, self.manager._lidar_sessions)
        self.assertNotIn(self.lidar_topic, conn.subscriptions)
        self.assertIs(conn.decoder, original_decoder)
        self.assertEqual(conn.calls.count((self.lidar_switch, "off")), 1)
