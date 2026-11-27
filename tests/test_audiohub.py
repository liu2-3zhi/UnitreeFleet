import asyncio
import json
import logging
import logging.handlers
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    import backend

from backend import AUDIO_API, ROBOT_TYPE_GO2, RTC_TOPIC, STATUS_CONNECTED, RobotInfo, RobotManager
from main_window import Go2ControlTab
from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub


def robot_reply(payload, *, code=0, api_id=1001, request_id=1):
    return {
        "type": "res",
        "topic": "rt/api/audiohub/response",
        "data": {
            "header": {"identity": {"id": request_id, "api_id": api_id}, "status": {"code": code}},
            "data": json.dumps(payload),
        },
    }


class AudioHubTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self.stop_manager)
        self.pub_sub = SimpleNamespace(publish_request_new=AsyncMock())
        self.robot = RobotInfo("go2", "Go2", ROBOT_TYPE_GO2)
        self.robot.status = STATUS_CONNECTED
        self.robot.conn = SimpleNamespace(
            datachannel=SimpleNamespace(pub_sub=self.pub_sub), disconnect=AsyncMock()
        )
        self.manager._robots[self.robot.id] = self.robot

    def stop_manager(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def make_tab(self):
        tab = Go2ControlTab(self.manager)
        self.addCleanup(tab.close)
        tab.set_robots([self.robot.id])
        return tab

    def refresh(self):
        tab = self.make_tab()
        with patch.object(self.manager, "_submit", side_effect=asyncio.run):
            tab._music_refresh_btn.click()
        return tab

    def test_wire_reply_displays_name_and_keeps_playback_id(self):
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "欢迎", "UNIQUE_ID": "track-42", "ADD_TIME": 0}]
        })

        tab = self.refresh()

        self.assertEqual(tab._audio_list_widget.item(0).text(), "欢迎")
        tab._audio_list_widget.setCurrentRow(0)
        with patch.object(self.manager, "play_audio") as play:
            tab._music_play_btn.click()
        play.assert_called_once_with([self.robot.id], "track-42", "欢迎")

    def test_failed_and_empty_lists_have_distinct_states(self):
        self.pub_sub.publish_request_new.return_value = robot_reply({"audio_list": []})
        self.assertIn("无音频文件", self.refresh()._audio_list_widget.item(0).text())

        self.pub_sub.publish_request_new.return_value = robot_reply({}, code=23)
        self.assertIn("23", self.refresh()._audio_list_widget.item(0).text())

    def test_disconnected_refresh_finishes_with_an_error(self):
        self.robot.conn = None

        tab = self.refresh()

        self.assertIn("未连接", tab._audio_list_widget.item(0).text())
        self.pub_sub.publish_request_new.assert_not_awaited()

    def test_switching_robots_clears_previous_audio(self):
        self.pub_sub.publish_request_new.return_value = {"data": {"audio_list": [
            {"file_name": "Previous robot", "unique_id": "old-track"}
        ]}}
        tab = self.refresh()
        self.assertEqual(tab._audio_list_widget.item(0).text(), "Previous robot")

        tab.set_robots(["other-go2"])

        self.assertEqual(tab._audio_list_widget.count(), 0)

    def test_out_of_order_refresh_keeps_the_newest_list(self):
        tab = self.make_tab()
        requests = []
        with patch.object(self.manager, "_submit", side_effect=requests.append):
            tab._music_refresh_btn.click()
            tab._music_refresh_btn.click()
        self.pub_sub.publish_request_new.side_effect = [
            robot_reply({"audio_list": [{"CUSTOM_NAME": "New", "UNIQUE_ID": "new"}]}),
            robot_reply({"audio_list": [{"CUSTOM_NAME": "Old", "UNIQUE_ID": "old"}]}),
        ]

        asyncio.run(requests[1])
        asyncio.run(requests[0])

        self.assertEqual(tab._audio_list_widget.item(0).text(), "New")

    def test_rejected_upload_stops_at_the_first_block(self):
        self.pub_sub.publish_request_new.return_value = robot_reply({}, code=23, api_id=2001)
        results = []
        self.manager.audio_upload_done.connect(lambda *args: results.append(args))
        with TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "sample.wav"
            audio_path.write_bytes(b"\x00" * 4096)
            asyncio.run(self.manager._upload_audio_async(self.robot.id, str(audio_path)))

        self.assertFalse(results[0][1])
        self.assertIn("23", results[0][2])
        self.pub_sub.publish_request_new.assert_awaited_once()

    def test_list_timeout_reports_an_error_and_ignores_late_reply(self):
        sent = []
        channel = SimpleNamespace(readyState="open", send=lambda wire: sent.append(json.loads(wire)))
        pub_sub = WebRTCDataChannelPubSub(channel)
        self.robot.conn.datachannel.pub_sub = pub_sub

        with patch.object(backend, "_AUDIO_REQUEST_TIMEOUT", 0.01):
            tab = self.refresh()

        self.assertFalse(pub_sub.future_resolver.pending_callbacks)
        self.assertEqual(sent[0]["topic"], RTC_TOPIC["AUDIO_HUB_REQ"])
        identity = sent[0]["data"]["header"]["identity"]
        self.assertEqual(identity["api_id"], AUDIO_API["GET_AUDIO_LIST"])
        pub_sub.run_resolve(robot_reply({"audio_list": []}, request_id=identity["id"]))
        self.assertIn("等待机器人回复超时", tab._audio_list_widget.item(0).text())


if __name__ == "__main__":
    unittest.main()
