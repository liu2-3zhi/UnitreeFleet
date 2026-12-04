import asyncio
import base64
import json
import logging
import logging.handlers
import os
import time
import unittest
import wave
from concurrent.futures import Future
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import av

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtTest import QSignalSpy
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    import backend

from backend import AUDIO_API, ROBOT_TYPE_GO2, RTC_TOPIC, STATUS_CONNECTED, RobotInfo, RobotManager
import choreography
from choreography import ChoreoEditorDialog, ChoreoPlayerDialog, ChoreoScript, ChoreoStep, ChoreoTrack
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


def pcm_wav(frame_count):
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((2, 2, 40000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(frame_count * 4))
    return output.getvalue()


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
        self.pub_sub.publish_request_new.side_effect = [
            robot_reply({"audio_list": []}),
            robot_reply({}, code=23, api_id=AUDIO_API["UPLOAD_AUDIO_FILE"]),
        ]
        results = []
        self.manager.audio_upload_done.connect(lambda *args: results.append(args))
        with TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "sample.wav"
            audio_path.write_bytes(pcm_wav(1024))
            asyncio.run(self.manager._upload_audio_async(self.robot.id, str(audio_path)))

        self.assertFalse(results[0][1])
        self.assertIn("23", results[0][2])
        self.assertEqual(
            [call.args[1]["api_id"] for call in self.pub_sub.publish_request_new.await_args_list],
            [AUDIO_API["GET_AUDIO_LIST"], AUDIO_API["UPLOAD_AUDIO_FILE"]],
        )

    def test_duplicate_upload_is_rejected_before_sending_file(self):
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "sample", "UNIQUE_ID": "track-1"}]
        })
        results = []
        self.manager.audio_upload_done.connect(lambda *args: results.append(args))
        with TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "sample.wav"
            audio_path.write_bytes(b"RIFF")
            asyncio.run(self.manager._upload_audio_async(self.robot.id, str(audio_path)))

        self.assertFalse(results[0][1])
        self.assertIn("已存在同名音频", results[0][2])
        self.assertEqual(
            self.pub_sub.publish_request_new.await_args_list[0].args[1]["api_id"],
            AUDIO_API["GET_AUDIO_LIST"],
        )
        self.pub_sub.publish_request_new.assert_awaited_once()

    def test_wma_with_wav_extension_uploads_as_pcm_to_a_robot_with_16_other_files(self):
        listing = robot_reply({
            "audio_list": [
                {"CUSTOM_NAME": f"track-{index}", "UNIQUE_ID": f"id-{index}"}
                for index in range(16)
            ]
        })
        encoded = BytesIO()
        with av.open(encoded, "w", format="asf") as output:
            stream = output.add_stream("wmav2", rate=40000)
            stream.layout = "stereo"
            stream.bit_rate = 128000
            frame = av.AudioFrame(format="fltp", layout="stereo", samples=8192)
            frame.sample_rate = 40000
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            output.mux(stream.encode(frame))
            output.mux(stream.encode(None))

        chunks = []

        async def reply(topic, request):
            if request["api_id"] == AUDIO_API["GET_AUDIO_LIST"]:
                return listing
            params = json.loads(request["parameter"])
            self.assertEqual(params["file_type"], "wav")
            chunks.append(params["block_content"])
            return robot_reply({}, api_id=AUDIO_API["UPLOAD_AUDIO_FILE"])

        self.pub_sub.publish_request_new.side_effect = reply
        results = []
        self.manager.audio_upload_done.connect(lambda *args: results.append(args))
        with TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "new-track.wav"
            audio_path.write_bytes(encoded.getvalue())
            asyncio.run(self.manager._upload_audio_async(self.robot.id, str(audio_path)))

        self.assertEqual(results, [(self.robot.id, True, "")])
        with wave.open(BytesIO(base64.b64decode("".join(chunks)))) as wav:
            self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()),
                             (2, 2, 40000))
            self.assertGreater(wav.getnframes(), 0)

    def test_cancelled_upload_ignores_late_reply_and_restarts_from_first_block(self):
        blocks = []
        late_replies = []
        awaiting_reply = Event()

        def send(wire):
            payload = json.loads(wire)["data"]
            identity = payload["header"]["identity"]
            api_id = identity["api_id"]
            response = robot_reply({"audio_list": []}, api_id=api_id, request_id=identity["id"])
            if api_id == AUDIO_API["UPLOAD_AUDIO_FILE"]:
                block = json.loads(payload["parameter"])["current_block_index"]
                blocks.append(block)
                if block == 2 and not late_replies:
                    late_replies.append(response)
                    awaiting_reply.set()
                    return
            asyncio.get_running_loop().call_soon(pub_sub.run_resolve, response)

        channel = SimpleNamespace(readyState="open", send=send)
        pub_sub = WebRTCDataChannelPubSub(channel)
        self.robot.conn.datachannel.pub_sub = pub_sub
        tab = self.make_tab()
        tab.show()
        finished = QSignalSpy(self.manager.audio_upload_done)
        with TemporaryDirectory() as temp_dir, patch.object(QMessageBox, "warning") as warning:
            audio_path = Path(temp_dir) / "sample.wav"
            audio_path.write_bytes(pcm_wav(2048))
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(audio_path), "")):
                tab._music_upload_btn.click()
                self.assertTrue(awaiting_reply.wait(2))
                self.app.processEvents()
                self.assertEqual(tab._upload_bar.value(), 1)
                self.assertTrue(tab._cancel_upload_btn.isVisible())

                cancelled = QSignalSpy(self.manager.audio_upload_cancelled)
                tab._cancel_upload_btn.click()
                self.assertTrue(cancelled or cancelled.wait(2000))
                self.app.processEvents()
                self.assertFalse(finished)
                self.assertTrue(tab._music_upload_btn.isEnabled())
                self.assertFalse(tab._cancel_upload_btn.isVisible())
                self.assertEqual(blocks, [1, 2])

                async def deliver_late_reply():
                    pub_sub.run_resolve(late_replies[0])

                self.manager._submit(deliver_late_reply()).result(timeout=2)
                tab._music_upload_btn.click()
                self.assertTrue(finished or finished.wait(2000))

        self.assertEqual(list(finished), [[self.robot.id, True, ""]])
        self.assertEqual(blocks, [1, 2, 1, 2, 3])
        warning.assert_not_called()

    def test_confirmed_delete_sends_the_selected_id_and_refreshes(self):
        first = {"CUSTOM_NAME": "Same title", "UNIQUE_ID": "one"}
        second = {"CUSTOM_NAME": "Same title", "UNIQUE_ID": "two"}
        self.pub_sub.publish_request_new.side_effect = [
            robot_reply({"audio_list": [first, second]}),
            robot_reply({}, api_id=1009),
            robot_reply({"audio_list": [first]}),
        ]
        tab = self.refresh()
        tab._audio_list_widget.setCurrentRow(1)
        requests = []
        with patch.object(self.manager, "_submit", side_effect=requests.append), patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ):
            tab._music_delete_btn.click()
            while requests:
                asyncio.run(requests.pop(0))

        calls = self.pub_sub.publish_request_new.await_args_list
        self.assertEqual([call.args[1]["api_id"] for call in calls], [1001, 1009, 1001])
        self.assertEqual(json.loads(calls[1].args[1]["parameter"]), {"unique_id": "two"})
        self.assertEqual(tab._audio_items, [{"name": "Same title", "uuid": "one"}])

    def test_rejected_delete_preserves_the_list(self):
        listing = robot_reply({"audio_list": [{"CUSTOM_NAME": "Keep", "UNIQUE_ID": "one"}]})
        self.pub_sub.publish_request_new.side_effect = [listing, robot_reply({}, code=23, api_id=1009)]
        tab = self.refresh()
        tab._audio_list_widget.setCurrentRow(0)
        with patch.object(self.manager, "_submit", side_effect=asyncio.run), patch.object(
            QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes
        ), patch.object(QMessageBox, "warning") as warning:
            tab._music_delete_btn.click()

        self.assertEqual(self.pub_sub.publish_request_new.await_count, 2)
        self.assertIn("23", warning.call_args.args[2])
        self.assertEqual(tab._audio_list_widget.item(0).text(), "Keep")
        self.assertTrue(tab._music_delete_btn.isEnabled())

    def test_editor_audio_step_survives_save_and_load(self):
        editor = ChoreoEditorDialog(self.manager, ordered_robots=[self.robot])
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "Intro", "UNIQUE_ID": "intro-1"}]
        })
        with patch.object(self.manager, "_submit", side_effect=asyncio.run):
            editor._action_tabs.setCurrentWidget(editor._audio_tab)
        editor._audio_add_btn.click()
        editor._audio_delay_spin.setValue(1.5)
        editor._audio_limit_spin.setValue(1.0)
        editor._audio_add_btn.click()
        editor._audio_sync_btn.click()
        self.assertFalse(editor._audio_delay_spin.isEnabled())
        editor._audio_add_btn.click()

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "audio.json"
            editor._script.save(path)
            restored = ChoreoScript.load(path)
        steps = restored.tracks[0].steps
        self.assertEqual([(step.action_type, step.duration_ms) for step in steps], [("audio", 0)] * 3)
        self.assertEqual([step.parameters for step in steps], [
            {"audio_uuid": "intro-1", "audio_name": "Intro", "audio_mode": "async", "audio_delay_ms": 0},
            {"audio_uuid": "intro-1", "audio_name": "Intro", "audio_mode": "async", "audio_delay_ms": 1500,
             "audio_limit_ms": 1000},
            {"audio_uuid": "intro-1", "audio_name": "Intro", "audio_mode": "sync", "audio_limit_ms": 1000},
        ])

    def test_editor_can_save_optional_computer_audio_path(self):
        editor = ChoreoEditorDialog(self.manager, ordered_robots=[self.robot])
        self.addCleanup(lambda: (setattr(editor, "_is_dirty", False), editor.close()))
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "Intro", "UNIQUE_ID": "intro-1"}]
        })
        with patch.object(self.manager, "_submit", side_effect=asyncio.run):
            editor._action_tabs.setCurrentWidget(editor._audio_tab)
        with TemporaryDirectory() as temp_dir:
            local_path = Path(temp_dir) / "computer.wav"
            local_path.write_bytes(b"RIFF")
            editor._local_audio_check.setChecked(True)
            editor._local_audio_path.setText(str(local_path))
            editor._audio_add_btn.click()
            step = editor._script.tracks[0].steps[0]
            self.assertEqual(step.parameters["local_audio_path"], str(local_path.resolve()))

            editor._local_audio_check.setChecked(False)
            editor._audio_add_btn.click()
            self.assertNotIn("local_audio_path", editor._script.tracks[0].steps[1].parameters)

    def test_async_audio_delay_runs_from_turn_start_and_stop_clears_pending_audio(self):
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "Intro", "UNIQUE_ID": "intro-1"}]
        })
        for delay_ms in (0, 1000):
            with self.subTest(delay_ms=delay_ms):
                script = ChoreoScript("Turn with audio")
                script.tracks.append(ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [
                    ChoreoStep("move", 0, "Turn", 3000, {"rx": 0.5}),
                    ChoreoStep("audio", 0, "Intro", 0, {
                        "audio_uuid": "intro-1", "audio_mode": "async", "audio_delay_ms": delay_ms,
                    }),
                ]))
                player = ChoreoPlayerDialog(script, self.manager, [self.robot])
                clock = SimpleNamespace(now=100.0, monotonic=lambda: clock.now, strftime=time.strftime)
                calls = []
                with patch.object(choreography, "_time", clock), patch.object(
                    self.manager, "_submit", side_effect=asyncio.run
                ), patch.object(self.manager, "send_sport_cmd_fire_and_forget"), patch.object(
                    self.manager, "stop_choreography"
                ), patch.object(self.manager, "pause_audio"), patch.object(
                    self.manager, "send_joystick", side_effect=lambda *_, context: calls.append("turn")
                ), patch.object(self.manager, "play_audio", side_effect=lambda *_: calls.append("audio")):
                    player._play_btn.click()
                    player._tick()
                    self.assertEqual(calls, ["turn", "audio"] if delay_ms == 0 else ["turn"])
                    if delay_ms:
                        clock.now = 100.9
                        player._tick()
                        self.assertNotIn("audio", calls)
                        clock.now = 101.1
                        player._tick()
                        self.assertEqual(calls.count("audio"), 1)

                        player._stop_btn.click()
                        player._play_btn.click()
                        player._tick()
                        player._stop_btn.click()
                        clock.now = 110.0
                        player._tick()
                        self.assertEqual(calls.count("audio"), 1)
                    player.close()

    def test_sync_audio_only_waits_on_its_own_track(self):
        other = RobotInfo("other", "Other", ROBOT_TYPE_GO2)
        other.status = STATUS_CONNECTED
        other.conn = self.robot.conn
        self.manager._robots[other.id] = other
        self.pub_sub.publish_request_new.return_value = robot_reply({
            "audio_list": [{"CUSTOM_NAME": "Intro", "UNIQUE_ID": "intro-1"}]
        })
        script = ChoreoScript("Parallel tracks")
        script.tracks.extend([
            ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [
                ChoreoStep("audio", 0, "Intro", 0, {"audio_uuid": "intro-1", "audio_mode": "sync"}),
                ChoreoStep("wait", 0, "After sync", 300),
            ]),
            ChoreoTrack("#2 Go2", ROBOT_TYPE_GO2, [
                ChoreoStep("wait", 0, "Other start", 300),
                ChoreoStep("wait", 0, "Other next", 300),
            ]),
        ])
        done = Future()
        clock = SimpleNamespace(now=100.0, monotonic=lambda: clock.now, strftime=time.strftime)
        player = ChoreoPlayerDialog(script, self.manager, [self.robot, other])
        with patch.object(choreography, "_time", clock), patch.object(
            self.manager, "_submit", side_effect=asyncio.run
        ), patch.object(self.manager, "play_audio_until_finished", create=True, return_value=done):
            player._play_btn.click()
            player._tick()
            clock.now = 100.7
            player._tick()
            self.assertIn("Other next", player._log_edit.toPlainText())
            self.assertNotIn("After sync", player._log_edit.toPlainText())
            self.assertTrue(player._stop_btn.isEnabled())
            done.set_result(None)
            player._tick()
            self.assertIn("After sync", player._log_edit.toPlainText())
            self.assertTrue(player._stop_btn.isEnabled())
            clock.now = 101.1
            player._tick()
            self.assertFalse(player._stop_btn.isEnabled())
            player.close()

    def test_player_resolves_audio_on_the_assigned_robot_and_pauses_at_stop(self):
        script = ChoreoScript("With audio")
        script.tracks.append(ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [
            ChoreoStep("wait", 0, "Wait", 500),
            ChoreoStep("audio", 0, "Intro", 400, {"audio_uuid": "from-other-go2", "audio_name": "Intro"}),
            ChoreoStep("wait", 0, "Wait", 1000),
        ]))
        self.pub_sub.publish_request_new.side_effect = [
            robot_reply({"audio_list": [{"CUSTOM_NAME": "Intro", "UNIQUE_ID": "this-go2"}]}),
            robot_reply({}, api_id=1002),
            robot_reply({}, api_id=1003),
        ]
        player = ChoreoPlayerDialog(script, self.manager, [self.robot])
        with patch.object(self.manager, "_submit", side_effect=asyncio.run), patch.object(
            self.manager, "send_sport_cmd_fire_and_forget"
        ) as sport, patch.object(self.manager, "stop_choreography") as stop_motion:
            player._play_btn.click()
            self.assertEqual(self.pub_sub.publish_request_new.await_count, 1)
            player._start_t -= 1.0
            player._tick()
            player._stop_btn.click()

        calls = self.pub_sub.publish_request_new.await_args_list
        self.assertEqual([call.args[1]["api_id"] for call in calls], [1001, 1002, 1003])
        self.assertEqual(json.loads(calls[1].args[1]["parameter"]), {"unique_id": "this-go2"})
        sport.assert_not_called()
        stop_motion.assert_not_called()

    def test_local_audio_path_is_saved_and_played_with_robot_audio(self):
        with TemporaryDirectory() as temp_dir:
            local_path = Path(temp_dir) / "computer.wav"
            local_path.write_bytes(b"RIFF")
            script = ChoreoScript("With computer audio")
            step = ChoreoStep("audio", 0, "Intro", 0, {
                "audio_uuid": "clip-1", "audio_name": "Intro", "audio_mode": "async",
                "local_audio_path": str(local_path),
            })
            script.tracks.append(ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [step]))
            player = ChoreoPlayerDialog(script, self.manager, [self.robot])
            self.addCleanup(player.close)
            player._audio_catalogs[self.robot.id] = [{"uuid": "clip-1", "name": "Intro"}]

            local_player = MagicMock()
            local_player.errorOccurred = MagicMock()
            local_player.mediaStatusChanged = MagicMock()
            local_output = MagicMock()
            with patch.object(choreography, "QMediaPlayer", return_value=local_player), \
                    patch.object(choreography, "QAudioOutput", return_value=local_output), \
                    patch.object(self.manager, "play_audio") as play_audio:
                player._track_playback = [choreography._TrackPlayback()]
                player._play_audio_step(0, self.robot, step)
                play_audio.assert_called_once_with([self.robot.id], "clip-1", "Intro")
                local_player.setSource.assert_called_once()
                local_player.play.assert_called_once_with()
                self.assertIn(0, player._local_audio_players)
                player._on_stop()
                local_player.stop.assert_called_once_with()
                self.assertNotIn(0, player._local_audio_players)

    def make_audio_channel(self):
        commands = []
        play_sent = asyncio.Event()

        def send(wire):
            message = json.loads(wire)
            if message["type"] != "req":
                return
            identity = message["data"]["header"]["identity"]
            api_id = identity["api_id"]
            commands.append(api_id)
            reply = robot_reply({}, api_id=api_id, request_id=identity["id"])
            asyncio.get_running_loop().call_soon(pub_sub.run_resolve, reply)
            if api_id == AUDIO_API["SELECT_START_PLAY"]:
                play_sent.set()

        pub_sub = WebRTCDataChannelPubSub(SimpleNamespace(readyState="open", send=send))
        self.robot.conn.datachannel.pub_sub = pub_sub
        return pub_sub, commands, play_sent

    def test_audio_limit_pauses_and_natural_finish_needs_no_pause(self):
        async def run(finish_early):
            pub, commands, play_sent = self.make_audio_channel()
            topic = RTC_TOPIC["AUDIO_HUB_PLAY_STATE"]

            def publish_state(audio_uuid, playing):
                pub.run_resolve({"type": "msg", "topic": topic, "data": {
                    "current_audio_unique_id": audio_uuid, "is_playing": playing,
                }})

            loading = asyncio.create_task(self.manager._play_audio_until_finished_async(self.robot.id, "clip", 20))
            await asyncio.wait_for(play_sent.wait(), 0.5)
            publish_state("", False)
            publish_state("clip", True)
            if finish_early:
                publish_state("", False)
            await asyncio.wait_for(loading, 0.5)
            self.assertEqual(commands, [1002] if finish_early else [1002, 1003])
            self.assertNotIn(topic, pub.subscriptions)

        for finish_early in (False, True):
            with self.subTest(finish_early=finish_early):
                asyncio.run(run(finish_early))

    def test_replacing_a_limited_audio_cancels_its_pending_pause(self):
        async def run():
            _, commands, play_sent = self.make_audio_channel()
            monitor = asyncio.create_task(self.manager._play_audio_until_finished_async(self.robot.id, "first", 30))
            await asyncio.wait_for(play_sent.wait(), 0.5)
            await self.manager._play_audio_async([self.robot.id], "replacement", "Replacement")
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(monitor, 0.5)
            self.assertEqual(commands, [1002, 1002])

        asyncio.run(run())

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
