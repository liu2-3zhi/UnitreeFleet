import asyncio
import logging.handlers
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QPushButton

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    from backend import DATA_CHANNEL_TYPE, ROBOT_TYPE_GO2, RTC_TOPIC, SPORT_CMD, STATUS_CONNECTED, RobotInfo, RobotManager

import choreography
from choreography import ChoreoPlayerDialog, ChoreoScript, ChoreoStep, ChoreoTrack
from i18n import tr
from main_window import Go2ControlTab


class ActionStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self._shutdown)
        self.robot = RobotInfo("go2", "Go2", ROBOT_TYPE_GO2)
        self.robot.status = STATUS_CONNECTED
        self.pub_sub = SimpleNamespace(publish_without_callback=Mock(), publish_request_new=AsyncMock())
        self.robot.conn = SimpleNamespace(
            datachannel=SimpleNamespace(pub_sub=self.pub_sub), disconnect=AsyncMock(),
        )
        self.manager._robots[self.robot.id] = self.robot

    def _shutdown(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def test_manual_stop_sends_regular_sport_requests(self):
        tab = Go2ControlTab(self.manager)
        self.addCleanup(tab.close)
        tab.set_robots([self.robot.id])
        with patch.object(self.manager, "_submit", side_effect=asyncio.run):
            stop = next(button for button in tab.findChildren(QPushButton) if button.text() == tr("停止动作"))
            stop.click()

        calls = [call.args for call in self.pub_sub.publish_without_callback.call_args_list]
        self.assertEqual(calls[0][0], RTC_TOPIC["WIRELESS_CONTROLLER"])
        self.assertEqual(calls[0][1]["lx"], 0.0)
        sport = [args for args in calls if args[0] == RTC_TOPIC["SPORT_MOD"]]
        self.assertEqual([args[1]["header"]["identity"]["api_id"] for args in sport], [
            SPORT_CMD["StopMove"], SPORT_CMD["RecoveryStand"],
        ])
        self.assertTrue(all(args[2] == DATA_CHANNEL_TYPE["REQUEST"] for args in sport))
        self.pub_sub.publish_request_new.assert_awaited_once_with(
            RTC_TOPIC["MOTION_SWITCHER"], {"api_id": 1002, "parameter": {"name": "normal"}},
        )

    def test_stop_and_restart_discards_delayed_action_from_prior_playback(self):
        script = ChoreoScript("Dance")
        dance = ChoreoStep("sport", SPORT_CMD["Dance1"], "Dance", 20000)
        script.tracks.append(ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [dance]))
        player = ChoreoPlayerDialog(script, self.manager, [self.robot])
        self.addCleanup(player.close)

        callbacks = []
        with (
            patch.object(self.manager, "send_sport_cmd_fire_and_forget") as send,
            patch.object(self.manager, "stop_choreography") as stop,
            patch.object(self.manager, "emergency_stop_go2") as emergency_stop,
            patch.object(choreography.QTimer, "singleShot", side_effect=lambda _, fn: callbacks.append(fn)),
        ):
            player._play_btn.click()
            player._schedule_sport_cmd(self.robot.id, dance, 300)
            player._stop_btn.click()
            stop.assert_called_once_with([self.robot.id])
            emergency_stop.assert_not_called()
            player._play_btn.click()
            player._schedule_sport_cmd(self.robot.id, dance, 300)

            send.reset_mock()
            callbacks[0]()
            send.assert_not_called()
            callbacks[1]()
            send.assert_called_once_with([self.robot.id], SPORT_CMD["Dance1"], None,
                                         context=player._playback_lease)
            player.close()
            self.assertEqual(stop.call_count, 2)

    def test_manual_takeover_stops_player_and_invalidates_queued_sport_step(self):
        dance = ChoreoStep("sport", SPORT_CMD["Dance1"], "Dance", 20000)
        script = ChoreoScript("leased")
        script.tracks.append(ChoreoTrack("#1 Go2", ROBOT_TYPE_GO2, [dance]))
        player = ChoreoPlayerDialog(script, self.manager, [self.robot])
        self.addCleanup(player.close)
        callbacks = []
        with (patch.object(self.manager, "send_sport_cmd_fire_and_forget") as send,
              patch.object(choreography.QTimer, "singleShot", side_effect=lambda _, fn: callbacks.append(fn))):
            player._play_btn.click()
            self.assertTrue(player._playing)
            lease = player._playback_lease
            player._schedule_sport_cmd(self.robot.id, dance, 300)
            self.assertEqual(self.manager.begin_manual_gesture([self.robot.id]), {})
            self.assertFalse(self.manager.motion_context_current(lease))
            self.assertFalse(player._playing)
            self.assertFalse(player._timer.isActive())
            send.reset_mock()
            callbacks.pop()()
            player._tick()
            send.assert_not_called()
