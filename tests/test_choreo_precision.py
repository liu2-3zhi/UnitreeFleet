import logging
import logging.handlers
import math
import os
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QComboBox, QDialog, QTableWidget

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    from backend import ROBOT_TYPE_G1, ROBOT_TYPE_GO2, STATUS_CONNECTED, RobotInfo, RobotManager

from choreography import ChoreoEditorDialog, ChoreoPlayerDialog, ChoreoScript, ChoreoStep, ChoreoTrack


class ChoreoPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.manager = RobotManager()
        self.addCleanup(self.stop_manager)
        self.robots = [RobotInfo(str(i), name, ROBOT_TYPE_GO2) for i, name in enumerate(("A", "B"))]
        for robot in self.robots:
            robot.status = STATUS_CONNECTED
            robot.conn = SimpleNamespace(
                datachannel=SimpleNamespace(pub_sub=SimpleNamespace(
                    channel=SimpleNamespace(readyState="open"),
                    publish_without_callback=Mock(), publish_request_new=AsyncMock())),
                disconnect=AsyncMock(),
            )
            self.manager._robots[robot.id] = robot
        self.script = ChoreoScript()
        self.script.tracks = [
            ChoreoTrack("A", ROBOT_TYPE_GO2, [
                ChoreoStep("precision", 0, "First", 0, {"distance_m": 1.5, "angle_deg": 720}),
                ChoreoStep("wait", 0, "Next on A", 500),
            ]),
            ChoreoTrack("B", ROBOT_TYPE_GO2, [
                ChoreoStep("wait", 0, "Step on B", 500),
            ]),
        ]

    def stop_manager(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def test_editor_serializes_and_edits_distance_and_turn(self):
        editor = ChoreoEditorDialog(self.manager, ordered_robots=self.robots[:1])
        editor._precision_inputs.set_values(1.5, 720, 0.3)
        editor._precision_add_btn.click()
        step = ChoreoScript.from_dict(editor._script.to_dict()).tracks[0].steps[0]
        self.assertEqual((step.action_type, step.duration_ms), ("precision", 0))
        self.assertEqual(step.parameters, {"distance_m": 1.5, "angle_deg": 720, "lateral_m": 0.3})
        self.assertFalse(editor._apply_dur_btn.isEnabled())

        editor._precision_inputs.set_values(-1, -90, -0.4)
        editor._precision_update_btn.click()
        self.assertEqual(editor._script.tracks[0].steps[0].parameters,
                         {"distance_m": -1, "angle_deg": -90, "lateral_m": -0.4})

    def test_editor_displays_current_device_names_without_storing_them(self):
        self.robots[0].name = "设备甲"
        self.robots[1].name = "设备乙"
        editor = ChoreoEditorDialog(self.manager, initial_script=self.script,
                                    get_ordered_robots=lambda: list(reversed(self.robots)))
        self.assertIn("设备乙", editor._track_list.item(0).text())
        self.assertIn("设备甲", editor._timeline._track_labels[1])
        self.assertNotIn("设备甲", str(editor._script.to_dict()))

    def test_editor_swaps_adjacent_same_type_track_actions(self):
        self.script.tracks[1].steps.append(ChoreoStep("wait", 0, "Second on B", 250))
        with patch.object(self.manager, "fetch_audio_list"):
            editor = ChoreoEditorDialog(self.manager, initial_script=self.script,
                                        ordered_robots=self.robots)
        editor._track_list.setCurrentRow(1)
        editor._step_list.setCurrentRow(1)
        self.assertTrue(editor._track_up_btn.isEnabled())
        self.assertFalse(editor._track_down_btn.isEnabled())

        editor._track_up_btn.click()

        self.assertEqual(editor._script.tracks[0].steps[0].label, "Step on B")
        self.assertEqual(editor._script.tracks[0].steps[1].label, "Second on B")
        self.assertEqual(editor._script.tracks[1].steps[0].label, "First")
        self.assertEqual(editor._track_list.currentRow(), 0)
        self.assertEqual(editor._step_list.currentRow(), 1)
        self.assertIn("A", editor._track_list.item(0).text())
        self.assertIn("B", editor._track_list.item(1).text())
        self.assertFalse(editor._track_up_btn.isEnabled())
        self.assertTrue(editor._track_down_btn.isEnabled())
        self.assertTrue(editor._is_dirty)
        saved_tracks = ChoreoScript.from_dict(editor._script.to_dict()).tracks
        self.assertEqual(saved_tracks[0].steps[0].label, "Step on B")
        self.assertEqual(saved_tracks[0].steps[1].label, "Second on B")

        editor._track_down_btn.click()
        self.assertEqual(editor._script.tracks[0].steps[0].label, "First")
        self.assertEqual(editor._script.tracks[1].steps[0].label, "Step on B")
        self.assertEqual(editor._script.tracks[1].steps[1].label, "Second on B")

    def test_editor_loads_confirmed_alignment_by_robot_id(self):
        self.manager.set_ground_alignment(
            "0",
            {"0": (0, 0, 0, 0), "1": (1.2, -0.4, 0.1, 0.3)},
            {"0": "map", "1": "map"},
        )
        with patch.object(self.manager, "fetch_audio_list"):
            editor = ChoreoEditorDialog(
                self.manager, initial_script=self.script, ordered_robots=self.robots)

        editor._load_ground_alignment()

        markers = editor._script.relative_position["ground_markers"]
        self.assertAlmostEqual(markers[1]["x_m"], 1.2)
        self.assertAlmostEqual(markers[1]["y_m"], -0.4)
        self.assertAlmostEqual(markers[1]["yaw_rad"], 0.3)
        self.assertTrue(editor._script.relative_position["enabled"])

    def test_ground_marker_dialog_edits_heading_for_third_device(self):
        third_robot = RobotInfo("2", "C", ROBOT_TYPE_GO2)
        editor = ChoreoEditorDialog(
            self.manager, ordered_robots=[*self.robots, third_robot])
        self.addCleanup(editor.deleteLater)
        settings = editor._script.relative_position
        settings["ground_markers"][2]["yaw_rad"] = math.pi / 2

        def accept_markers(dialog):
            table = dialog.findChild(QTableWidget)
            self.assertEqual(table.rowCount(), 3)
            self.assertIn(third_robot.name, table.item(2, 0).text())
            heading = table.cellWidget(2, 4)
            self.assertAlmostEqual(heading.value(), 90.0)
            heading.setValue(-45.0)
            reference = dialog.findChild(QComboBox)
            reference.setCurrentIndex(reference.findData(2))
            return QDialog.DialogCode.Accepted

        with patch.object(QDialog, "exec", new=accept_markers):
            editor._edit_relative_position_markers()

        self.assertEqual(settings["reference_track"], 2)
        self.assertAlmostEqual(settings["ground_markers"][2]["yaw_deg"], -45.0)

    def test_alignment_load_rejects_partial_device_set(self):
        self.manager.set_ground_alignment("0", {"0": (0, 0, 0, 0)}, {"0": "map"})
        with patch("choreography.QMessageBox.warning") as warning:
            editor = ChoreoEditorDialog(
                self.manager, initial_script=self.script, ordered_robots=self.robots)
            original = [dict(marker) for marker in
                        editor._script.relative_position["ground_markers"]]
            editor._load_ground_alignment()
        warning.assert_called_once()
        self.assertEqual(editor._script.relative_position["ground_markers"], original)

    def test_editor_does_not_swap_different_robot_types(self):
        self.script.tracks[1].robot_type = ROBOT_TYPE_G1
        self.robots[1].robot_type = ROBOT_TYPE_G1
        with patch.object(self.manager, "fetch_audio_list"):
            editor = ChoreoEditorDialog(self.manager, initial_script=self.script,
                                        ordered_robots=self.robots)
        before = [track.steps[0].label for track in editor._script.tracks]
        editor._track_list.setCurrentRow(1)

        self.assertFalse(editor._track_up_btn.isEnabled())
        self.assertFalse(editor._track_down_btn.isEnabled())
        editor._move_track(-1)

        self.assertEqual([track.steps[0].label for track in editor._script.tracks], before)
        self.assertFalse(editor._is_dirty)

    def test_precision_speed_is_saved_and_restored(self):
        self.script.tracks[0].steps.append(ChoreoStep(
            "precision", 0, "Second", 0, {"distance_m": 1, "speed_mps": 0.28},
        ))
        editor = ChoreoEditorDialog(self.manager, initial_script=self.script, ordered_robots=self.robots)
        editor._step_list.setCurrentRow(0)
        self.assertIsNone(editor._precision_inputs.speed())
        editor._step_list.setCurrentRow(2)
        self.assertAlmostEqual(editor._precision_inputs.speed(), 0.28)
        self.assertIn("0.28 m/s", editor._step_list.item(2).text())

        editor._precision_inputs.set_values(1, 0, speed=0.30)
        editor._precision_update_btn.click()
        script = ChoreoScript.from_dict(editor._script.to_dict())
        self.assertAlmostEqual(script.tracks[0].steps[2].parameters["speed_mps"], 0.30)
        self.assertNotIn("speed_mps", script.tracks[0].steps[0].parameters)

    def test_legacy_script_loads_with_relative_position_disabled(self):
        legacy = {
            "name": "旧编排",
            "tracks": [{
                "role_name": "#1 Go2",
                "robot_type": ROBOT_TYPE_GO2,
                "steps": [],
            }],
        }

        script = ChoreoScript.from_dict(legacy)

        self.assertFalse(script.relative_position["enabled"])
        self.assertEqual(script.relative_position["reference_track"], 0)

    def test_player_waits_for_relative_position_handshake_before_playback(self):
        self.script.relative_position = {
            "enabled": True,
            "reference_track": 0,
            "ground_markers": [
                {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0},
                {"x_m": 1.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0},
            ],
        }
        player = ChoreoPlayerDialog(self.script, self.manager, self.robots)
        ready = Future()
        with patch.object(self.manager, "start_relative_position_hold",
                          return_value=ready) as start, patch.object(
            self.manager, "cancel_relative_position_hold") as cancel, patch.object(
                self.manager, "stop_choreography") as stop:
            player._play_btn.click()
            session_id = player._relative_hold_id
            start.assert_called_once_with(
                ["0", "1"],
                {
                    "0": self.script.relative_position["ground_markers"][0],
                    "1": self.script.relative_position["ground_markers"][1],
                },
                "0", hold_id=session_id, context=player._playback_lease,
            )
            self.assertFalse(player._playing)
            self.assertTrue(player._stop_btn.isEnabled())

            ready.set_result("choreography")
            player._poll_relative_position_hold()
            self.assertTrue(player._playing)

            self.manager.relative_position_failed.emit(session_id, "位姿反馈中断")
            cancel.assert_called_once_with(session_id)
            stop.assert_called_once_with(["0", "1"])
            self.assertFalse(player._playing)

    def test_player_passes_custom_speed_to_the_manager(self):
        self.script.tracks[0].steps[0].parameters["speed_mps"] = 0.27
        player = ChoreoPlayerDialog(self.script, self.manager, self.robots)
        with patch.object(self.manager, "start_precision_move", return_value=Future()) as start:
            player._play_btn.click()
            player._tick()
            start.assert_called_once_with("0", 1.5, 720, 0, speed_mps=0.27, context=player._playback_lease)
            player._stop_btn.click()

    def test_only_own_track_waits_until_precision_move_finishes(self):
        result = Future()
        player = ChoreoPlayerDialog(self.script, self.manager, self.robots)
        with patch.object(self.manager, "start_precision_move", return_value=result) as start:
            player._play_btn.click()
            player._tick()
            start.assert_called_once_with("0", 1.5, 720, 0, speed_mps=None, context=player._playback_lease)
            self.assertIn("Step on B", player._log_edit.toPlainText())
            self.assertNotIn("Next on A", player._log_edit.toPlainText())
            result.set_result(None)
            player._tick()
            self.assertIn("Next on A", player._log_edit.toPlainText())
            player._stop_btn.click()

    def test_ordinary_stop_cancels_pending_precision_move(self):
        player = ChoreoPlayerDialog(self.script, self.manager, self.robots)
        with patch.object(self.manager, "start_precision_move", return_value=Future()), patch.object(
            self.manager, "cancel_precision_move"
        ) as cancel, patch.object(self.manager, "emergency_stop_go2", new=Mock()) as emergency_stop:
            player._play_btn.click()
            player._tick()
            player._stop_btn.click()
            cancel.assert_called_once_with("0")
            emergency_stop.assert_not_called()
            self.assertNotIn("Next on A", player._log_edit.toPlainText())

    def test_failed_precision_move_stops_following_steps_on_its_track(self):
        result = Future()
        player = ChoreoPlayerDialog(self.script, self.manager, self.robots)
        with patch.object(self.manager, "start_precision_move", return_value=result):
            player._play_btn.click()
            player._tick()
            result.set_exception(RuntimeError("Missing odometry"))
            player._tick()
            log = player._log_edit.toPlainText()
            self.assertIn("Missing odometry", log)
            self.assertNotIn("Next on A", log)
            self.assertIn("Step on B", log)
            player._stop_btn.click()
