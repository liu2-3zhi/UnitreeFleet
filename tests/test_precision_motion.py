import asyncio
import json
import logging.handlers
import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    import backend


class PrecisionMovementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = backend.RobotManager()
        self.addCleanup(self.close_manager)
        self.room = SimpleNamespace(
            subscriptions={},
            channel=SimpleNamespace(readyState="open"),
        )
        self.room.subscribe = self.room.subscriptions.__setitem__
        self.room.unsubscribe = lambda topic: self.room.subscriptions.pop(topic, None)
        self.room.publish_without_callback = self.publish
        self.sent = []
        self.robot = backend.RobotInfo("test", "Go2", "go2")
        self.robot.status = backend.STATUS_CONNECTED
        self.robot.conn = SimpleNamespace(
            datachannel=SimpleNamespace(pub_sub=self.room),
            disconnect=AsyncMock(),
        )
        self.manager._robots[self.robot.id] = self.robot

    def close_manager(self):
        self.manager.shutdown()
        self.manager._thread.join(timeout=3)

    def test_progress_threshold_scales_with_remaining_target(self):
        self.assertAlmostEqual(backend._precision_progress_threshold(0.01), 0.001)
        self.assertAlmostEqual(backend._precision_progress_threshold(1), 0.015)
        self.assertAlmostEqual(backend._precision_progress_threshold(math.radians(1)), math.radians(0.1))

    def publish(self, topic, payload, message_type=None):
        if topic == backend.RTC_TOPIC["SPORT_MOD"]:
            api = payload["header"]["identity"]["api_id"]
            self.sent.append((api, json.loads(payload.get("parameter") or "{}")))

    def pose(self, x, y, degrees):
        handler = self.room.subscriptions[backend.RTC_TOPIC["LF_SPORT_MOD_STATE"]]
        handler({"data": {"position": [x, y, 0], "imu_state": {"rpy": [0, 0, math.radians(degrees)]}}})

    async def run_poses(self, task, poses):
        await asyncio.sleep(0)
        for pose in poses:
            self.pose(*pose)
            await asyncio.sleep(0.055)
        await asyncio.wait_for(task, 1)

    async def test_two_revolutions_wait_for_measured_unwrapped_angle(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 0, 720))
        poses = [(0, 0, angle) for angle in (170, 170, -90, 10, 110, -150, -50, 50, 150, 170, 170)]
        await asyncio.sleep(0)
        for pose in poses[:5]:
            self.pose(*pose)
            await asyncio.sleep(0.055)
        self.assertFalse(task.done())
        await self.run_poses(task, poses[5:])
        move = backend.SPORT_CMD["Move"]
        self.assertTrue(any(api == move and payload["z"] > 0 for api, payload in self.sent))
        self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])

    async def test_turn_before_driving_measured_distance(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 1, 90))
        await self.run_poses(task, [
            (0, 0, 0), (0, 0, 0), (0, 0, 45), (0, 0, 90), (0, 0, 90),
            (0.2, 0.5, 90), (0, 1, 90), (0, 1, 90),
        ])
        moves = [payload for api, payload in self.sent if api == backend.SPORT_CMD["Move"]]
        self.assertGreater(moves[0]["z"], 0)
        self.assertEqual(moves[0]["x"], 0)
        self.assertTrue(any(move["x"] > 0 for move in moves))
        self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])

    async def test_one_degree_turn_commands_motion_before_declaring_success(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 0, 1))
        await asyncio.sleep(0)
        for _ in range(3):
            self.pose(0, 0, 0)
            await asyncio.sleep(0.055)
        try:
            self.assertFalse(task.done())
            self.assertTrue(any(api == backend.SPORT_CMD["Move"] and params["z"] > 0
                                for api, params in self.sent))
            await self.run_poses(task, [(0, 0, 0.9), (0, 0, 1)])
            self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_two_centimetre_move_does_not_complete_at_starting_position(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 0.02, 0))
        await asyncio.sleep(0)
        for _ in range(3):
            self.pose(0, 0, 0)
            await asyncio.sleep(0.055)
        try:
            self.assertFalse(task.done())
            self.assertTrue(any(api == backend.SPORT_CMD["Move"] and params["x"] > 0
                                for api, params in self.sent))
            await self.run_poses(task, [(0.018, 0, 0), (0.02, 0, 0)])
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def test_small_targets_do_not_reverse_after_one_command_overshoot(self):
        turn = backend.PrecisionMotion(0, 0.1, (0, 0, 0))
        self.assertIsNotNone(turn.update((0, 0, 0)))
        turn_command = turn.update((0, 0, math.radians(0.35)))
        self.assertEqual(turn_command[0], (0.0, 0.0, 0.0))
        self.assertIsNone(turn.update((0, 0, math.radians(0.35))))

        drive = backend.PrecisionMotion(0.01, 0, (0, 0, 0))
        self.assertIsNotNone(drive.update((0, 0, 0)))
        drive_command = drive.update((0.006, 0, 0))
        self.assertEqual(drive_command[0], (0.0, 0.0, 0.0))

    async def test_short_backward_move_uses_measured_breakaway_speed(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, -0.10, 0))
        await self.run_poses(task, [(0, 0, 0), (0, 0, 0), (-0.08, 0, 0), (-0.10, 0, 0), (-0.10, 0, 0)])
        commands = [payload for api, payload in self.sent if api == backend.SPORT_CMD["Move"]]
        self.assertLessEqual(commands[0]["x"], -0.23)
        self.assertAlmostEqual(commands[0]["y"], 0)
        self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])

    async def test_custom_speed_caps_diagonal_translation(self):
        task = asyncio.create_task(
            self.manager._run_precision_move(self.robot.id, 1, 0, 1, speed_mps=0.27),
        )
        await self.run_poses(task, [(0, 0, 0), (0, 0, 0), (1, 1, 0), (1, 1, 0)])
        commands = [payload for api, payload in self.sent if api == backend.SPORT_CMD["Move"]]
        self.assertAlmostEqual(math.hypot(commands[0]["x"], commands[0]["y"]), 0.27)

    async def test_out_of_range_speed_does_not_command_robot(self):
        for speed in (0, 0.22, 0.36, float("nan"), "0.30", True):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                await self.manager._run_precision_move(self.robot.id, 1, 0, speed_mps=speed)
        self.assertFalse(self.sent)

    async def test_lateral_and_diagonal_use_robot_relative_heading(self):
        for forward, lateral in ((0, 1), (-1, -1)):
            with self.subTest(forward=forward, lateral=lateral):
                self.sent.clear()
                task = asyncio.create_task(
                    self.manager._run_precision_move(self.robot.id, forward, 0, lateral),
                )
                start = (1, 2, 90)
                target = (1 - lateral, 2 + forward, 90)
                await self.run_poses(task, [start, start, target, target])
                moves = [data for api, data in self.sent if api == backend.SPORT_CMD["Move"]]
                self.assertAlmostEqual(moves[0]["z"], 0)
                self.assertGreater(moves[0]["y"] * lateral, 0)
                if forward:
                    self.assertGreater(moves[0]["x"] * forward, 0)
                else:
                    self.assertAlmostEqual(moves[0]["x"], 0)

    async def test_cancel_sends_stop_and_unsubscribes(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 1, 0))
        await asyncio.sleep(0)
        self.pose(0, 0, 0)
        await asyncio.sleep(0.055)
        await self.manager._cancel_precision_move_async(self.robot.id)
        self.assertTrue(task.cancelled())
        self.assertFalse(self.room.subscriptions)
        self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])

    async def test_manual_sport_and_joystick_do_not_interrupt_active_move(self):
        task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 1, 0))
        await asyncio.sleep(0)
        before = len(self.sent)
        with patch.object(self.room, "publish_without_callback", wraps=self.publish) as publish:
            await self.manager._send_joystick_async([self.robot.id], 0, 1, 0, 0)
            await self.manager._send_sport_cmd_ff_async([self.robot.id], backend.SPORT_CMD["Dance1"], None)
            publish.assert_not_called()
        self.assertEqual(len(self.sent), before)
        await self.manager._cancel_precision_move_async(self.robot.id)
        self.assertTrue(task.cancelled())

    async def test_json_numbers_must_be_finite_and_numeric(self):
        for forward, lateral, angle in (("2.4", 0, 0), (0, float("nan"), 0), (0, 0, True)):
            with self.subTest(forward=forward, lateral=lateral, angle=angle), self.assertRaises(ValueError):
                await self.manager._run_precision_move(self.robot.id, forward, angle, lateral)
        self.assertFalse(self.room.subscriptions)
        self.assertFalse(self.sent)

    async def test_stale_telemetry_stops_motion(self):
        with patch.object(backend, "_PRECISION_TELEMETRY_TIMEOUT", 0.1):
            task = asyncio.create_task(self.manager._run_precision_move(self.robot.id, 1, 0))
            await asyncio.sleep(0)
            self.pose(0, 0, 0)
            with self.assertRaises(RuntimeError):
                await asyncio.wait_for(task, 1)
        self.assertEqual(self.sent[-1][0], backend.SPORT_CMD["StopMove"])
