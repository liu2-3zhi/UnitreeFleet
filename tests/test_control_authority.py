"""Exercise delayed GUI submissions on a fake channel, without opening a robot connection."""
import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import backend


class DispatchOwnershipTests(IsolatedAsyncioTestCase):
    def setUp(self):
        # Use normal manager initialization but execute deliberately reordered submissions
        # on the test loop. No background transport or real device is required.
        with patch.object(backend.threading.Thread, 'start'):
            self.manager = backend.RobotManager()
        self.addCleanup(self.manager._loop.close)
        self.sent = []
        self.robot = backend.RobotInfo('a', 'fake', 'go2')
        self.robot.status = backend.STATUS_CONNECTED
        self.robot.conn = self.connection()
        self.manager._robots['a'] = self.robot

    def connection(self):
        subscriptions = {}
        pub = SimpleNamespace(channel=SimpleNamespace(readyState='open'),
                              publish_without_callback=lambda *args: self.sent.append(args),
                              subscriptions=subscriptions, subscribe=subscriptions.__setitem__,
                              unsubscribe=lambda topic: subscriptions.pop(topic, None),
                              publish_request_new=AsyncMock())
        return SimpleNamespace(datachannel=SimpleNamespace(pub_sub=pub), disconnect=AsyncMock())

    async def test_delayed_joystick_cannot_cross_reconnect(self):
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_joystick(['a'], 0, .6, 0)
        pending = submit.call_args.args[0]
        self.robot.conn = self.connection()
        await pending
        self.assertEqual(self.sent, [])

    async def test_delayed_joystick_cannot_cross_stop_and_fresh_input(self):
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_joystick(['a'], .7, 0, 0)
            old = submit.call_args.args[0]
            self.manager.send_joystick(['a'], 0, 0, 0)
            await submit.call_args.args[0]
            self.manager.send_joystick(['a'], .3, 0, 0)
            await submit.call_args.args[0]
            await old
        self.assertEqual([p[1]['lx'] for p in self.sent], [0., .3])

    async def test_late_input_never_enters_restarted_identical_formation(self):
        state = dict(robot_ids=['a'], input=None, moving=False)
        self.manager._manual_hold_state = state
        with patch.object(self.manager, '_submit', side_effect=lambda c: c):
            old = self.manager.update_manual_relative_position_input(['a'], 0, .5, 0)
            self.manager._manual_hold_state = dict(state)
            await old
        self.assertIsNone(self.manager._manual_hold_state['input'])

    async def test_stop_barrier_is_scoped_and_never_certifies_physical_standstill(self):
        other = backend.RobotInfo('b', 'other', 'go2')
        other.conn, other.status = self.connection(), backend.STATUS_CONNECTED
        other_sent = []
        other.conn.datachannel.pub_sub.publish_without_callback = lambda *a: other_sent.append(a)
        self.manager._robots['b'] = other
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_joystick(['a', 'b'], .8, 0, 0)
            old = submit.call_args.args[0]
            self.manager.stop_go2_actions(['a'])
            stop = submit.call_args.args[0]
            self.assertEqual(self.manager.motion_status('a').owner, 'stopping')
            self.manager.send_joystick(['a'], .5, 0, 0)
            during = submit.call_args.args[0]
            await old
            self.assertFalse(self.sent)
            self.assertEqual(other_sent[-1][1]['lx'], .8)
            await stop
            before = len(self.sent)
            await during
            self.assertEqual(len(self.sent), before)
            stopped = self.manager.motion_status('a')
            self.assertEqual(stopped.owner, 'idle')
            self.assertIn('未验证物理停稳', stopped.reason)
            self.manager.send_joystick(['a'], .2, 0, 0)
            await submit.call_args.args[0]
        self.assertEqual(self.sent[-1][1]['lx'], .2)
        self.assertEqual(self.manager.motion_status('a').owner, 'manual')

    async def test_stale_sport_reply_cannot_arm_recovery_on_replacement(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def reply(**kwargs):
            entered.set()
            await release.wait()
        self.robot.conn.datachannel.pub_sub.publish_request_new = reply
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_sport_cmd(['a'], next(iter(self.manager._POSTURE_BREAK_CMDS)))
            task = asyncio.create_task(submit.call_args.args[0])
            await asyncio.wait_for(entered.wait(), 1)
            self.robot.conn = self.connection()
            release.set()
            await task
        self.assertFalse(self.robot.needs_recovery)

    async def test_cancel_before_precision_start_and_late_cancel_after_restart(self):
        with patch.object(self.manager, '_submit', side_effect=lambda c: c):
            old = self.manager.start_precision_move('a', .3, 0)
            cancel = self.manager.cancel_precision_move('a')
            with self.assertRaises(RuntimeError):
                await old
            self.assertFalse(self.sent)
            later = asyncio.create_task(self.manager.start_precision_move('a', .4, 0))
            await asyncio.sleep(0)
            self.assertEqual(self.manager.motion_status('a').owner, 'precision')
            await cancel   # captured the old pending task, not 'later'
            self.assertFalse(later.done())
            await self.manager.cancel_precision_move('a')
            self.assertTrue(later.cancelled())
            self.assertEqual(self.manager.motion_status('a').owner, 'idle')

    async def test_old_cleanup_does_not_cancel_new_transport_precision(self):
        old = self.robot.conn
        self.robot.conn = self.connection()
        with patch.object(self.manager, '_submit', side_effect=lambda c: c):
            later = asyncio.create_task(self.manager.start_precision_move('a', .4, 0))
            await asyncio.sleep(0)
            with patch.object(self.manager, '_stop_robot_sensor_sessions_async', new=AsyncMock()):
                await self.manager._cleanup_conn_async('a', 'fake', old)
            old.disconnect.assert_awaited_once()
            self.assertFalse(later.done())
            self.assertTrue(self.robot.conn.datachannel.pub_sub.subscriptions)
            await self.manager.cancel_precision_move('a')

    async def test_recovery_dwell_and_late_old_nonzero_after_release(self):
        self.robot.needs_recovery = True
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_joystick(['a'], .8, 0, 0)
            first = asyncio.create_task(submit.call_args.args[0])
            await asyncio.sleep(.01)
            self.manager.send_joystick(['a'], .5, 0, 0)
            second = asyncio.create_task(submit.call_args.args[0])
            await asyncio.sleep(.01)
            self.assertFalse(any(args[0] == backend.RTC_TOPIC['WIRELESS_CONTROLLER'] for args in self.sent))
            self.manager.send_joystick(['a'], 0, 0, 0)
            await submit.call_args.args[0]
            await asyncio.gather(first, second)
        self.assertEqual([args[1]['lx'] for args in self.sent
                          if args[0] == backend.RTC_TOPIC['WIRELESS_CONTROLLER']], [0])

    async def test_timer_cannot_reissue_input_sampled_before_stop(self):
        context = self.manager.capture_motion_context(['a'])
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.stop_go2_actions(['a'])
            await submit.call_args.args[0]
            self.assertFalse(self.manager.motion_context_current(context))
            before = len(self.sent)
            self.manager.send_joystick(['a'], .9, 0, 0, context=context)
            await submit.call_args.args[0]
            self.assertEqual(len(self.sent), before)
            new = self.manager.capture_motion_context(['a'])
            self.manager.send_joystick(['a'], .3, 0, 0, context=new)
            await submit.call_args.args[0]
            self.assertEqual(self.sent[-1][1]['lx'], .3)

    async def test_closed_manager_rejects_and_closes_coroutine_instead_of_raising(self):
        self.manager._loop.close()
        async def old_tick():
            self.fail("a closed manager executed a stale callback")
        coro = old_tick()
        try:
            job = self.manager._submit(coro)
            self.assertTrue(job.cancelled())
            self.assertIsNone(coro.cr_frame)
            self.manager.shutdown()  # idempotent even if teardown already closed the loop
        finally:
            coro.close()

    async def test_new_emergency_supersedes_normal_stops_late_recovery(self):
        robot = self.robot
        entered, release = asyncio.Event(), asyncio.Event()
        async def reply(topic, options):
            if topic == backend.RTC_TOPIC["MOTION_SWITCHER"]:
                entered.set()
                await release.wait()
            return {}
        robot.conn.datachannel.pub_sub.publish_request_new = reply
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.stop_go2_actions(['a'])
            ordinary = asyncio.create_task(submit.call_args.args[0])
            await asyncio.wait_for(entered.wait(), 1)
            self.manager.emergency_stop_go2(['a'])
            await submit.call_args.args[0]
            after_emergency = len(self.sent)
            release.set()
            await ordinary
        self.assertEqual(len(self.sent), after_emergency)

    async def test_command_submitted_during_exclusive_control_cannot_leak_after_release(self):
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            future = asyncio.create_task(self.manager.start_precision_move('a', 1, 0))
            await asyncio.sleep(0)
            self.manager.send_joystick(['a'], .6, 0., 0.)
            stale = submit.call_args.args[0]
            await self.manager.cancel_precision_move('a')
            self.assertTrue(future.cancelled())
            await stale
        self.assertEqual(self.sent, [])

    async def test_closed_manager_cannot_leak_active_contexts(self):
        token = self.manager.capture_motion_context(['a'])
        self.assertTrue(self.manager.motion_context_current(token))
        self.manager._loop.close()
        self.manager.shutdown()
        self.assertFalse(self.manager.motion_context_current(token))

    async def test_manual_takeover_invalidates_whole_playback_and_requires_a_new_press(self):
        other = backend.RobotInfo('b', 'other', 'go2')
        other.conn, other.status = self.connection(), backend.STATUS_CONNECTED
        self.manager._robots['b'] = other
        lease = self.manager.begin_choreography_control(['a','b'])
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_joystick(['b'], 0, .8, 0, context=lease)
            late = submit.call_args.args[0]
            self.assertEqual(self.manager.begin_manual_gesture(['a']), {})
            stop = submit.call_args.args[0]
            self.assertFalse(self.manager.motion_context_current(lease))
            await late
            await stop
            self.assertFalse(any(t[0] == backend.RTC_TOPIC['WIRELESS_CONTROLLER'] and t[1]['ly']
                                 for t in self.sent))
            fresh = self.manager.begin_manual_gesture(['a'])
            self.manager.send_joystick(['a'], 0, .3, 0, context=fresh)
            await submit.call_args.args[0]
            self.assertEqual(self.sent[-1][1]['ly'], .3)

    async def test_unscoped_command_cannot_steal_playback_or_extend_revoked_lease(self):
        lease = self.manager.begin_choreography_control(['a'])
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_sport_cmd_fire_and_forget(['a'], backend.SPORT_CMD['Dance1'])
            await submit.call_args.args[0]
            self.assertFalse(self.sent)
            self.manager.send_sport_cmd_fire_and_forget(['a'], backend.SPORT_CMD['Dance1'], context=lease)
            await submit.call_args.args[0]
            self.assertEqual(len(self.sent), 1)
            step = asyncio.create_task(self.manager.start_precision_move('a', .2, 0, context=lease))
            await asyncio.sleep(0)
            self.assertTrue(self.manager.motion_context_current(lease))
            await self.manager.cancel_precision_move('a')
            self.assertTrue(step.cancelled())
            self.assertEqual(self.manager.motion_status('a').owner, 'choreography')
            self.assertTrue(self.manager.motion_context_current(lease))
            self.manager.end_choreography_control(lease)
            self.manager.send_sport_cmd_fire_and_forget(['a'], backend.SPORT_CMD['Dance1'], context=lease)
            await submit.call_args.args[0]
            self.assertEqual(len(self.sent), 1)

    async def test_g1_takeover_sends_neutral_not_damping(self):
        g1 = backend.RobotInfo('g', 'g1', 'g1')
        g1.conn, g1.status = self.connection(), backend.STATUS_CONNECTED
        self.manager._robots['g'] = g1
        lease = self.manager.begin_choreography_control(['g'])
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.assertEqual(self.manager.begin_manual_gesture(['g']), {})
            await submit.call_args.args[0]
        g1.conn.datachannel.pub_sub.publish_request_new.assert_not_awaited()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][0], backend.RTC_TOPIC['WIRELESS_CONTROLLER'])
        self.assertFalse(any(self.sent[0][1].values()))
        self.assertFalse(self.manager.motion_context_current(lease))

    async def test_peer_reconnect_blocks_already_queued_other_track_before_qt_tick(self):
        other = backend.RobotInfo('b', 'other', 'go2')
        other.conn, other.status = self.connection(), backend.STATUS_CONNECTED
        self.manager._robots['b'] = other
        lease = self.manager.begin_choreography_control(['a','b'])
        with patch.object(self.manager, '_submit', side_effect=lambda c: c) as submit:
            self.manager.send_sport_cmd_fire_and_forget(['b'], backend.SPORT_CMD['Dance1'], context=lease)
            pending = submit.call_args.args[0]
            self.robot.conn = self.connection()
            await pending
            self.assertFalse(self.sent)
            self.manager.revoke_choreography_control(lease, 'connection changed')
            await submit.call_args.args[0]
        self.assertFalse(self.manager.motion_context_current(lease))
