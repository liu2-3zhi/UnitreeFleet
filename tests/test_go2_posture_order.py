"""Only local, fake data channels. No manager thread, socket or device."""
import asyncio
import logging
import logging.handlers
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    import backend

C = backend.SPORT_CMD
OK = {"data":{"header":{"status":{"code":0}}}}


class PostureOrderTests(IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.object(backend.threading.Thread, "start"):
            self.m = backend.RobotManager()
        self.addCleanup(self.m._loop.close)
        self.sent, self.results, self.queue = [], [], []
        self.reply = {}
        for rid in ("A","B"):
            r = backend.RobotInfo(rid, rid, "go2")
            r.status = backend.STATUS_CONNECTED
            async def request(topic, options, rid=rid):
                cmd = options["api_id"]
                self.sent.append((rid,cmd))
                result = self.reply.get((rid,cmd), OK)
                if isinstance(result, BaseException):
                    raise result
                if isinstance(result, asyncio.Future):
                    return await result
                return result
            r.conn = NS(datachannel=NS(pub_sub=NS(publish_request_new=request)))
            self.m._robots[rid] = r
        self.m.command_result.connect(lambda rid, ok, detail: self.results.append((rid,ok)))
        self.submit = patch.object(self.m,"_submit",side_effect=self.queue.append)
        self.submit.start()
        self.addCleanup(self.submit.stop)
        self.addCleanup(lambda: [c.close() for c in self.queue])

    def post(self, ids, name):
        self.m.send_sport_cmd(ids, C[name])
        return self.queue.pop()

    async def drain(self):
        async def no_wait(_):
            return
        with patch.object(asyncio, "sleep", no_wait):
            while self.queue:
                await self.queue.pop(0)

    async def test_later_posture_suppresses_only_affected_members_automatic_recovery(self):
        await self.post(["A","B"], "StandUp")
        await self.post(["A"], "StandDown")
        await self.drain()
        for rid, expected in (("A",["StandUp","StandDown"]), ("B",["StandUp","RecoveryStand"])):
            self.assertEqual([c for n,c in self.sent if n==rid], [C[k] for k in expected])

    async def test_newer_posture_before_older_scheduled_coroutine_executes(self):
        old = self.post(["A","B"], "StandUp")
        await self.post(["A"], "StandDown")
        await old
        await self.drain()
        self.assertEqual([cmd for rid,cmd in self.sent if rid=="A"], [C["StandDown"]])
        self.assertEqual([cmd for rid,cmd in self.sent if rid=="B"], [C["StandUp"],C["RecoveryStand"]])

    async def test_delayed_reply_neither_changes_state_nor_reports_success_after_new_action(self):
        reply = self.reply["A", C["StandUp"]] = asyncio.get_running_loop().create_future()
        running = asyncio.create_task(self.post(["A"], "StandUp"))
        while not self.sent:
            await asyncio.sleep(0)
        await self.post(["A"], "RecoveryStand")
        reply.set_result(OK)
        await running
        await self.drain()
        self.assertEqual(self.sent,[("A",C["StandUp"]),("A",C["RecoveryStand"])])
        self.assertEqual(self.results,[("A",True)])
        self.assertFalse(self.m._robots["A"].needs_recovery)

    async def test_non_success_envelopes_and_transport_errors_cannot_start_or_report_recovery(self):
        for result in (RuntimeError("send failed"),{"data":{"header":{"status":{"code":42}}}},
                       None, {}, {"data":{"header":{"status":{"code":False}}}}):
            with self.subTest(result=result):
                self.sent.clear(); self.results.clear()
                self.reply["A", C["BalanceStand"]] = result
                await self.post(["A"], "BalanceStand")
                await self.drain()
                self.assertEqual(self.sent,[("A",C["BalanceStand"])])
                self.assertEqual(self.results,[("A",False)])

    async def test_a_waiting_for_ack_does_not_delay_b_recovery_or_result(self):
        reply = self.reply["A", C["StandUp"]] = asyncio.get_running_loop().create_future()
        running = asyncio.create_task(self.post(["A","B"], "StandUp"))
        try:
            for _ in range(10):
                await asyncio.sleep(0)
                if self.queue:
                    break
            await self.drain()
            self.assertIn(("B",C["RecoveryStand"]), self.sent)
            self.assertEqual(self.results,[("B",True),("B",True)])
        finally:
            reply.set_result(OK)
            await running

    async def test_pending_recovery_cannot_follow_stop_or_replacement_connection(self):
        await self.post(["A","B"], "BalanceStand")
        self.m.emergency_stop_go2(["A"])
        stop = self.queue.pop()
        stop.close()  # Synchronous withdrawal precedes async stop; never run a device stop here.
        self.m._robots["B"].conn = NS(datachannel=self.m._robots["B"].conn.datachannel)
        await self.drain()
        self.assertEqual(self.sent,[("A",C["BalanceStand"]),("B",C["BalanceStand"])])

    async def test_explicit_manual_performance_actions_are_not_coalesced(self):
        first = self.post(["A"], "Dance1")
        second = self.post(["A"], "Dance2")
        await first; await second
        self.assertEqual(self.sent,[("A",C["Dance1"]),("A",C["Dance2"])])

    async def test_revocation_at_final_send_if_sdk_waits_before_transmitting(self):
        ready, entered = asyncio.Event(), asyncio.Event()
        pub = self.m._robots["A"].conn.datachannel.pub_sub
        original = pub.publish_request_new

        async def wait_then_write(topic, options):
            if options["api_id"] == C["StandUp"]:
                entered.set()
                await ready.wait()
            return await original(topic, options)

        pub.publish_request_new = wait_then_write
        old = asyncio.create_task(self.post(["A"], "StandUp"))
        await asyncio.wait_for(entered.wait(), 1)
        await self.post(["A"], "StandDown")
        ready.set()
        await old
        await self.drain()
        self.assertEqual(self.sent, [("A", C["StandDown"])])
        self.assertEqual(self.results, [("A", True)])

    async def test_real_sdk_request_envelope_over_memory_channel_with_error_ack(self):
        from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub
        import json

        wires = []
        pub = WebRTCDataChannelPubSub(NS(readyState="open", send=lambda msg: wires.append(json.loads(msg))))
        self.m._robots["A"].conn.datachannel.pub_sub = pub
        task = asyncio.create_task(self.post(["A"], "StandUp"))
        for _ in range(10):
            if wires:
                break
            await asyncio.sleep(0)
        self.assertEqual(len(wires), 1)
        frame = wires[0]
        ident = frame["data"]["header"]["identity"]
        self.assertEqual(ident["api_id"], C["StandUp"])
        pub.run_resolve({"topic":frame["topic"], "type":backend.DATA_CHANNEL_TYPE["RESPONSE"],
                         "data":{"header":{"identity":ident, "status":{"code":37}}}})
        await asyncio.wait_for(task, 1)
        await self.drain()
        self.assertEqual(len(wires), 1)
        self.assertEqual(self.results, [("A", False)])

    async def test_new_posture_must_not_coalesce_the_explicit_brake_controls(self):
        for name in ("StopMove", "Damp"):
            with self.subTest(name=name):
                before = len(self.sent)
                first = self.post(["A"], name)
                next_action = self.post(["A"], "StandDown")
                await first
                await next_action
                self.assertEqual(self.sent[before:], [("A", C[name]), ("A", C["StandDown"])])

    async def test_real_manager_same_object_reconnect_retires_old_manual_episode(self):
        from unittest.mock import AsyncMock
        robot = self.m._robots["A"]
        old = robot.conn
        old.pc = NS(connectionState="disconnected")
        old.reconnect = AsyncMock()
        old_hand = self.m.begin_manual_gesture(["A"])
        await self.post(["A"], "StandUp")
        with patch.object(self.m, "_setup_go2_monitoring", AsyncMock()), \
             patch.object(self.m, "_connection_watchdog", AsyncMock()), \
             patch.object(self.m, "_start_avoidance_session"):
            await self.m._attempt_reconnect("A", max_attempts=1)
            old.reconnect.assert_awaited_once()
        self.assertIs(robot.conn, old)
        self.assertEqual(robot.status, backend.STATUS_CONNECTED)
        await self.drain()
        self.assertEqual(self.sent, [("A", C["StandUp"])])
        self.assertFalse(self.m.motion_context_current(old_hand))
        await self.post(["A"], "StandDown")
        self.assertEqual(self.sent[-1], ("A", C["StandDown"]))
