"""Offline connection lifecycle integration for default-on avoidance; mock all SDK I/O."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend import RobotInfo, RobotManager, ROBOT_TYPE_GO2, ROBOT_TYPE_G1, STATUS_CONNECTED


class LoopLocalManager(RobotManager):
    def _run_loop(self):
        pass  # No background network loop, run all submitted work in the test's loop.

    def _submit(self, coro):
        return asyncio.create_task(coro)


class AvoidanceBackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = LoopLocalManager()
        self.manager._setup_go2_monitoring = AsyncMock()
        self.manager._setup_g1_monitoring = AsyncMock()
        self.manager._connection_watchdog = AsyncMock()
        self.addCleanup(self.manager._loop.close)

    def add(self, rid, kind):
        robot = RobotInfo(rid, rid, kind, ip="127.0.0.1")
        self.manager.robots[rid] = robot
        return robot

    @staticmethod
    def fake_conn():
        calls = []
        state = False
        async def sdk(topic, req):
            nonlocal state
            calls.append(req)
            if req['api_id'] == 1001:
                state = req['parameter']['enable']
            return {"data":{"header":{"status":{"code":0}},"data":{"enable":state}}}
        return SimpleNamespace(datachannel=SimpleNamespace(pub_sub=SimpleNamespace(publish_request_new=sdk)),
                               pc=SimpleNamespace(connectionState="connected"),
                               connect=AsyncMock(), reconnect=AsyncMock(), disconnect=AsyncMock()), calls

    async def wait_report(self, rid):
        for _ in range(50):
            if self.manager.avoidance_state(rid).status != "pending":
                return self.manager.avoidance_state(rid)
            await asyncio.sleep(.001)
        self.fail("switch did not finish")

    async def test_connect_toggle_same_object_reconnect_and_no_commands_to_g1(self):
        mgr = self.manager
        go2, g1 = self.add('dog', ROBOT_TYPE_GO2), self.add('other', ROBOT_TYPE_G1)
        conn, dog_calls = self.fake_conn()
        other_conn, other_calls = self.fake_conn()
        with patch('backend.UnitreeWebRTCConnection', side_effect=[conn, other_conn]):
            await mgr._connect_robot(go2.id)
            await mgr._connect_robot(g1.id)
        self.assertEqual(go2.status, STATUS_CONNECTED)
        first = await self.wait_report(go2.id)
        self.assertEqual(first.actual, True)
        refreshed = await asyncio.wrap_future(mgr.refresh_avoidance(go2.id))
        self.assertEqual(refreshed.connection_epoch, first.connection_epoch)
        self.assertGreaterEqual(refreshed.read_at, first.read_at)
        self.assertEqual(mgr.avoidance_state(g1.id).status, "unsupported")
        self.assertEqual((await asyncio.wrap_future(mgr.set_avoidance(g1.id, True))).status, "unsupported")
        self.assertEqual(other_calls, [])
        self.assertEqual((await asyncio.wrap_future(mgr.set_avoidance(go2.id,False))).actual, False)
        await mgr._attempt_reconnect(go2.id, max_attempts=1)
        recon = await self.wait_report(go2.id)
        self.assertEqual(recon.actual, True)
        self.assertGreater(recon.connection_epoch, first.connection_epoch)
        conn.reconnect.assert_awaited_once()
        self.assertIs(go2.conn, conn)
        self.assertEqual([r['api_id'] for r in dog_calls], [1001,1002,1002,1001,1002,1001,1002])
        self.assertEqual([r['parameter']['enable'] for r in dog_calls if 'parameter' in r], [True,False,True])

    async def test_late_ack_from_replaced_connection_does_not_touch_new_state(self):
        mgr = self.manager
        robot = self.add("dog", ROBOT_TYPE_GO2)
        conn, _ = self.fake_conn()
        started, release = asyncio.Event(), asyncio.Event()
        async def wait_reply(topic, req):
            if req['api_id'] == 1002:
                started.set()
                await release.wait()
            return {"data":{"header":{"status":{"code":0}}, "data":{"enable":False}}}
        conn.datachannel.pub_sub.publish_request_new = wait_reply
        robot.conn, robot.status = conn, STATUS_CONNECTED
        mgr._start_avoidance_session(robot)
        await asyncio.wait_for(started.wait(),1.)
        new_conn, calls = self.fake_conn()
        robot.conn = new_conn
        self.assertIsNone(mgr.avoidance_state(robot.id).actual)
        mgr._start_avoidance_session(robot)
        self.assertEqual((await self.wait_report(robot.id)).actual,True)
        release.set()
        await asyncio.sleep(.01)
        self.assertEqual(mgr.avoidance_state(robot.id).status,"verified")
        self.assertIs(mgr.avoidance_state(robot.id).actual,True)
        self.assertEqual(len(calls),2)

    async def test_stale_reconnect_cannot_initialize_or_toggle_a_replacement(self):
        mgr = self.manager
        robot = self.add("dog", ROBOT_TYPE_GO2)
        old_conn, old_calls = self.fake_conn()
        entered, release = asyncio.Event(), asyncio.Event()

        async def reconnect():
            entered.set()
            await release.wait()

        old_conn.reconnect = reconnect
        robot.status, robot.conn = STATUS_CONNECTED, old_conn
        old_task = asyncio.create_task(mgr._attempt_reconnect(robot.id, max_attempts=1))
        await asyncio.wait_for(entered.wait(), 1.)
        mgr._connection_gen[robot.id] = 1  # user edited this device's address
        robot.conn, new_calls = self.fake_conn()
        robot.status = STATUS_CONNECTED
        mgr._start_avoidance_session(robot)
        await self.wait_report(robot.id)
        session = robot._avoidance_session
        release.set()
        await old_task
        await asyncio.sleep(0)
        self.assertIs(robot._avoidance_session, session)
        self.assertIs(mgr.avoidance_state(robot.id).actual, True)
        self.assertEqual(len(new_calls), 2)
        self.assertEqual(old_calls, [])
