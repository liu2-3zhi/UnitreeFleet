"""No SDK connection, robot or Qt dependency is required for the wire/state tests."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock

from go2_avoidance import AvoidanceSession


def ack(code=0, data=None):
    return {"data": {"header": {"status": {"code": code}}, "data": data}}


class AvoidanceTests(unittest.IsolatedAsyncioTestCase):
    def session(self, wire, updates=None, timeout=.2):
        return AvoidanceSession(wire, topic="rt/api/obstacles_avoid/request",
                                set_id=1001, get_id=1002, timeout=timeout,
                                changed=(updates if updates is not None else []).append)

    async def test_sdk_set_then_get_is_the_only_verified_on(self):
        snapshots = []
        wire = AsyncMock(side_effect=[ack(), ack(data=json.dumps({"enable": True}))])
        s = self.session(wire, snapshots)
        state = await s.configure(True)
        self.assertEqual([call.args for call in wire.await_args_list], [
            ("rt/api/obstacles_avoid/request", {"api_id": 1001, "parameter": {"enable": True}}),
            ("rt/api/obstacles_avoid/request", {"api_id": 1002})])
        self.assertEqual([(r.status, r.actual) for r in snapshots], [("pending", None), ("verified", True)])
        self.assertIs(state.requested, True)
        self.assertIs(state.actual, True)

    async def test_mismatch_and_explicit_disable_use_device_value(self):
        wire = AsyncMock(side_effect=[ack(), ack(data={"enable": False}), ack(), ack(data={"enable": False})])
        s = self.session(wire)
        mismatch = await s.configure(True)
        self.assertEqual((mismatch.status, mismatch.requested, mismatch.actual), ("mismatch", True, False))
        disabled = await s.configure(False)
        self.assertEqual((disabled.status, disabled.requested, disabled.actual), ("verified", False, False))

    async def test_rejected_write_bad_reply_and_errors_never_preserve_previous_on(self):
        for responses in ([ack(99)], [ack(), ack(8)], [ack(), {}],
                          [ack(), ack(data='{"enable": "true"}')], [ack(), ack(data=1)],
                          [ack(), ack(data="{")], [ack(False)], [RuntimeError("channel closed")]):
            with self.subTest(responses=responses):
                wire = AsyncMock(side_effect=[ack(), ack(data={"enable":True}), *responses])
                s = self.session(wire)
                await s.configure(True)
                failure = await s.configure(False)
                self.assertEqual((failure.status,failure.actual), ("error",None))
                self.assertTrue(failure.detail)
        self.assertEqual((await self.session(None).configure(True)).status, "unsupported")
        self.assertEqual((await self.session(AsyncMock(side_effect=NotImplementedError())).configure(True)).status,
                         "unsupported")

    async def test_get_timeout_is_unknown(self):
        async def wire(topic, request):
            if request['api_id'] == 1002:
                await asyncio.Event().wait()
            return ack()
        state = await self.session(wire, timeout=.03).configure(True)
        self.assertEqual((state.status, state.actual), ("error", None))
        self.assertIn("timeout", state.detail.lower())

    async def test_disconnection_while_set_or_get_waits_ignores_late_success(self):
        for pending_api in (1001, 1002):
            with self.subTest(api=pending_api):
                sent, release = asyncio.Event(), asyncio.Event()
                calls = []
                async def wire(topic, request):
                    calls.append(request["api_id"])
                    if request["api_id"] == pending_api:
                        sent.set()
                        await release.wait()
                    return ack(data={"enable":True})
                s = self.session(wire)
                old = asyncio.create_task(s.configure(True))
                await sent.wait()
                s.close()
                release.set()
                await old
                self.assertEqual((s.state.status, s.state.actual), ("disconnected", None))
                self.assertEqual(calls, [1001] if pending_api == 1001 else [1001,1002])

    async def test_latest_intent_wins_without_interleaving_or_leaking_to_other_device(self):
        entered, reply = asyncio.Event(), asyncio.Event()
        calls = []
        async def slow(topic, options):
            calls.append((options['api_id'], options.get('parameter')))
            if len(calls) == 2:
                entered.set()
                await reply.wait()
                return ack(data={"enable":True})
            return ack(data={"enable":False})
        updates = []
        s = self.session(slow, updates)
        first = asyncio.create_task(s.configure(True))
        await entered.wait()
        second = asyncio.create_task(s.configure(False))
        await asyncio.sleep(0)
        self.assertEqual((s.state.status, s.state.requested, s.state.actual), ('pending',False,None))
        other = self.session(AsyncMock(side_effect=[ack(),ack(data={"enable":True})]))
        self.assertEqual((await other.configure(True)).status, "verified")
        reply.set()
        await asyncio.gather(first,second)
        self.assertEqual(s.state.actual,False)
        self.assertEqual([s.actual for s in updates if s.status == "verified"], [False])
        self.assertEqual(calls, [(1001,{"enable":True}),(1002,None),(1001,{"enable":False}),(1002,None)])

    async def test_read_only_refresh_observes_external_switch_off_and_timeout(self):
        clock=[10.]
        wait = asyncio.Event()
        async def stalled():
            await wait.wait()
        replies = [ack(), ack(data={"enable":True}), ack(data={"enable":False}), None]
        calls = []
        async def sdk(topic, req):
            calls.append(req["api_id"])
            item = replies.pop(0)
            return item if item is not None else await stalled()
        s=AvoidanceSession(sdk,topic="rt/api/obstacles_avoid/request",set_id=1001,get_id=1002,
                           changed=lambda _:None,timeout=.03,clock=lambda:clock[0],connection_epoch=4)
        on=await s.configure(True)
        self.assertEqual((on.read_at,on.connection_epoch),(10.,4))
        clock[0]=12.
        off=await s.refresh()
        self.assertEqual((off.requested,off.actual,off.status,off.read_at,off.connection_epoch),
                         (True,False,"mismatch",12.,4))
        unknown=await s.refresh()
        self.assertEqual((unknown.requested,unknown.actual,unknown.status,unknown.read_at),(True,None,"error",None))
        self.assertEqual(calls,[1001,1002,1002,1002])

    async def test_late_refresh_never_overrides_new_intent_or_closed_epoch(self):
        for close in (False,True):
            with self.subTest(close=close):
                entered,release=asyncio.Event(),asyncio.Event()
                calls, updates=[],[]
                async def wire(topic, req):
                    calls.append(req["api_id"])
                    if len(calls)==3:
                        entered.set()
                        await release.wait()
                        return ack(data={"enable":True})
                    return ack(data={"enable":len(calls)<=2})
                s=self.session(wire,updates)
                await s.configure(True)
                refresh=asyncio.create_task(s.refresh())
                await entered.wait()
                if close:s.close()
                else:
                    change=asyncio.create_task(s.configure(False))
                    await asyncio.sleep(0)
                last=len(updates)
                release.set()
                await refresh
                if not close:await change
                self.assertNotIn(True,[r.actual for r in updates[last:]])
                self.assertIs(s.state.actual, None if close else False)
