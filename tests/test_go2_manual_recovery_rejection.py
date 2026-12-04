"""Go2 recovery submission is a local prerequisite, never a standstill measurement."""
import asyncio
import json
import logging
import logging.handlers
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    import backend
from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub


class RecoverySubmissionTests(IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.object(backend.threading.Thread, "start"):
            self.m = backend.RobotManager()
        self.addCleanup(self.m._loop.close)
        self.calls, self.statuses, self.queue = [], [], []
        self.m.command_result.connect(lambda rid, ok, msg: self.statuses.append((rid, ok)))
        self.rejected_ids = {"A"}
        self.channels = {}
        for rid in ("A", "B"):
            # Exercise the shipped SDK, not an invented acknowledgement: its
            # no-callback method returns None both on success and when closed.
            def write(raw, name=rid):
                msg = json.loads(raw)
                if msg["topic"] == backend.RTC_TOPIC["SPORT_MOD"]:
                    cmd = msg["data"]["header"]["identity"]["api_id"]
                    self.assertEqual(cmd, backend.SPORT_CMD["RecoveryStand"])
                    self.calls.append((name, "recovery"))
                    if name in self.rejected_ids:
                        raise OSError("synthetic, before local write")
                else:
                    self.assertEqual(msg["topic"], backend.RTC_TOPIC["WIRELESS_CONTROLLER"])
                    data = msg["data"]
                    self.calls.append((name, (data["lx"], data["ly"], data["rx"], data["ry"])))
            ch = self.channels[rid] = NS(readyState="open", send=write)
            pub = WebRTCDataChannelPubSub(ch)
            r = backend.RobotInfo(rid, "same display name", "go2")
            r.conn = NS(datachannel=NS(pub_sub=pub))
            r.status, r.needs_recovery = backend.STATUS_CONNECTED, True
            self.m._robots[rid] = r
        self.context = self.m.begin_manual_gesture(["A","B"])
        submit = patch.object(self.m, "_submit", side_effect=self.queue.append)
        submit.start()
        self.addCleanup(submit.stop)
        self.addCleanup(lambda: [c.close() for c in self.queue])

    async def sample(self, ids, axes=(0., .4, 0., 0.), during_dwell=None):
        self.m.send_joystick(ids, *axes, context=self.context)
        async def wait(_):
            if during_dwell:
                during_dwell()
        with patch.object(asyncio,"sleep",wait):
            await self.queue.pop()

    async def test_transport_rejection_blocks_only_that_member(self):
        await self.sample(["A","B"])
        self.assertEqual(self.calls, [("A","recovery"),("B","recovery"),("B",(0.,.4,0.,0.))])
        self.assertTrue(self.m._robots["A"].needs_recovery)
        self.assertNotIn("A",self.m._joystick_ready_at)
        self.assertEqual(self.m.motion_status("A").owner,"idle")
        self.assertEqual(self.statuses,[("A",False)])

    async def test_failed_sample_cannot_rejoin_when_other_members_are_waiting(self):
        # A subsequent state change is not a retroactive receipt for A's old input.
        await self.sample(["A","B"], during_dwell=lambda: setattr(self.m._robots["A"],"needs_recovery",False))
        self.assertFalse(any(rid=="A" and cmd!="recovery" for rid,cmd in self.calls))
        self.assertIn(("B",(0.,.4,0.,0.)),self.calls)

    async def test_real_sdk_silent_closed_channel_does_not_clear_recovery(self):
        self.channels["A"].readyState = "closed"
        self.rejected_ids.clear()
        await self.sample(["A"], during_dwell=lambda: setattr(self.channels["A"],"readyState","open"))
        self.assertEqual(self.calls, [])
        self.assertTrue(self.m._robots["A"].needs_recovery)
        self.assertEqual(self.statuses,[("A",False)])
        # Now explicitly provide a *fresh* input to a recovered local channel.
        self.channels["A"].readyState = "open"
        self.context = self.m.begin_manual_gesture(["A"])
        await self.sample(["A"])
        self.assertEqual(self.calls,[("A","recovery"), ("A",(0.,.4,0.,0.))])
        self.assertFalse(any(ok for _,ok in self.statuses))  # no false physical/SDK confirmation

    async def test_true_neutral_is_allowed_but_subthreshold_or_fourth_axis_is_not_neutral(self):
        await self.sample(["A"], (0.,0.,0.,0.))
        await self.sample(["A"], (.001,0.,0.,0.))
        await self.sample(["A"], (0.,0.,0.,.2))
        self.assertEqual([c for _,c in self.calls if c!="recovery"],[(0.,0.,0.,0.)])
        self.assertTrue(self.m._robots["A"].needs_recovery)

    async def test_accepted_submission_does_not_survive_emergency_or_reconnect_during_dwell(self):
        self.rejected_ids.clear()
        def revoke():
            self.m.emergency_stop_go2(["A"])
            # Close the queued emergency coroutine, without any SDK stop plugin.
            self.queue.pop().close()
            old = self.m._robots["B"].conn
            self.m._robots["B"].conn = NS(datachannel=old.datachannel)
        await self.sample(["A","B"], during_dwell=revoke)
        self.assertEqual(self.calls,[("A","recovery"),("B","recovery")])
        self.assertEqual(self.m.motion_status("A").owner,"stopping")

    async def test_later_confirmed_posture_requires_fresh_recovery_before_nonzero(self):
        self.rejected_ids.clear()
        await self.sample(["B"], during_dwell=lambda: setattr(self.m._robots["B"],"needs_recovery",True))
        self.assertEqual(self.calls,[("B","recovery")])

    async def test_any_recovery_that_sdk_silently_dropped_cannot_unlock_next_manual_input(self):
        # Another UI path (e.g. the normal stop cleanup) can send FF recovery
        # before the joystick. A known-closed SDK channel isn't a submission there either.
        self.channels["A"].readyState = "closed"
        await self.m._send_sport_cmd_ff_async(["A"], backend.SPORT_CMD["RecoveryStand"], None)
        self.assertTrue(self.m._robots["A"].needs_recovery)
        self.channels["A"].readyState = "open"
        self.rejected_ids.clear()
        await self.sample(["A"])
        self.assertEqual(self.calls,[("A","recovery"), ("A",(0.,.4,0.,0.))])
