"""Exercise the local authority/actuation boundary. No test creates a device connection."""
from dataclasses import replace
from concurrent.futures import Future
import logging
import logging.handlers
import unittest
from unittest.mock import patch

import numpy as np

from go2_avoidance import AvoidanceState
from go2_navigation_dispatch_lab import NavigationDispatchLab, RecordedMotionTransport
from go2_navigation_run import NavigationRun, NavigationSample, RunLimits, map_key
from go2_terrain_safety import TerrainCalibration, BodyGroundFrame
from motion_authority import MotionAuthority
from offline_nav_map import NavMap
from offline_navigation import plan_formation


_ZERO = (0., 0., 0.)


class NavigationDispatchLabTests(unittest.TestCase):
    def setUp(self):
        self.nav = NavMap("lab", 1, .5, (0., 0.), ("." * 12,) * 10)
        self.key = map_key(self.nav)
        self.xy = {"A": (1.25,1.25), "B": (1.25,2.75)}
        self.sessions = {"A":"A/conn/odom", "B":"B/conn/odom"}
        self.bindings = {rid:(session,1) for rid,session in self.sessions.items()}
        self.transport = RecordedMotionTransport(self.bindings)
        self.authority = MotionAuthority()
        self.limits = RunLimits(.4,.8,.04,.07,.02,.035,.20,.25,.36,.12,.30)
        self.cal = TerrainCalibration("synthetic",.70,.31,.36,.34,.17,.17,.025,.10,.25,
                                      .05,.12,.8,1.4,.5,1.2,.02,.10,.12,.18)
        y,x = np.indices((61,61))*.025-.75
        self.floor = np.c_[x.ravel(), y.ravel(), np.full(x.size,-.30)]

    def run_model(self):
        route = plan_formation(self.nav,self.xy,"A",(2.75,1.25))
        self.assertTrue(route.ok, route.reason)
        return NavigationRun(self.nav,route,"A",self.sessions,initial_yaws=dict.fromkeys(self.xy,0.),
                             limits=self.limits)

    def lab(self, authority=None):
        return NavigationDispatchLab(self.run_model(),self.transport,authority=authority or self.authority)

    def samples(self,t):
        out = {}
        for rid,session in self.sessions.items():
            frame = BodyGroundFrame(self.floor,session,"synthetic","body_flu_level",True,t,t,t,t,
                                    (0.,0.,-.30),True)
            out[rid] = NavigationSample(session=session,map_key=self.key,stamp=t,
                        pose=(*self.xy[rid],0.),measured=_ZERO,localized=True,connected=True,
                        avoidance=AvoidanceState(True,True,"verified","",t,1),obstacle_clear=True,
                        frame=frame,calibration=self.cal,speed_envelope_verified=True,
                        drive_channel_verified=True,watchdog_verified=True,connection_epoch=1)
        return out

    def confirm(self, lab, t=10.):
        return lab.confirm(t,self.samples(t),self.key,at_ns=round(t*1e9))

    def tick(self, lab, t, obs=None):
        return lab.tick(t, self.samples(t) if obs is None else obs, self.key,at_ns=round(t*1e9))

    def batches(self,lab):
        r = lab.report()
        self.assertEqual(r["hardware_gate"], "hard_disabled")
        self.assertEqual(r["device_rpc_calls"], 0)
        self.assertEqual(r["physical_stop"], "unconfirmed")
        return r["batches"]

    def test_confirmation_and_motion_are_one_atomic_complete_local_batch(self):
        lab=self.lab()
        self.assertFalse(self.batches(lab))  # no auto-start merely by opening the lab
        step=self.confirm(lab)
        self.assertEqual(step.phase,"running")
        first,=self.batches(lab)
        self.assertEqual(first["kind"],"motion")
        self.assertEqual(set(first["generations"]),set(self.xy))
        self.assertEqual(set(first["commands"]),set(self.xy))
        for rid in self.xy:
            self.assertTrue(any(first["commands"][rid]))
            self.assertEqual(tuple(first["commands"][rid]),tuple(step.twists[rid]))
        self.confirm(lab,10.01)
        self.assertEqual(len(self.batches(lab)),1)

    def test_second_preview_cannot_attach_to_the_same_default_recorder(self):
        owner = NavigationDispatchLab(self.run_model(), self.transport)
        self.assertFalse(self.batches(owner))
        with self.assertRaises(ValueError):
            NavigationDispatchLab(self.run_model(), self.transport)
        self.assertEqual(self.confirm(owner).phase, "running")
        self.assertEqual(self.tick(owner, 10.1).phase, "running")
        self.assertEqual([b["kind"] for b in self.batches(owner)], ["motion", "motion"])

    def test_cannot_attach_a_second_authority_to_an_already_bound_recorder(self):
        owner = self.lab()
        self.assertEqual(self.confirm(owner).phase, "running")
        for label, authority in (("other", MotionAuthority()), ("same", self.authority), ("default", None)):
            with self.subTest(authority=label), self.assertRaises(ValueError):
                NavigationDispatchLab(self.run_model(), self.transport, authority=authority)
        self.assertEqual(self.tick(owner, 10.1).phase, "running")
        owner.close(at_ns=10_200_000_000)
        with self.assertRaises(ValueError):
            NavigationDispatchLab(self.run_model(), self.transport)
        # The journal belongs to one trial; a separate recorder is required.
        fresh = NavigationDispatchLab(self.run_model(), RecordedMotionTransport(self.bindings))
        self.assertEqual(self.confirm(fresh, 10.3).phase, "running")

    def test_one_connection_lost_neutralizes_only_still_owned_role_no_restart(self):
        lab=self.lab(); self.confirm(lab)
        self.transport.disconnect("B")
        step=self.tick(lab,10.1)
        self.assertNotEqual(step.phase,"running")
        stop=self.batches(lab)[-1]
        self.assertEqual(stop["kind"],"neutral")
        self.assertEqual(set(stop["commands"]),{"A"})
        self.assertEqual(tuple(stop["commands"]["A"]),_ZERO)
        count=len(self.batches(lab))
        self.transport.replace("B", self.sessions["B"], 1)
        self.confirm(lab,10.2)
        self.tick(lab,10.3)
        lab.close(at_ns=10_400_000_000)
        self.assertEqual(len(self.batches(lab)),count)

    def test_new_connection_with_same_labels_is_a_different_transport(self):
        lab=self.lab(); self.confirm(lab)
        old=self.transport.connection_for("B")
        self.transport.replace("B", self.sessions["B"], 1)
        self.assertIsNot(old,self.transport.connection_for("B"))
        self.tick(lab,10.1)
        stop=self.batches(lab)[-1]
        self.assertEqual((stop["kind"],list(stop["commands"])),("neutral",["A"]))
        self.assertTrue(all(b["kind"]!="motion" for b in self.batches(lab)[1:]))

    def test_new_manual_owner_never_receives_the_old_runs_final_zero(self):
        lab=self.lab(); self.confirm(lab)
        new_ticket=self.authority.transition("B",self.transport.connection_for("B"),"manual","takeover")
        self.tick(lab,10.1)
        count=len(self.batches(lab))
        lab.cancel("late cancel",at_ns=10_200_000_000)
        lab.close(at_ns=10_300_000_000)
        self.assertEqual(self.authority.status("B").generation,new_ticket.generation)
        self.assertEqual(self.authority.status("B").owner,"manual")
        self.assertEqual(len(self.batches(lab)), count)
        self.assertTrue(all("B" not in b["commands"] for b in self.batches(lab)[1:]))
        self.assertEqual(tuple(self.batches(lab)[-1]["commands"]["A"]),_ZERO)

    def test_duplicate_or_late_ticks_never_write_again(self):
        lab=self.lab(); self.confirm(lab); self.tick(lab,10.1)
        count=len(self.batches(lab))
        self.tick(lab, 10.1); self.tick(lab,10.06)
        self.assertEqual(len(self.batches(lab)),count)

    def test_start_snapshot_cannot_survive_a_full_manual_episode_before_confirmation(self):
        lab = self.lab()
        binding = self.transport.connection_for("B")
        ticket = self.authority.transition("B", binding, "manual", "takeover")
        self.authority.finish(ticket, binding, "released")
        self.assertEqual(self.authority.status("B").owner, "idle")
        self.assertNotEqual(self.confirm(lab).phase, "running")
        self.assertFalse(self.batches(lab))
        self.assertNotEqual(self.confirm(lab, 10.1).phase, "running")
        self.assertFalse(self.batches(lab))

    def test_preview_with_shared_authority_must_not_rebind_a_foreign_active_connection(self):
        # This object represents the manager's live identity. The recording
        # has a separate in-memory identity for the same device ID.
        foreign_conn = object()
        original = self.authority.transition("B", foreign_conn, "manual", "other connection")
        lab = self.lab()
        self.assertTrue(self.authority.matches(original, foreign_conn))
        self.assertNotEqual(self.confirm(lab).phase, "running")
        lab.close(at_ns=10_200_000_000)
        self.assertEqual(self.authority.status("B").owner, "manual")
        self.assertEqual(self.authority.status("B").generation, original.generation)
        self.assertTrue(self.authority.matches(original, foreign_conn))
        self.assertFalse(self.batches(lab))

    def test_rejected_final_neutral_cannot_be_reported_delivered_or_restarted(self):
        lab = self.lab()
        self.confirm(lab)
        self.transport.reject_next = True
        self.assertNotEqual(lab.cancel("operator_cancel", at_ns=10_100_000_000).phase, "running")
        self.assertEqual([b["kind"] for b in self.batches(lab)], ["motion"])
        self.assertTrue(lab.report()["failures"])
        # Cleanups arriving later cannot resurrect the retired owner to retry a write.
        self.tick(lab, 10.2)
        self.confirm(lab, 10.3)
        lab.close(at_ns=10_400_000_000)
        self.assertEqual([b["kind"] for b in self.batches(lab)], ["motion"])

    def test_rejected_batch_is_not_partial_delivery_and_cannot_restart(self):
        lab=self.lab(); self.confirm(lab)
        self.transport.reject_next=True
        step=self.tick(lab,10.1)
        self.assertNotEqual(step.phase,"running")
        self.assertTrue(lab.report()["failures"])
        self.assertEqual(len([b for b in self.batches(lab) if b["kind"]=="motion"]),1)
        self.assertTrue(all(set(b["commands"])==set(self.xy) for b in self.batches(lab)))
        self.tick(lab,10.2); self.confirm(lab,10.3)
        self.assertEqual(len([b for b in self.batches(lab) if b["kind"]=="motion"]),1)

    def test_close_is_idempotent_and_stop_is_not_physical_measurement(self):
        lab=self.lab(); self.confirm(lab)
        lab.close(at_ns=10_150_000_000)
        batches=self.batches(lab)
        self.assertEqual(batches[-1]["kind"],"neutral")
        self.assertTrue(all(tuple(v)==_ZERO for v in batches[-1]["commands"].values()))
        count=len(batches)
        lab.close(at_ns=10_250_000_000)
        self.tick(lab,10.3)
        self.assertEqual(len(self.batches(lab)),count)

    def test_sensor_missing_with_valid_authority_stops_both(self):
        lab=self.lab(); self.confirm(lab)
        obs=self.samples(10.1);obs["B"]=replace(obs["B"],obstacle_clear=False)
        step=self.tick(lab,10.1,obs)
        self.assertEqual(step.robot,"B")
        self.assertNotEqual(step.phase,"running")
        stop=self.batches(lab)[-1]
        self.assertEqual(stop["kind"],"neutral")
        self.assertEqual(set(stop["commands"]),set(self.xy))
        self.assertTrue(all(tuple(v)==_ZERO for v in stop["commands"].values()))

    def test_arbitrary_transport_and_replayed_intent_dict_cannot_be_injected(self):
        class ArbitrarySink:
            def send(self, *_):
                raise AssertionError("the lab accepted an arbitrary transport callback")
        for transport in (ArbitrarySink(), {"device_rpc_calls":0}):
            with self.subTest(transport=type(transport).__name__), self.assertRaises((TypeError,ValueError)):
                NavigationDispatchLab(self.run_model(),transport,authority=self.authority)
        with self.assertRaises((TypeError,ValueError)):
            NavigationDispatchLab({"shadow_intents":{"A":[1,0,0]}},self.transport,authority=self.authority)

    def test_wrong_epoch_even_on_first_observation_cannot_start(self):
        lab = self.lab()
        obs = self.samples(10.)
        # Self-consistent sample and avoidance GET, but both belong to the wrong
        # transport episode. The NavigationRun alone does not know the true epoch.
        obs["B"] = replace(obs["B"], connection_epoch=2,
                           avoidance=replace(obs["B"].avoidance, connection_epoch=2))
        result = lab.confirm(10., obs, self.key, at_ns=10_000_000_000)
        self.assertNotEqual(result.phase, "running")
        self.tick(lab, 10.1)
        self.assertFalse(any(b["kind"] == "motion" for b in self.batches(lab)))

    def test_archive_dicts_cannot_stand_for_fresh_observations(self):
        lab = self.lab()
        self.confirm(lab)
        obs = self.samples(10.1)
        obs["B"] = {"map_pose": (*self.xy["B"], 0.), "shadow_intent": (.15, 0., 0.),
                    "phase": "tracking", "hardware_gate": "hard_disabled"}
        step = self.tick(lab, 10.1, obs)
        self.assertNotEqual(step.phase, "running")
        self.assertEqual([b["kind"] for b in self.batches(lab)], ["motion", "neutral"])
        self.assertTrue(all(tuple(v) == _ZERO for v in self.batches(lab)[-1]["commands"].values()))

    def test_robot_manager_emergency_synchronously_fences_old_lab_before_async_sdk_work(self):
        # Opaque recorded transport identities, not SDK connections. Never even
        # start the manager thread. _submit closes (does not execute) its coroutine.
        with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
            import backend
        with patch.object(backend.threading.Thread,"start"):
            manager=backend.RobotManager()
        self.addCleanup(manager._loop.close)
        for rid in self.xy:
            robot=backend.RobotInfo(rid,rid,"go2")
            robot.status=backend.STATUS_CONNECTED; robot.conn=self.transport.connection_for(rid)
            manager._robots[rid]=robot
        lab=self.lab(manager._motion); self.confirm(lab)
        def intercepted(coro):
            coro.close()
            future=Future();future.cancel()
            return future
        with patch.object(manager,"_submit",side_effect=intercepted) as submit:
            manager.emergency_stop_go2(["B"])
            self.assertEqual(submit.call_count,1)
        self.assertEqual(manager.motion_status("B").owner,"stopping")
        self.tick(lab,10.1)
        stop=self.batches(lab)[-1]
        self.assertEqual((stop["kind"],set(stop["commands"])),("neutral",{"A"}))
        self.assertEqual(manager.motion_status("B").owner,"stopping")
        self.tick(lab,10.2)
        self.assertEqual(sum(b["kind"]=="motion" for b in self.batches(lab)),1)

    def test_reference_gap_cannot_replay_frozen_or_slightly_advanced_observations(self):
        # The reference counter can have a large fixed offset from the local
        # seconds clock. Compare elapsed intervals, not absolute timestamps.
        for base_ns, slight in ((10_000_000_000, 0.), (4_300_000_000_000_000_000, .01)):
            with self.subTest(base_ns=base_ns, slight=slight):
                auth = MotionAuthority()
                lab = NavigationDispatchLab(self.run_model(), RecordedMotionTransport(self.bindings),
                                            authority=auth)
                self.assertEqual(lab.confirm(10., self.samples(10.), self.key, at_ns=base_ns).phase,
                                 "running")
                # Prove that merely using a large absolute clock is not the failure.
                if slight:
                    self.assertEqual(lab.tick(10.1, self.samples(10.1), self.key,
                                              at_ns=base_ns + 100_000_000).phase, "running")
                now = 10.1 + slight if slight else 10.
                prior = len(self.batches(lab))
                step = lab.tick(now, self.samples(now), self.key, at_ns=base_ns + 89_000_000_000)
                self.assertNotEqual(step.phase, "running")
                self.assertEqual([b["kind"] for b in self.batches(lab)[prior:]], ["neutral"])
                for rid in self.xy:
                    self.assertNotEqual(auth.status(rid).owner, "navigation_lab")
                lab.tick(99.1, self.samples(99.1), self.key, at_ns=base_ns + 89_100_000_000)
                self.assertEqual(len(self.batches(lab)), prior + 1)

    def test_late_cancel_or_close_revokes_at_last_processed_time_and_cannot_restart(self):
        for operation in ("cancel", "close"):
            with self.subTest(operation=operation):
                auth = MotionAuthority()
                lab = NavigationDispatchLab(self.run_model(), RecordedMotionTransport(self.bindings),
                                            authority=auth)
                self.assertEqual(self.confirm(lab).phase, "running")
                self.assertEqual(self.tick(lab, 10.1).phase, "running")
                if operation == "cancel":
                    lab.cancel("manual_stop", at_ns=10_050_000_000)
                else:
                    lab.close(at_ns=10_050_000_000)
                batches = self.batches(lab)
                self.assertEqual([b["kind"] for b in batches], ["motion", "motion", "neutral"])
                self.assertEqual([b["at_ns"] for b in batches],
                                 [10_000_000_000, 10_100_000_000, 10_100_000_000])
                self.assertEqual(set(batches[-1]["commands"]), set(self.xy))
                self.assertTrue(all(tuple(v) == _ZERO for v in batches[-1]["commands"].values()))
                self.assertIn(10_050_000_000,
                              [event["requested_at_ns"] for event in lab.report()["late_stops"]])
                for rid in self.xy:
                    self.assertNotEqual(auth.status(rid).owner, "navigation_lab")
                self.tick(lab, 10.2)
                self.assertEqual(self.batches(lab), batches)

    def test_missing_entire_observation_batch_retires_the_active_group(self):
        lab = self.lab()
        self.assertEqual(self.confirm(lab).phase, "running")
        step = lab.tick(10.1, None, self.key, at_ns=10_100_000_000)
        self.assertNotEqual(step.phase, "running")
        batches = self.batches(lab)
        self.assertEqual([b["kind"] for b in batches], ["motion", "neutral"])
        self.assertEqual(set(batches[-1]["commands"]), set(self.xy))
        self.assertTrue(all(tuple(v) == _ZERO for v in batches[-1]["commands"].values()))
        for rid in self.xy:
            self.assertNotEqual(self.authority.status(rid).owner, "navigation_lab")
        self.tick(lab, 10.2)
        self.confirm(lab, 10.3)
        self.assertEqual(self.batches(lab), batches)
