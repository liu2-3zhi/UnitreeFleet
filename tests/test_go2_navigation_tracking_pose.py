"""Offline, bounded and scalar tracking tests; no SDK, network or device."""
from dataclasses import replace
import math
import unittest

from go2_navigation_run import NavigationRun, map_key
from offline_navigation import plan_formation


class TrackingPoseTests(unittest.TestCase):
    def model(self, members=("A",), *, yaw=0., margin=.025):
        from tests.test_go2_navigation_run import NavigationRunTests
        # Real planner, supervisor and ground evaluator from the existing fixture.
        h = NavigationRunTests()
        h.setUp()
        h.xy = {n:h.xy[n] for n in members}
        h.sessions = {n:h.sessions[n] for n in members}
        h.cal = replace(h.cal, position_margin_m=margin)
        key = map_key(h.nav)
        route = plan_formation(h.nav,h.xy,'A',h.goal)
        self.assertTrue(route.ok)
        run = NavigationRun(h.nav,route,'A',h.sessions,
                            initial_yaws=dict.fromkeys(members,yaw),limits=h.limits)
        def apply(ms, *, lo=None, hi=None, bounded=True, dy=0., dx=0., heading=None,
                  calibration=None, damaged=None, start=False):
            lo = ms if lo is None else lo
            hi = ms if hi is None else hi
            readings = h.observations(lo/1000)
            boot = 8_000_000_000_000_000_011
            bounds = (boot+lo*1_000_000,boot+hi*1_000_000) if bounded else None
            for name, obs in readings.items():
                x,y = obs.pose[:2]
                current = replace(obs, pose=(x,y,yaw), stamp_bounds_ns=bounds)
                if name == members[-1]:
                    current = replace(current, pose=(x+dx, y+dy, yaw if heading is None else heading),
                                      calibration=calibration or current.calibration, **(damaged or {}))
                readings[name] = current
            return (run.confirm if start else run.tick)(run.token,ms/1000,readings,key)
        return apply, h

    def test_tracking_jump_stops_solo_and_entire_team_no_auto_resume(self):
        for members in (("A",), ("A","B")):
            for bounded in (True,False):
                for movement in ({"dy":.8},{"heading":1.2}):
                    with self.subTest(members=members,bounded=bounded,movement=movement):
                        apply,_ = self.model(members)
                        self.assertEqual(apply(10_000, bounded=bounded, start=True).phase, "running")
                        rejected = apply(10_100, bounded=bounded, **movement)
                        self.assertEqual((rejected.phase,rejected.robot,rejected.reason),
                                         ("stop_requested",members[-1],"localization_jump"))
                        self.assertEqual(rejected.twists, dict.fromkeys(members,(0.,0.,0.)))
                        self.assertNotEqual(apply(10_200,bounded=bounded).phase,"running")

    def test_uses_largest_possible_capture_gap_and_calibrated_not_command_speed(self):
        # 230 ms max acquisition interval, .50 m/s calibrated (not .40 m/s command),
        # plus .003 m positional uncertainty at each end => .121 m.
        for dx, phase in ((.117,"running"),(.13,"stop_requested")):
            with self.subTest(dx=dx):
                apply,_ = self.model(margin=.003)
                self.assertEqual(apply(10200,lo=10000,hi=10190,start=True).phase,"running")
                self.assertEqual(apply(10240,lo=10200,hi=10230,dx=dx).phase,phase)

    def test_late_receipt_cannot_enlarge_a_short_capture_gap(self):
        for bounded in (False,True):
            with self.subTest(bounded=bounded):
                apply,_ = self.model(margin=.003)
                self.assertEqual(apply(10000,lo=9980,hi=9980,bounded=bounded,start=True).phase,"running")
                s = apply(10200,lo=10000,hi=10000,dx=.08,bounded=bounded)
                self.assertEqual((s.phase,s.reason),("stop_requested","localization_jump"))

    def test_wrapped_yaw_normal_steps_and_low_frequency_feedback_remain_valid(self):
        apply,_ = self.model(yaw=math.pi-.02)
        self.assertEqual(apply(10_000,start=True).phase,"running")
        self.assertEqual(apply(10_320,dx=.13,heading=-math.pi+.02).phase,"running")
        self.assertEqual(apply(10_420,dx=.16,heading=-math.pi+.04).phase,"running")

    def test_same_scalar_stamp_cannot_walk_via_repeated_small_pose_edits(self):
        apply,_ = self.model()
        self.assertEqual(apply(10_000,bounded=False,start=True).phase,"running")
        self.assertEqual(apply(10_001,lo=10_000,bounded=False).phase,"running")
        self.assertEqual(apply(10_002,lo=10_000,bounded=False,dx=.02).phase,"stop_requested")

    def test_jump_to_goal_does_not_start_arrival_window(self):
        apply,_ = self.model()
        self.assertEqual(apply(10000,start=True).phase,"running")
        s=apply(10100,dx=1.5)
        self.assertEqual((s.phase,s.reason),("stop_requested","localization_jump"))

    def test_unbridged_capture_gap_or_changed_speed_model_requires_new_run(self):
        apply,_ = self.model()
        self.assertEqual(apply(10200,lo=10000,hi=10190,start=True).phase,"running")
        # Host cadence .20 s looks fine; independent capture interval could be .40 s.
        s=apply(10400,lo=10300,hi=10400)
        self.assertEqual((s.phase,s.reason),("stop_requested","tracking_feedback_gap"))
        apply,h = self.model()
        self.assertEqual(apply(10000,start=True).phase,"running")
        s=apply(10100,dx=.8,calibration=replace(h.cal,max_speed_mps=12.))
        self.assertEqual((s.phase,s.reason),("stop_requested","tracking_calibration_changed"))

    def test_clock_and_session_checks_are_not_replaced_by_distance_comparison(self):
        for damaged, reason in (({"stamp_bounds_ns":None},"mixed_feedback_clock"),
                                ({"connection_epoch":2},"session_changed")):
            apply,_ = self.model()
            self.assertEqual(apply(10_000,start=True).phase,"running")
            s=apply(10_100,dx=.8,damaged=damaged)
            self.assertEqual((s.phase,s.reason),("stop_requested",reason))


if __name__ == '__main__':
    unittest.main()
