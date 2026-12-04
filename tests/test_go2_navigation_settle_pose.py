"""Pure feedback tests: pose evidence and velocity must agree throughout a stop."""
from math import pi
from types import SimpleNamespace
import unittest

from go2_navigation_run import NavigationRun, NavigationSample, RunLimits, map_key
from offline_nav_map import NavMap


class SettlePoseTests(unittest.TestCase):
    def make_run(self, members=("A", "B"), *, bounded=True, cancel=False):
        nav = NavMap("sim-room", 1, .5, (0., 0.), ("." * 10,) * 10)
        poses = {"A": (1., 1.), "B": (1., 3.)}
        route = SimpleNamespace(ok=True, paths={n: (poses[n],) for n in members})
        key = map_key(nav)
        limits = RunLimits(.4, .7, .04, .07, .02, .035, .20, .5, .40, .12, .30)
        run = NavigationRun(nav, route, "A", {n:n for n in members},
                            initial_yaws={n:0. for n in members}, limits=limits)

        def sample(ms, *, dx=0., dyaw=0., lo=None, hi=None, active_key=key, confirm=False):
            # Only the last member experiences the fault. Large exact integer
            # ticks avoid accidentally basing the range test on float timestamps.
            lo, hi = (ms if lo is None else lo), (ms if hi is None else hi)
            base = 8_000_000_000_000_000_011
            bounds = (base + lo * 10**6, base + hi * 10**6) if bounded else None
            obs = {}
            for n in members:
                x, y = poses[n]
                pose = (x + dx, y, dyaw) if n == members[-1] else (x, y, 0.)
                obs[n] = NavigationSample(n, key, lo/1000, pose, (0., 0., 0.), True, True,
                    SimpleNamespace(requested=True, actual=True, status="verified", read_at=ms/1000,
                                    connection_epoch=1), True, None, None, True, True, True, 1, bounds)
            return (run.confirm if confirm else run.tick)(run.token, ms/1000, obs, active_key)

        self.assertEqual(sample(1000, confirm=True).reason, "goal_reached_stop_requested")
        if cancel:
            self.assertEqual(run.stop(run.token, "manual_takeover").reason, "manual_takeover")
        return sample

    def test_arrival_requires_fresh_all_member_window_after_leaving_pose_tolerance(self):
        for members in (("A",), ("A", "B")):
            for bounded in (False, True):
                for fault in ({"dx": .5}, {"dyaw": .3}):
                    with self.subTest(members=members, bounded=bounded, fault=fault):
                        sample = self.make_run(members, bounded=bounded)
                        sample(1050)
                        sample(1150, **fault)
                        self.assertEqual(sample(1260).phase, "stop_requested")
                        self.assertEqual(sample(1370).phase, "stop_requested")
                        self.assertEqual(sample(1470).phase, "arrived")

    def test_slow_excursion_across_goal_boundary_invalidates_an_otherwise_still_window(self):
        # Every displacement is compatible with the still-speed limit; only
        # checking that every sample was in the target would catch this.
        for field, inside, outside in (("dx", .0395, .0405), ("dyaw", .0695, .0705)):
            with self.subTest(axis=field):
                sample = self.make_run()
                sample(1050, **{field: inside})
                sample(1150, **{field: outside})
                self.assertEqual(sample(1260, **{field: inside}).phase, "stop_requested")
                self.assertEqual(sample(1470, **{field: inside}).phase, "arrived")

    def test_motion_within_goal_tolerance_still_contradicts_zero_speed(self):
        for fault in ({"dx": .03}, {"dyaw": .04}):
            for cancel in (False, True):
                with self.subTest(fault=fault, cancel=cancel):
                    sample = self.make_run(cancel=cancel)
                    sample(1050)
                    sample(1150, **fault)
                    self.assertEqual(sample(1260).phase, "stop_requested")
                    self.assertEqual(sample(1470).phase, "stopped" if cancel else "arrived")

    def test_pose_consistency_uses_shortest_guaranteed_acquisition_interval(self):
        for dx, expected in ((.0012, "stop_requested"), (.0001, "arrived")):
            with self.subTest(dx=dx):
                sample = self.make_run()
                sample(1090, lo=1010)
                # Actual capture separation can be 10 ms, not necessarily 100 ms.
                sample(1190, lo=1100, dx=dx)
                self.assertEqual(sample(1310, dx=dx).phase, expected)

    def test_revised_pose_at_same_scalar_stamp_is_not_another_stable_sample(self):
        sample = self.make_run(bounded=False, cancel=True)
        sample(1050)
        sample(1110)
        sample(1120, lo=1110, dx=.02)
        self.assertEqual(sample(1260).phase, "stop_requested")
        self.assertEqual(sample(1470).phase, "stopped")

    def test_wrapped_yaw_is_not_motion_and_stopping_outside_goal_is_not_arrival(self):
        sample = self.make_run(cancel=True)
        sample(1050, dyaw=pi-.0002)
        sample(1150, dyaw=-pi+.0002)
        self.assertEqual(sample(1260, dyaw=-pi+.0002).phase, "stopped")
        for kwargs in ({"dx": .5}, {"active_key": ("changed", 1, 0)}):
            sample = self.make_run()
            sample(1050, **kwargs)
            sample(1150, **kwargs)
            final = sample(1260, **kwargs)
            self.assertEqual((final.phase, final.reason), ("stopped", "arrival_not_verified"))


if __name__ == "__main__":
    unittest.main()
