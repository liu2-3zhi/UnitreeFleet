"""Synthetic-only terrain evidence. Test parameters are NOT a Go2 calibration."""
from dataclasses import replace
import math
import unittest

import numpy as np

from go2_terrain_safety import (BodyGroundFrame, MotionSample, TerrainCalibration,
                                TerrainState, assess_terrain)


class TerrainTests(unittest.TestCase):
    def setUp(self):
        self.cal = TerrainCalibration(
            calibration_id='synthetic-A', body_length_m=.60, body_width_m=.30,
            foot_front_m=.34, foot_back_m=.32, foot_left_m=.20, foot_right_m=.22,
            position_margin_m=.015, coverage_cell_m=.10, max_scan_age_s=.22,
            max_sync_skew_s=.025, stop_latency_s=.13, min_brake_mps2=.6,
            min_yaw_brake_radps2=1.4, max_speed_mps=.65, max_yaw_rate_radps=1.8,
            ground_tolerance_m=.015, max_drop_m=.095, max_rise_m=.085, max_grade=.18)
        xy = np.arange(-1.9875, 2.0, .025)
        x, y = np.meshgrid(xy, xy)
        self.points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.3)))
        self.frame = BodyGroundFrame(
            points=self.points, session_id='test-1', calibration_id='synthetic-A',
            frame_id='body_flu_level', live_verified=True, captured_monotonic=9.94,
            received_monotonic=9.98, transform_monotonic=9.94, ground_monotonic=9.94,
            ground_plane=(0., 0., -.30), ground_verified=True)
        self.motion = MotionSample('test-1', 9.95, (0., 0., 0.), (0., 0., 0.), envelope_verified=True)

    def assess(self, frame=None, motion=None, cal=None):
        return assess_terrain(self.frame if frame is None else frame,
                              self.motion if motion is None else motion,
                              self.cal if cal is None else cal, now=10., expected_session='test-1')

    def command(self, vx=0., vy=0., omega=0.):
        return replace(self.motion, requested=(vx, vy, omega))

    def test_plane_and_complete_positive_returns(self):
        verdict = self.assess(motion=self.command(.5))
        self.assertIs(verdict.state, TerrainState.SUPPORTED)
        self.assertGreater(verdict.required_patches, 0)
        self.assertEqual(verdict.observed_patches, verdict.required_patches)
        self.assertGreater(verdict.bounds_xy[2], .60)  # footprint + latency + braking
        slope = .08
        points = self.points.copy(); points[:, 2] += slope * points[:, 0]
        self.assertIs(self.assess(frame=replace(self.frame, points=points, ground_plane=(slope, 0., -.30))).state,
                      TerrainState.SUPPORTED)

    def test_directed_sweeps_and_turn_corners(self):
        # Each drop is outside the stationary hull and in the requested swept region.
        for twist, point in [((.55, 0., 0.), (.64, .01)),
                             ((-.55, 0., 0.), (-.64, .01)),
                             ((0., .55, 0.), (.01, .54)),
                             ((0., -.55, 0.), (.01, -.54)),
                             ((0., 0., 1.4), (.07, .35)),
                             ((.28, -.35, .8), (.49, -.40))]:
            with self.subTest(twist=twist):
                scene = replace(self.frame, points=np.vstack((self.points, (*point, -.52))))
                self.assertIs(self.assess(frame=scene).state, TerrainState.SUPPORTED)
                self.assertEqual(self.assess(frame=scene, motion=self.command(*twist)).reason, 'drop')

    def test_bounds_enclose_curved_braking_and_all_footprint_corners(self):
        # Independent time integration of a delayed braking trajectory, used
        # only as a containment regression; the evaluator itself never steps time.
        c = self.cal
        corners = np.array([(x, y) for x in (-c.foot_back_m, c.foot_front_m)
                            for y in (-c.foot_right_m, c.foot_left_m)])
        for vx, vy, omega in ((.32, -.41, 1.3), (-.38, .28, -1.5), (0., 0., -1.2)):
            speed = math.hypot(vx, vy)
            motion = replace(self.motion, measured=(vx, vy, omega), requested=(0., 0., 0.))
            verdict = self.assess(motion=motion)
            self.assertIs(verdict.state, TerrainState.SUPPORTED)
            xmin, ymin, xmax, ymax = verdict.bounds_xy
            delay = 10. - self.frame.captured_monotonic + c.stop_latency_s
            horizon = delay + max(speed/c.min_brake_mps2, abs(omega)/c.min_yaw_brake_radps2)
            center = np.zeros(2); yaw = 0.
            dt = horizon / 256
            for i in range(257):
                rot = np.array(((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw))))
                xy = corners @ rot.T + center
                self.assertTrue(np.all(xy >= (xmin, ymin)) and np.all(xy <= (xmax, ymax)))
                braking_time = max(0., (i + .5)*dt - delay)
                factor = max(0., 1 - c.min_brake_mps2*braking_time/speed) if speed else 0.
                center += dt*factor*(rot @ np.array([vx, vy]))
                yaw += dt*math.copysign(max(0., abs(omega)-c.min_yaw_brake_radps2*braking_time), omega)

    def test_halt_command_does_not_discard_actual_speed_or_foot_reach(self):
        motion = replace(self.motion, measured=(0., -.5, 0.))
        scene = replace(self.frame, points=np.vstack((self.points, (0., -.50, -.50))))
        self.assertEqual(self.assess(scene, motion).reason, 'drop')
        # The support envelope extends outside the chassis to possible footfalls.
        scene = replace(self.frame, points=np.vstack((self.points, (0., -.21, -.15))))
        self.assertEqual(self.assess(scene).reason, 'rise')

    def test_unobserved_subcell_and_duplicates_are_not_evidence(self):
        x, y = self.points.T[:2]
        missing = (x >= .05) & (x < .10) & (y >= .05) & (y < .10)
        cropped = np.vstack((self.points[~missing], np.repeat(self.points[[0]], 300, axis=0)))
        verdict = self.assess(replace(self.frame, points=cropped))
        self.assertIs(verdict.state, TerrainState.UNKNOWN)
        self.assertEqual(verdict.reason, 'missing_ground')
        self.assertLess(verdict.observed_patches, verdict.required_patches)
        both = self.assess(replace(self.frame, points=np.vstack((cropped, (0., .1, -.49)))))
        self.assertIs(both.state, TerrainState.HAZARD)

    def test_unmodelled_height_slope_missing_ground_and_bad_input(self):
        scene = replace(self.frame, points=np.vstack((self.points, (0., .1, -.34))))
        self.assertEqual(self.assess(scene).reason, 'unmodelled_surface')
        self.assertIs(self.assess(replace(self.frame, ground_plane=None)).state, TerrainState.UNKNOWN)
        self.assertIs(self.assess(replace(self.frame, ground_plane=(.7, 0., -.3))).state, TerrainState.HAZARD)
        for points in ([], np.array([[np.nan, 0., 0.]]), [[1., 2.]], [[0., 0., -.3]]):
            self.assertIs(self.assess(replace(self.frame, points=points)).state, TerrainState.UNKNOWN)

    def test_live_source_transform_session_and_timing_fail_closed(self):
        bad = [dict(live_verified=False), dict(ground_verified=False), dict(frame_id='odom'), dict(calibration_id='other'),
               dict(session_id='reconnect'), dict(captured_monotonic=9.0),
               dict(captured_monotonic=None), dict(received_monotonic=10.01),
               dict(transform_monotonic=9.80), dict(ground_monotonic=9.80)]
        for change in bad:
            with self.subTest(change=change):
                self.assertIs(self.assess(replace(self.frame, **change)).state, TerrainState.UNKNOWN)
        for motion in (replace(self.motion, envelope_verified=False), replace(self.motion, session_id='other'), replace(self.motion, measured_at=9.5),
                       self.command(.9), self.command(omega=-2.1), self.command(math.nan)):
            self.assertIs(self.assess(motion=motion).state, TerrainState.UNKNOWN)

    def test_no_calibration_or_out_of_budget_cannot_pass(self):
        self.assertIs(assess_terrain(self.frame, self.motion, None, now=10., expected_session='test-1').state,
                      TerrainState.UNKNOWN)
        for cal in (replace(self.cal, min_brake_mps2=0.), replace(self.cal, max_scan_age_s=math.inf),
                    replace(self.cal, coverage_cell_m=1e-7), replace(self.cal, calibration_id='')):
            self.assertIs(self.assess(cal=cal).state, TerrainState.UNKNOWN)

if __name__ == '__main__':
    unittest.main()
