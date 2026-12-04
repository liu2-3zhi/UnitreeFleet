"""Fabricated replay inputs exercise report semantics, not physical hardware."""
import math
import unittest

from go2_stop_observation import analyze_stop_observations


IDS = dict(robot_id="dog-1", session_id="epoch-1", clock_id="capture-monotonic")


def cfg(**overrides):
    return dict(dict(IDS, evidence_kind="field", linear_stop_mps=.03, angular_stop_radps=.1,
                     stable_s=.20, max_sample_gap_s=.11,
                     streams={"body": {"kind": "onboard", "frame_id": "odom"},
                              "tracker": {"kind": "external", "frame_id": "survey"}}), **overrides)


def event(t, typ, **kwargs):
    return {**IDS, "time_s": t, "type": typ, **kwargs}


def pose(t, x=0., y=0., yaw=0., source="body", **overrides):
    return {**event(t, "observation", source=source, frame_id=("odom" if source == "body" else "survey"),
                    sample_time_s=t, x_m=x, y_m=y, yaw_rad=yaw), **overrides}


def request(t=1., reason="manual", rid="s1"):
    return event(t, "stop_request", request_id=rid, reason=reason)


def run(events, **config):
    return analyze_stop_observations(cfg(**config), events)


class StopObservationTests(unittest.TestCase):
    def test_feedback_is_not_a_brake_and_watchdog_is_not_an_observation(self):
        r = run([request(reason="emergency"), event(1.01,"stop_tx",request_id="s1",result="acknowledged"),
                 event(1.02, "watchdog", fired=True)])
        t, = r["trials"]
        self.assertEqual(t["delivery"], "acknowledged")
        self.assertTrue(t["watchdog_fired"])
        self.assertEqual(t["physical_stop"], "unconfirmed")
        self.assertIsNone(t["latency_s"])
        self.assertFalse(r["motion_authorized"])

    def test_observed_stop_reports_sampled_path_not_net_displacement(self):
        # A dog backs up after being asked to stop. Net displacement is zero but
        # path travelled is 6 cm; a stopped pose alone cannot establish this.
        r = run([event(.80, "connection", connected=True), request(), pose(1),
                 pose(1.08, .03),pose(1.16),pose(1.24),pose(1.32),pose(1.4)])
        t, = r["trials"]
        self.assertEqual(t["measurement_result"], "stable_in_recording")
        self.assertEqual(t["delivery"], "not_recorded")
        self.assertAlmostEqual(t["residual_travel_m"], .06)
        self.assertAlmostEqual(t["latency_s"], .4)
        self.assertGreaterEqual(t["stable_window_s"], .2)

    def test_legacy_paths_never_claim_physical_stop_even_if_labeled_field(self):
        events = [event(.9,"connection",connected=True),request(),pose(1.),pose(1.1),pose(1.2)]
        for kind in ("simulation","unknown","field"):
            t, = run(events,evidence_kind=kind)["trials"]
            self.assertEqual(t["measurement_result"],"stable_in_recording")
            self.assertEqual(t["physical_stop"],"unconfirmed")

    def test_after_disconnect_onboard_samples_are_not_independent(self):
        base = [event(.9,"connection",connected=True), request(), pose(1.),
                event(1.05,"connection",connected=False),pose(1.1),pose(1.2),pose(1.3)]
        self.assertEqual(run(base)["trials"][0]["measurement_result"],"unconfirmed")
        t, = run(base + [pose(t,source="tracker") for t in (1.31,1.4,1.5,1.6)])["trials"]
        self.assertEqual(t["measurement_result"],"stable_in_recording")
        self.assertEqual(t["evidence_source"], "tracker")
        self.assertIsNone(t["residual_travel_m"])  # unseen before external samples

    def test_failed_delivery_does_not_negate_later_measured_stop(self):
        evs = [request(reason="link_loss"),event(1.001,"stop_tx",result="failed",request_id="s1")]
        evs += [event(t,"observation",source="tracker",frame_id="survey",sample_time_s=t,
                      vx_mps=0.,vy_mps=0.,wz_radps=0.) for t in (1.02,1.12,1.22)]
        t,=run(evs)["trials"]
        self.assertEqual((t["reason"],t["delivery"],t["measurement_result"]),("link_loss","failed","stable_in_recording"))
        self.assertIsNone(t["residual_travel_m"])

    def test_cannot_bridge_two_streams_gaps_invalid_identity_or_old_samples(self):
        prefix = [event(.9,"connection",connected=True), request(), pose(1.), pose(1.1)]
        for tail in ([pose(1.2,source="tracker")], [pose(1.3)],
                     [pose(1.2,robot_id="other")], [pose(1.2,session_id="old")],
                     [pose(1.2,frame_id="wrong")], [pose(1.2,clock_id="wall")],
                     [pose(1.2,sample_time_s=1.1)], [pose(1.2,sample_time_s=.9)]):
            with self.subTest(tail=tail):
                self.assertEqual(run(prefix+tail)["trials"][0]["measurement_result"],"unconfirmed")

    def test_zero_reported_twist_cannot_override_observed_rotation_or_drift(self):
        for quantity in ("x_m","yaw_rad"):
            evs=[event(.9,"connection",connected=True),request()]
            evs += [pose(t, **{quantity: i*.2,"vx_mps":0., "vy_mps":0., "wz_radps":0.})
                    for i,t in enumerate((1.,1.1,1.2))]
            self.assertEqual(run(evs)["trials"][0]["measurement_result"],"unconfirmed")

    def test_restart_or_later_measurement_of_motion_breaks_confirmation(self):
        t,=run([event(.9,"connection",connected=True),request(),pose(1.),pose(1.1),
                event(1.15,"motion_command"),pose(1.2),pose(1.3)])["trials"]
        self.assertEqual(t["measurement_result"],"unconfirmed")
        t,=run([event(.9,"connection",connected=True),request(),pose(1.),pose(1.1),pose(1.2),
                pose(1.25,source="tracker",vx_mps=.8,vy_mps=0.,wz_radps=0.)])["trials"]
        self.assertEqual(t["measurement_result"],"unconfirmed")

    def test_reports_incomplete_worst_case_as_incomplete_and_keeps_request_ids_distinct(self):
        r=run([event(.9,"connection",connected=True),request(),pose(1.),pose(1.1),pose(1.2),
               request(2.,reason="telemetry_timeout",rid="s2"),
               event(2.01,"stop_tx",request_id="s1",result="sent")])
        self.assertEqual(r["summary"]["unconfirmed"],2)
        self.assertEqual([t["measurement_result"] for t in r["trials"]],
                         ["stable_in_recording", "unconfirmed"])
        self.assertEqual(r["trials"][1]["delivery"],"not_recorded")
        self.assertFalse(r["summary"]["all_stops_observed"])

    def test_invalid_config_nonfinite_partial_vectors_and_clock_reversal(self):
        for overrides in ({"stable_s":0},{"max_sample_gap_s":float('nan')},{"angular_stop_radps":False}):
            with self.assertRaises(ValueError): run([],**overrides)
        bad = ([request(),request(1.2)], [request(),pose(.8)],
               [request(),pose(1.1,x_m=math.inf)], [request(),event(1.1,"observation",source="tracker",
                                             frame_id="survey",sample_time_s=1.1,vx_mps=0.)])
        for events in bad:
            with self.assertRaises(ValueError): run(events)

    def test_extreme_finite_values_and_oversized_integers_fail_as_invalid_schema(self):
        for number in (1e308, -(10**600)):
            for key in ("x_m", "yaw_rad", "sample_time_s"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    run([request(), pose(1.01, **{key:number})])
            with self.assertRaises(ValueError):
                run([], linear_stop_mps=number)

    def test_fresh_samples_bracketing_request_expose_interpolation_not_physical_bound(self):
        t, = run([event(.8,"connection",connected=True), pose(.95, -.02), request(),
                  pose(1.05, .02),pose(1.15, .02),pose(1.25, .02)])["trials"]
        self.assertEqual(t["measurement_result"], "stable_in_recording")
        self.assertEqual(t["distance_basis"], "interpolated_request_anchor")
        self.assertAlmostEqual(t["residual_travel_m"], .02)
        self.assertIsNone(t["watchdog_fired"])

    def test_fresh_late_twist_is_counterevidence_across_streams_but_later_stop_can_pass(self):
        evs = [event(.9, "connection", connected=True), request(), pose(1.), pose(1.10),
               pose(1.14, source="tracker"), pose(1.19, source="tracker", sample_time_s=1.08,
                                                   vx_mps=1., vy_mps=0., wz_radps=0.), pose(1.21)]
        r = run(evs, max_sample_age_s=.15)
        self.assertEqual(r["ignored"]["duplicate_or_reordered_sample"], 1)
        self.assertEqual(r["trials"][0]["measurement_result"], "unconfirmed")
        recovered, = run(evs + [pose(1.31), pose(1.41)], max_sample_age_s=.15)["trials"]
        self.assertEqual(recovered["measurement_result"], "stable_in_recording")
        self.assertGreaterEqual(recovered["stable_from_s"], 1.14)

    def test_fresh_late_pose_excursion_invalidates_cross_stream_window(self):
        # In acquisition order the tracker left and came back; both of its
        # ordinary (receive-order) endpoints alone incorrectly look stationary.
        r = run([event(.9,"connection",connected=True),request(),pose(1.),
                 pose(1.02, source="tracker"), pose(1.10),
                 pose(1.14, source="tracker"), pose(1.19, .45, source="tracker", sample_time_s=1.08),
                 pose(1.21)], max_sample_age_s=.15)
        self.assertEqual(r["trials"][0]["measurement_result"], "unconfirmed")

    def test_unrelated_stale_packet_does_not_erase_fresh_displacement(self):
        r = run([event(.9, "connection", connected=True), request(), pose(1.),
                 pose(1.02, source="tracker"),
                 pose(1.09, source="tracker", sample_time_s=.70),
                 pose(1.10), pose(1.12, .40, source="tracker"), pose(1.21)])
        self.assertEqual(r["ignored"]["stale_or_future_sample"], 1)
        self.assertEqual(r["trials"][0]["measurement_result"], "unconfirmed")

    def test_reordered_quiet_samples_cannot_fill_the_positive_confirmation_window(self):
        t, = run([request(),pose(1.,source="tracker"),pose(1.20,source="tracker"),
                  pose(1.21,source="tracker",sample_time_s=1.10)],
                 max_sample_age_s=.15)["trials"]
        self.assertEqual(t["measurement_result"],"unconfirmed")

    def test_request_time_position_anchor_contradicts_other_sensors_stable_window(self):
        evs = [event(.9,"connection",connected=True),pose(1.,source="tracker"),request(),
               pose(1.),pose(1.09,.45,source="tracker"),pose(1.10),pose(1.21)]
        t,=run(evs)["trials"]
        self.assertEqual(t["measurement_result"],"unconfirmed")
        later,=run(evs+[pose(1.31)])["trials"]
        self.assertEqual(later["measurement_result"],"stable_in_recording")
        self.assertGreaterEqual(later["stable_from_s"],1.09)

    def test_untrusted_or_pre_request_reordered_motion_is_not_counterevidence(self):
        for bad in (pose(1.19,source="tracker",sample_time_s=.99,vx_mps=1.,vy_mps=0.,wz_radps=0.),
                    pose(1.19,source="tracker",frame_id="foreign",sample_time_s=1.08,
                         vx_mps=1.,vy_mps=0.,wz_radps=0.)):
            evs=[event(.9,"connection",connected=True),request(),pose(1.),pose(1.10),
                 pose(1.14,source="tracker"),bad,pose(1.21)]
            self.assertEqual(run(evs,max_sample_age_s=.25)["trials"][0]["measurement_result"],"stable_in_recording")
