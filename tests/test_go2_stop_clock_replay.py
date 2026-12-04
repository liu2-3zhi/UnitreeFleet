"""Behavioural v2 stop review tests. All coordinates/clocks are generated test data.

"field" in a fixture tests a branch in the imported-record review; it is not an
assertion about an actual robot. No transport library or hardware is involved.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

from go2_site_replay import main, review_file


_MS = 1_000_000
# Above float64's integer-nanosecond precision; this offset must cancel exactly.
_ORIGIN = 1_720_000_000_000_000_011
_IDS = {"robot_id": "fixture-robot", "session_id": "fixture-run", "clock_id": "review:boot-1"}
_RAW = {"body": "body:boot-2", "tracker": "tracker:boot-3"}
_FRAME = {"body": "odom", "tracker": "survey"}


def event(ms, typ, **fields):
    return {**_IDS, "received_ns": _ORIGIN + ms * _MS, "type": typ, **fields}


def sample(ms, *, source="body", delay=4, uncertainty=0, x=0., speed=None, **fields):
    raw = {"clock_id": _RAW[source], "tick_ns": ms * _MS, "uncertainty_ns": uncertainty * _MS}
    motion = {"x_m": x, "y_m": 0., "yaw_rad": 0.}
    if speed is not None:
        motion.update(vx_mps=speed, vy_mps=0., wz_radps=0.)
    return event(ms + delay, "observation", source=source, frame_id=_FRAME[source],
                 **{**motion, "sample_clock": raw, **fields})


def document(*observations, reason="manual", evidence="field", **limits):
    config = {**_IDS, "evidence_kind": evidence, "linear_stop_mps": .03,
              "angular_stop_radps": .1, "stable_s": .2, "max_sample_gap_s": .12,
              "max_sample_age_s": .15, "streams": {
                  "body": {"kind":"onboard", "frame_id":"odom"},
                  "tracker": {"kind":"external", "frame_id":"survey"}},
              **limits}
    # Two independent stream boots; exact synthetic reference anchors. Stamp
    # quantization below is intentionally independent of reference-clock drift.
    clocks = {name: {"source_clock_id": clock, "reference_clock_id": _IDS["clock_id"],
                     "max_drift_ppm": 0, "anchors": [
                         {"tick_ns": ms * _MS, "reference_min_ns": _ORIGIN + ms * _MS,
                          "reference_max_ns": _ORIGIN + ms * _MS} for ms in (500, 2500)]}
              for name, clock in _RAW.items()}
    events = [event(750,"connection",connected=True),
              event(1000,"stop_request",request_id="S",reason=reason), *observations]
    return {"schema":"unitree.go2-stop-observations", "version":2, "config":config,
            "clock_mappings":clocks, "events":sorted(events,key=lambda row: row["received_ns"])}


class StopClockReplayTests(unittest.TestCase):
    def path(self, doc):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = Path(temp.name) / "stop.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def trial(self, doc):
        report = review_file(self.path(doc))
        self.assertFalse(report["motion_authorized"])
        self.assertFalse(report["source_authenticity_verified"])
        self.assertEqual(report["review"]["timing_mode"],"bounded_raw_clocks")
        one, = report["review"]["trials"]
        return one

    def test_cli_exact_mapped_field_stop_is_only_a_recorded_observation(self):
        doc = document(*(sample(ms) for ms in (1010,1110,1210)))
        path = self.path(doc)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main([str(path)])
        result = json.loads(out.getvalue())
        self.assertEqual(result["input_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertFalse(result["motion_authorized"])
        self.assertFalse(result["source_authenticity_verified"])
        self.assertEqual(result["review"]["timing_mode"], "bounded_raw_clocks")
        t, = result["review"]["trials"]
        self.assertEqual((t["measurement_result"],t["physical_stop"]),("stable_in_recording","observed"))

    def test_explicit_bounded_clock_evidence_cannot_promote_simulation(self):
        t = self.trial(document(*(sample(ms, uncertainty=3, delay=8) for ms in (1020,1120,1220,1320)),
                                evidence="simulation"))
        self.assertEqual(t["measurement_result"], "stable_in_recording")
        self.assertEqual(t["physical_stop"], "unconfirmed")

    def test_v1_field_preprojected_seconds_remain_an_unattested_timing_record(self):
        d = document(*(sample(ms) for ms in (1010,1110,1210)))
        d["version"] = 1
        del d["clock_mappings"]
        for e in d["events"]:
            e["time_s"] = (e.pop("received_ns") - _ORIGIN) / 1e9
            if e["type"] == "observation":
                e["sample_time_s"] = e.pop("sample_clock")["tick_ns"] / 1e9
        r = review_file(self.path(d))
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["review"]["trials"][0]["physical_stop"], "unconfirmed")
        from go2_stop_observation import analyze_stop_observations
        direct = analyze_stop_observations(d["config"], d["events"])
        self.assertEqual(direct["trials"][0]["physical_stop"], "unconfirmed")
        self.assertFalse(direct["motion_authorized"])

    def test_missing_foreign_or_unbracketed_measurement_clock_never_inherits_arrival(self):
        for bad in (None, {"clock_id": "body:previous-boot", "tick_ns": 1_100*_MS, "uncertainty_ns": 0},
                    {"clock_id": _RAW["body"], "tick_ns": 3_000*_MS, "uncertainty_ns": 0}):
            with self.subTest(clock=bad):
                d = document(sample(1010),sample(1110,sample_clock=bad),sample(1210))
                self.assertEqual(self.trial(d)["measurement_result"], "unconfirmed")

    def test_earliest_possible_capture_precedes_request_even_by_one_ns(self):
        raw = {"clock_id":_RAW["body"], "tick_ns":1_000*_MS, "uncertainty_ns":1}
        d = document(sample(1000,sample_clock=raw), sample(1100), sample(1200))
        self.assertEqual(self.trial(d)["measurement_result"], "unconfirmed")

    def test_lower_bound_on_dwell_not_the_span_between_means(self):
        # The observed centers span 220ms, but compatible capture times can
        # span only 180ms. The loose 170ms gap does not itself fail this case.
        d = document(*(sample(ms,uncertainty=20,delay=25) for ms in (1030,1140,1250)),
                     max_sample_gap_s=.17)
        self.assertEqual(self.trial(d)["measurement_result"], "unconfirmed")

    def test_upper_bound_on_gap_not_the_nominal_sample_period(self):
        # Centers are 100ms apart, possible 130ms gaps exceed this run's 120ms limit.
        d = document(*(sample(ms,uncertainty=15,delay=20) for ms in (1030,1130,1230,1330)))
        self.assertEqual(self.trial(d)["measurement_result"], "unconfirmed")

    def test_pose_speed_uses_shortest_possible_interval_for_positive_evidence(self):
        # 2.8 mm / 100ms passes 0.03m/s; 2.8 mm / 60ms does not.
        d = document(*(sample(ms,x=i*.0028,uncertainty=20,delay=25)
                       for i,ms in enumerate((1030,1130,1230,1330,1430))),
                     max_sample_gap_s=.15)
        self.assertEqual(self.trial(d)["measurement_result"], "unconfirmed")

    def test_post_loss_requires_external_window_entirely_since_loss(self):
        loss = event(1120,"connection",connected=False)
        t = self.trial(document(loss, *(sample(ms) for ms in (1130,1230,1330,1430))))
        self.assertEqual(t["physical_stop"], "unconfirmed")
        after = [loss, sample(1120,source="tracker",uncertainty=10,delay=15),
                 sample(1220, source="tracker"),sample(1320,source="tracker")]
        self.assertEqual(self.trial(document(*after))["measurement_result"], "unconfirmed")
        after.append(sample(1420,source="tracker"))
        t = self.trial(document(*after))
        self.assertEqual((t["physical_stop"],t["evidence_source"]),("observed","tracker"))

    def test_late_fast_pose_vetoes_other_stream_but_does_not_permanently_poison_it(self):
        val = [sample(1010),sample(1110),sample(1210),sample(1140,source="tracker"),
               sample(1080,source="tracker",delay=110,speed=.7)]
        self.assertEqual(self.trial(document(*val))["measurement_result"],"unconfirmed")
        self.assertEqual(self.trial(document(*val,sample(1310),sample(1410)))["physical_stop"],"observed")

    def test_tampered_quiet_stamp_cannot_supply_dwell_but_reordered_motion_vetoes(self):
        val = [sample(1010),sample(1110),sample(1210,sample_clock=None),
               sample(1220,source="tracker"),sample(1170,source="tracker",delay=70,speed=.5)]
        self.assertEqual(self.trial(document(*val))["measurement_result"],"unconfirmed")

    def test_late_trusted_motion_is_attributed_to_the_old_capture_window(self):
        # The relay delivers this packet after S already closed. Its ACQUISITION
        # interval is still inside S's proposed stable window; do not assign
        # the contradiction only to the new command/stop.
        closing_events = (event(1220, "motion_command", vx_mps=.4, vy_mps=0., wz_radps=0.),
                          event(1220, "stop_request", request_id="S2", reason="emergency"))
        for closing in closing_events:
            with self.subTest(ends=closing["type"]):
                d = document(sample(1010), sample(1110), sample(1210),
                             sample(1140, source="tracker"), closing,
                             sample(1170, source="tracker", delay=75, speed=1.))
                r = review_file(self.path(d))
                by_id = {t["request_id"]: t for t in r["review"]["trials"]}
                self.assertEqual(by_id["S"]["measurement_result"], "unconfirmed")
                self.assertEqual(by_id["S"]["physical_stop"], "unconfirmed")

    def test_wide_capture_interval_cannot_hide_behind_an_interleaved_quiet_pose(self):
        # The wider sample may have occurred just before the displaced pose.
        # An intervening same-pose receipt must not hide that possibility.
        rng = random.Random(550193)
        for run in range(30):
            with self.subTest(run=run):
                wide = rng.randint(84, 90)
                moved = rng.randint(1175, 1182)
                quiet = rng.randint(1065, 1085)
                tracker = [sample(1100, source="tracker", uncertainty=wide, delay=wide+5),
                           sample(quiet, source="tracker"),
                           sample(moved, source="tracker", x=.002)]
                rng.shuffle(tracker)
                doc = document(sample(1010), sample(1110), sample(1210), *tracker,
                               max_sample_age_s=.20)
                self.assertEqual(self.trial(doc)["measurement_result"], "unconfirmed")

    def test_sparse_tracker_motion_can_disprove_but_not_prove_short_gap_stability(self):
        # A long gap blocks using tracker as the positive witness. It does
        # not erase a displacement that requires movement over the claimed
        # body's steady interval even at the longest possible elapsed time.
        tracker = (sample(1010, source="tracker"), sample(1210, source="tracker", x=.31))
        quiet = [sample(ms) for ms in (1010,1110,1210)]
        self.assertEqual(self.trial(document(*quiet,*tracker))["physical_stop"],"unconfirmed")
        quiet.extend((sample(1310),sample(1410)))
        self.assertEqual(self.trial(document(*quiet,*tracker))["physical_stop"],"observed")
