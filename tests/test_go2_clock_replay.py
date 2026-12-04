"""Raw timestamp replay is not a fallback to arrival times or user clock flags."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from examples.make_go2_site_fixture import terrain_document, terrain_raw_clock_document as trace
from go2_site_replay import review_file


N = 1_000_000_000


class ClockReplayTests(unittest.TestCase):
    def review(self, doc):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"trace.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            return review_file(path)

    def test_raw_brackets_preserve_supported_drop_and_stale_without_authority(self):
        result = self.review(trace(origin=8_000_000_000*N))
        self.assertEqual(result["review"]["timing_mode"], "bounded_raw_clocks")
        self.assertEqual(result["review"]["totals"], {"supported": 1, "hazard": 1, "unknown": 1})
        rows = result["review"]["records"]
        self.assertEqual(rows[1]["terrain"]["reason"], "drop")
        self.assertEqual(rows[2]["terrain"]["reason"], "stale_or_unsynchronized")
        lower, upper = rows[0]["mapped_times_ns"]["capture"]
        self.assertLess(lower, 8_000_000_010*N)
        self.assertGreater(upper, 8_000_000_010*N)
        self.assertIs(result["motion_authorized"], False)
        self.assertIs(result["source_authenticity_verified"], False)

    def test_reset_unbracketed_and_coarse_resolution_stay_unknown(self):
        for changes, reason in (
            ({"clock_id": "rebooted-lidar"}, "clock_domain_mismatch"),
            ({"tick_ns": 3*N}, "clock_unbracketed"),
            ({"uncertainty_ns": N//2}, "capture_after_receipt_possible"),
        ):
            with self.subTest(changes=changes):
                doc = trace()
                doc["frames"][0]["timing"]["capture"].update(changes)
                row = self.review(doc)["review"]["records"][0]
                self.assertEqual(row["terrain"], {"state": "unknown", "reason": reason})

    def test_arrival_does_not_make_future_or_old_capture_valid(self):
        for key, value, reason in (
            ("received_ns", 10*N, "capture_after_receipt_possible"),
            ("replay_ns", 10*N, "receipt_after_replay"),
            ("replay_ns", 10*N + 219_900_000, "stale_or_unsynchronized"),
        ):
            with self.subTest(key=key,value=value):
                doc = trace()
                doc["frames"][0]["timing"][key] = value
                row = self.review(doc)["review"]["records"][0]
                self.assertEqual(row["terrain"]["reason"], reason)

    def test_overlapping_or_older_capture_interval_does_not_count_twice(self):
        doc = trace()
        for elapsed, advance in ((80_000_000, 100_000), (90_000_000,-100_000)):
            replay = copy.deepcopy(doc["frames"][0])
            replay["timing"]["replay_ns"] = 10*N + elapsed
            replay["timing"]["capture"]["tick_ns"] += advance
            doc["frames"].insert(-2, replay)
        result = self.review(doc)["review"]
        self.assertEqual([r["terrain"]["reason"] for r in result["records"][1:3]],
                         ["capture_not_advanced", "capture_not_advanced"])
        self.assertEqual(result["totals"]["supported"], 1)

    def test_inconsistent_anchor_chain_is_rejected_not_fitted(self):
        doc = trace()
        clock = doc["clock_mappings"]["capture"]
        # Intervals overlap pairwise after offset, but no single 0ppm offset
        # satisfies all three observations.
        clock["max_drift_ppm"] = 0
        clock["anchors"] = [
            {"tick_ns": t*N, "reference_min_ns": t*N+lo, "reference_max_ns": t*N+hi}
            for t, (lo, hi) in zip((9, 10, 11), ((0, 5), (4, 9), (8, 10)))
        ]
        with self.assertRaisesRegex(ValueError, "Inconsistent clock anchors"):
            self.review(doc)

    def test_wrong_reference_or_conflicting_same_clock_id_is_rejected(self):
        doc = trace()
        doc["clock_mappings"]["ground"]["reference_clock_id"] = "another-reference"
        with self.assertRaisesRegex(ValueError, "reference clock"):
            self.review(doc)
        doc = trace()
        doc["clock_mappings"]["ground"]["source_clock_id"] = doc["clock_mappings"]["attitude"]["source_clock_id"]
        with self.assertRaisesRegex(ValueError, "Conflicting clock mappings"):
            self.review(doc)

    def test_drift_is_source_rate_and_slow_source_age_is_not_understated(self):
        doc = trace()
        doc["frames"] = doc["frames"][:1]
        doc["calibration"].update(max_scan_age_s=.24, max_sync_skew_s=.10)
        timing = doc["frames"][0]["timing"]
        timing.update(received_ns=1_650_000_000, replay_ns=1_745_000_000)
        for name, mapping in doc["clock_mappings"].items():
            mapping.update(max_drift_ppm=100_000, anchors=[
                {"tick_ns": 0, "reference_min_ns": 800_000_000, "reference_max_ns": 1_200_000_000},
                {"tick_ns": 900_000_000, "reference_min_ns": 2*N, "reference_max_ns": 2*N},
            ])
            timing[name].update(tick_ns=450_000_000, uncertainty_ns=0)
        # The admissible source clock progresses 0.9 seconds in one reference
        # second; its legal oldest capture could be 1.500s, aged 245ms.
        row = self.review(doc)["review"]["records"][0]
        self.assertEqual(row["mapped_times_ns"]["capture"][0], 1_500_000_000)
        self.assertEqual(row["terrain"]["reason"], "stale_or_unsynchronized")

    def test_nanosecond_rounding_cannot_accumulate_into_false_synchronization(self):
        doc = trace()
        doc["clock_mappings"]["capture"].update(max_drift_ppm=1, anchors=[
            {"tick_ns": k, "reference_min_ns": 2*k, "reference_max_ns": 2*k} for k in range(64)
        ])
        with self.assertRaisesRegex(ValueError, "Inconsistent clock anchors"):
            self.review(doc)

    def test_archive_with_flags_but_no_raw_clock_evidence_is_not_field_support(self):
        doc = terrain_document()
        doc["evidence_kind"] = "field"
        result = self.review(doc)
        self.assertEqual(result["review"]["totals"], {"supported": 0, "hazard": 0, "unknown": 3})
        self.assertTrue(all(r["terrain"]["reason"] == "raw_clock_evidence_required"
                            for r in result["review"]["records"]))

    def test_raw_timing_cannot_be_overridden_by_pre_mapped_timestamps(self):
        doc = trace()
        doc["frames"][0]["scan"]["captured_at"] = 10.
        with self.assertRaisesRegex(ValueError, "sensor scan"):
            self.review(doc)

    def test_nominally_close_midpoints_do_not_hide_worst_case_skew(self):
        doc = trace()
        doc["frames"][0]["timing"]["motion"]["tick_ns"] += 24_500_000
        row = self.review(doc)["review"]["records"][0]
        self.assertEqual(row["terrain"]["reason"], "stale_or_unsynchronized")

    def test_same_reference_clock_requires_identity_mapping(self):
        doc = trace()
        mapped = doc["clock_mappings"]["command"]
        ref = mapped["reference_clock_id"]
        mapped.update(source_clock_id=ref, max_drift_ppm=0, anchors=[
            {"tick_ns": t*N, "reference_min_ns": t*N, "reference_max_ns": t*N}
            for t in (9,13)
        ])
        for t,frame in enumerate(doc["frames"], start=10):
            frame["timing"]["command"].update(clock_id=ref,tick_ns=t*N)
        self.assertEqual(self.review(doc)["review"]["totals"]["supported"], 1)
        mapped["anchors"][0]["reference_min_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "Identity"):
            self.review(doc)


if __name__ == "__main__":
    unittest.main()
