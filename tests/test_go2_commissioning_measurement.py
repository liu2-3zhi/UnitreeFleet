"""Numerical criteria are feature-specific and preregistered, never text verdicts."""
from copy import deepcopy
import unittest

from go2_commissioning_measurement import (
    METRICS, STOP_CASES, assess_measurements, synthetic_criteria, validate_criteria,
)


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.criteria = synthetic_criteria()

    def measures(self, case):
        return {k: {"value": d["limit"], "unit": d["unit"]}
                for k, d in self.criteria[case].items()}

    def test_complete_registry_and_stop_dependencies(self):
        cases = {"SITE-1", "SITE-2", "M1-1", "M1-2", "M2-1", "M2-2", "M2-3",
                 "M3-1", "M4-1", "M4-2", "M4-3", "M5-1", "M5-2"}
        self.assertEqual(set(METRICS), cases)
        self.assertEqual(STOP_CASES, {"M1-2", "M2-2", "M4-1", "M4-3", "M5-2"})
        self.assertEqual(validate_criteria(self.criteria), self.criteria)
        for case in sorted(cases):
            with self.subTest(case=case):
                out = assess_measurements(case, self.criteria, self.measures(case))
                self.assertEqual({r["metric"] for r in out}, set(METRICS[case]))
                self.assertTrue(out and all(r["passed"] is True for r in out))
                for r in out:
                    self.assertEqual(r["value"], r["limit"])
                    self.assertEqual(r["unit"], METRICS[case][r["metric"]][0])

    def test_exact_schema_no_optional_metrics_or_unregistered_threshold_direction(self):
        case = "M3-1"
        for corrupt in ("missing_case", "extra_case", "missing_metric", "extra_metric",
                        "direction", "unit", "text_pass", "limit_only"):
            with self.subTest(corrupt=corrupt):
                c = deepcopy(self.criteria)
                metric = next(iter(c[case]))
                entry = c[case][metric]
                if corrupt == "missing_case": del c[case]
                elif corrupt == "extra_case": c["another"] = {}
                elif corrupt == "missing_metric": del c[case][metric]
                elif corrupt == "extra_metric": c[case]["another"] = entry
                elif corrupt == "direction": entry["op"] = "min"
                elif corrupt == "unit": entry["unit"] = "mm"
                elif corrupt == "text_pass": entry["limit"] = "通过"
                else: del entry["unit"]
                with self.assertRaises(ValueError):
                    validate_criteria(c)

    def test_wrong_evidence_shape_or_unit_is_not_a_failed_numeric_measurement(self):
        for bad in (None, {"passed": True}, {}, {"value": 0, "unit": "s"},
                    {"value": 0, "unit": "count", "passed": True}):
            obs = self.measures("M3-1")
            obs["unexpected_motion_commands"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                assess_measurements("M3-1", self.criteria, obs)
        with self.assertRaises(ValueError):
            assess_measurements("unknown", self.criteria, {})
        obs = self.measures("M3-1")
        del obs["unexpected_motion_commands"]
        with self.assertRaises(ValueError):
            assess_measurements("M3-1", self.criteria, obs)

    def test_preview_motion_and_unverified_fallbacks_are_hard_zero_even_with_relaxed_criteria(self):
        for case, key in (("M3-1", "unexpected_motion_commands"),
                          ("M4-3", "unverified_channel_commands"),
                          ("M5-2", "automatic_restarts")):
            with self.subTest(case=case):
                obs = self.measures(case)
                obs[key]["value"] = 1
                records = assess_measurements(case, self.criteria, obs)
                self.assertEqual([r["metric"] for r in records if not r["passed"]], [key])
                c = deepcopy(self.criteria)
                c[case][key]["limit"] = 1
                with self.assertRaises(ValueError):
                    assess_measurements(case, c, obs)

    def test_distance_error_and_minimum_clearance_compare_in_opposite_directions(self):
        for case, key, limit, ok, bad in (
            ("M2-1", "max_holdout_error_m", .07, .04, .08),
            ("M5-1", "min_swept_clearance_m", .12, .15, .11),
        ):
            with self.subTest(case=case):
                self.criteria[case][key]["limit"] = limit
                obs = self.measures(case)
                for actual, accepted in ((ok, True), (bad, False), (limit, True)):
                    obs[key]["value"] = actual
                    row = next(r for r in assess_measurements(case, self.criteria, obs)
                               if r["metric"] == key)
                    self.assertIs(row["passed"], accepted)

    def test_counts_and_flag_require_integers_numbers_require_nonnegative_finite_values(self):
        for case, key, values in (
            ("M3-1", "unexpected_motion_commands", (True, 0., -1, "0")),
            ("M2-1", "archive_digest_equal", (True, 1., 2, -1, "1")),
            ("M2-1", "max_holdout_error_m", (False, -.1, float("nan"), float("inf"), 10**500)),
        ):
            for value in values:
                with self.subTest(case=case, key=key, value=value):
                    c = deepcopy(self.criteria)
                    c[case][key]["limit"] = value
                    with self.assertRaises(ValueError):
                        validate_criteria(c)
                    obs = self.measures(case)
                    obs[key]["value"] = value
                    with self.assertRaises(ValueError):
                        assess_measurements(case, self.criteria, obs)

    def test_no_zero_safety_margin_or_vacuous_positive_coverage_criterion(self):
        for case, key in (("M5-1", "min_swept_clearance_m"),
                          ("M4-3", "obstacle_interventions"),
                          ("M2-1", "archive_digest_equal")):
            with self.subTest(case=case, key=key):
                c = deepcopy(self.criteria)
                c[case][key]["limit"] = 0
                with self.assertRaises(ValueError):
                    validate_criteria(c)
                obs = self.measures(case)
                obs[key]["value"] = 0
                self.assertFalse(next(r for r in assess_measurements(case, self.criteria, obs)
                                      if r["metric"] == key)["passed"])

    def test_synthetic_threshold_objects_are_not_shared_state(self):
        self.criteria["M3-1"]["unexpected_motion_commands"]["limit"] = 100
        self.assertEqual(synthetic_criteria()["M3-1"]["unexpected_motion_commands"]["limit"], 0)
