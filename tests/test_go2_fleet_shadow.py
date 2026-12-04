"""Joint replay acceptance over local simulated records; no hardware or transport."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from go2_site_replay import review_file


_GOOD = "fleet.good.simulated.json"
_WRONG_BOOT = "fleet.wrong-boot.simulated.json"


class FleetShadowReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = Path(cls.tmp.name)/"evidence"
        result = subprocess.run([sys.executable,"-m","examples.make_go2_fleet_shadow_fixture",str(cls.path)],
                                capture_output=True, check=False)
        if result.returncode:
            raise AssertionError(result.stderr.decode())

    def manifest(self, name=_GOOD):
        return json.loads((self.path/name).read_bytes())

    def report(self, doc=None, name=_GOOD):
        if doc is not None:
            with tempfile.NamedTemporaryFile("w",dir=self.path,suffix=".json",delete=False) as f:
                json.dump(doc,f,allow_nan=False)
            input_file = Path(f.name)
            self.addCleanup(input_file.unlink)
        else:
            input_file = self.path/name
        output = review_file(input_file)
        self.assertIs(output["motion_authorized"],False)
        self.assertIs(output["source_authenticity_verified"],False)
        result = output["review"]
        self.assertEqual(result["transport_calls"],0)
        self.assertEqual(result["physical_stop"],"unconfirmed")
        return result

    def assert_zero(self, events):
        self.assertTrue(events)
        for tick in events:
            self.assertNotEqual(tick["phase"],"running")
            self.assertEqual(set(tick["shadow_intents"]),{"A","B"})
            self.assertTrue(all(list(cmd)==[0.,0.,0.] for cmd in tick["shadow_intents"].values()))

    def test_map_localization_and_raw_sensors_reach_tracking_with_two_robots(self):
        r = self.report()
        start = r["ticks"][0]
        self.assertEqual((start["phase"],start["reason"]),("running","tracking"))
        self.assertTrue(all(any(t for t in command) for command in start["shadow_intents"].values()))
        self.assertIsNone(r["halted_at_ns"])
        self.assertEqual(set(r["paths"]),{"A","B"})
        self.assertEqual(set(r["start_poses"]),{"A","B"})
        for row in start["observations"].values():
            self.assertIsNone(row["reason"])
            self.assertIsNotNone(row["records"]["avoidance"]["id"])
            self.assertIn("capture",row["ground_bounds_ns"])
        for name, digest in r["artifact_sha256"].items():
            self.assertEqual(hashlib.sha256((self.path/name).read_bytes()).hexdigest(),digest)

    def test_wrong_boot_on_one_member_halts_both_and_cannot_resume(self):
        r = self.report(name=_WRONG_BOOT)
        good, halt, *after = r["ticks"]
        self.assertEqual(good["reason"],"tracking")
        self.assertEqual((halt["phase"],halt["robot"]),("stop_requested","B"))
        self.assertIsNotNone(halt["observations"]["B"]["reason"])
        self.assertIsNone(after[0]["observations"]["B"]["reason"])  # later valid but disarmed
        self.assert_zero([halt,*after])
        self.assertEqual(r["halted_at_ns"],halt["now_ns"])
        self.assertTrue(all(x["physical_stop"]=="unconfirmed" for x in r["stop_evidence"].values()))
        self.assertTrue(any(x["measurement_result"]=="stable_in_recording" for x in r["stop_evidence"].values()))

    def test_missing_channel_proof_and_stale_feedback_remain_group_vetoes(self):
        for path, modify in (
            ("missing-channel",lambda tick: tick["members"]["B"].update(channel=None)),
            ("stale-feedback",lambda tick: tick["members"]["B"]["feedback"]["sample_clock"].update(
                uncertainty_ns=500_000_000)),
        ):
            with self.subTest(fault=path):
                doc = self.manifest()
                modify(doc["ticks"][1])
                r = self.report(doc)
                self.assertEqual(r["ticks"][1]["robot"],"B")
                self.assertIsNotNone(r["ticks"][1]["observations"]["B"]["reason"])
                self.assert_zero(r["ticks"][1:])

    def test_unchanged_sample_or_reused_id_does_not_renew_a_pose(self):
        for keep_id_only, reason in ((False,"feedback_not_advanced"),
                                     (True,"evidence_id_reused_for_different_record")):
            with self.subTest(keep_id_only=keep_id_only):
                doc = self.manifest()
                source = doc["ticks"][0]["members"]["B"]["feedback"]
                if keep_id_only:
                    doc["ticks"][1]["members"]["B"]["feedback"]["id"] = source["id"]
                else:
                    doc["ticks"][1]["members"]["B"]["feedback"] = copy.deepcopy(source)
                r = self.report(doc)
                self.assertEqual(r["ticks"][1]["reason"],reason)
                self.assert_zero(r["ticks"][1:])

    def test_stop_stability_requires_exact_recorded_request_id(self):
        doc = self.manifest(_WRONG_BOOT)
        for mem in doc["members"].values():
            if mem["stop"] is not None:
                mem["stop_request_id"] = "not-this-stop"
        r = self.report(doc)
        self.assertTrue(all(s["measurement_result"]=="unconfirmed" for s in r["stop_evidence"].values()))
        self.assert_zero(r["ticks"][1:])

    def test_raw_input_hash_and_local_path_cannot_be_circumvented(self):
        for change in ({"sha256":"a"*64},{"path":"../foreign.go2map"}):
            with self.subTest(change=change):
                doc = self.manifest()
                doc["map"].update(change)
                with self.assertRaisesRegex(ValueError, "artifact|SHA-256"):
                    self.report(doc)
        doc = self.manifest()
        doc["evidence_kind"] = "field"
        with self.assertRaisesRegex(ValueError,"simulated"):
            self.report(doc)

    def test_ground_clock_error_and_fixed_map_fix_expiry_are_not_skipped(self):
        doc = self.manifest()
        doc["localization"]["valid_until_ns"] = doc["ticks"][0]["now_ns"]+1
        r = self.report(doc)
        self.assertEqual(r["ticks"][1]["reason"],"map_fix_expired")
        self.assert_zero(r["ticks"][1:])

        doc = self.manifest()
        ref = doc["members"]["B"]["terrain"]
        fixture = json.loads((self.path/ref["path"]).read_bytes())
        fixture["frames"][1]["timing"]["capture"]["clock_id"] = "wrong-raw-lidar-boot"
        ref["path"] = "terrain-clock-negative-test.json"
        file = self.path/ref["path"]
        payload = json.dumps(fixture).encode("utf-8")
        file.write_bytes(payload)
        self.addCleanup(file.unlink)
        ref["sha256"] = hashlib.sha256(payload).hexdigest()
        r = self.report(doc)
        self.assertEqual(r["ticks"][1]["robot"],"B")
        self.assertEqual(r["ticks"][1]["reason"],"clock_domain_mismatch")
        self.assert_zero(r["ticks"][1:])

    def test_same_device_boot_cannot_claim_inconsistent_sync_across_artifacts(self):
        doc = self.manifest()
        member = doc["members"]["B"]
        terrain = json.loads((self.path/member["terrain"]["path"]).read_bytes())
        other = terrain["clock_mappings"]["capture"]["source_clock_id"]
        # Both mappings are self-consistent within their own files. Merely
        # claiming the same source boot cannot make both anchor sets true.
        member["clocks"]["feedback"]["source_clock_id"] = other
        for tick in doc["ticks"]:
            tick["members"]["B"]["feedback"]["sample_clock"]["clock_id"] = other
        with self.assertRaisesRegex(ValueError,"Conflicting clock"):
            self.report(doc)

    def test_stop_artifact_disagrees_with_fresh_fleet_pose(self):
        doc = self.manifest(_WRONG_BOOT)
        doc["ticks"][3]["members"]["B"]["feedback"]["odom_pose"][0] += .65
        r = self.report(doc)
        self.assertEqual(r["stop_evidence"]["A"]["measurement_result"],"stable_in_recording")
        self.assertEqual(r["stop_evidence"]["B"]["measurement_result"],"unconfirmed")
        self.assertEqual(r["stop_evidence"]["B"]["reason"],"contradicted_by_fleet_feedback")
        self.assertTrue(r["stop_evidence"]["B"]["conflicting_feedback_ids"])
        self.assert_zero(r["ticks"][1:])

    def test_shadow_arrival_uses_guaranteed_stop_window_not_two_earliest_times(self):
        doc = self.manifest()
        planned = self.report()
        doc["goal"] = planned["start_poses"]["A"][:2]
        first, last = (planned["ticks"][i]["observations"] for i in (1,-1))
        end_lower = min(r["pose_twist_bounds_ns"][0] for r in last.values())
        guaranteed = end_lower-max(r["pose_twist_bounds_ns"][1] for r in first.values())
        optimistic = end_lower-max(r["pose_twist_bounds_ns"][0] for r in first.values())
        self.assertGreater(optimistic,guaranteed)
        doc["limits"]["dwell"] = (guaranteed+optimistic)/2e9
        review = self.report(doc)
        self.assertEqual(review["ticks"][0]["reason"],"goal_reached_stop_requested")
        self.assertEqual(review["ticks"][-1]["phase"],"stop_requested")
        self.assert_zero(review["ticks"])
        # A lower dwell inside the guaranteed window can finish the *shadow*
        # run, but does not authorize movement or confirm physical stop.
        doc["limits"]["dwell"] = guaranteed/1e9
        self.assertEqual(self.report(doc)["ticks"][-1]["phase"],"arrived")
