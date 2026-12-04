"""Synthetic timing/telemetry fixtures. No device or transport imports."""
import copy
import json
import math
import unittest

from go2_fleet_evidence import FeedbackEvidence


NS = 1_000_000_000
BASE = 1_720_000_000_000_000_007
BIND = {"robot_id":"role-A", "connection_epoch":3, "odom_session":"odom:7", "clock_id":"review:boot1"}
POSITIVES = {
    "feedback": {"odom_pose":[1.5, -.25, .3, .1]},
    "avoidance": {"operation":"GET", "status_code":0, "requested":True, "actual":True},
    "obstacle": {"zone":"braking_sweep", "result":"clear"},
    "channel": {"channel_id":"Go2-test", "trial_id":"trial-5", "watchdog":"observed",
                "drive":"obstacle_intervened", "speed_envelope":"measured"},
}


def mapping(role, *, origin=BASE):
    return dict(source_clock_id=role+":boot", reference_clock_id=BIND["clock_id"],
                max_drift_ppm=0, anchors=[
                    dict(tick_ns=t, reference_min_ns=origin+t, reference_max_ns=origin+t)
                    for t in (0, 3*NS)])


def fixtures():
    clocks = {role: mapping(role) for role in POSITIVES}
    group = {"binding": dict(BIND)}
    for role, fields in POSITIVES.items():
        group[role] = dict(id=role+"-packet", received_ns=BASE+NS+10,
                           sample_clock={"clock_id":role+":boot", "tick_ns":NS, "uncertainty_ns":10}, **fields)
    return clocks, group


class FleetEvidenceTests(unittest.TestCase):
    def setUp(self):
        clocks, self.raw = fixtures()
        self.evidence = FeedbackEvidence(BIND, clocks, "Go2-test")
        self.now = BASE+NS+90

    def at(self, raw=None, **changes):
        args = dict(base_ns=BASE, max_age_ns=100)
        args.update(changes)
        return self.evidence.at(self.raw if raw is None else raw, self.now, **args)

    def unknown(self, r):
        self.assertIsInstance(r.reason, str)
        self.assertIsNone(r.pose)
        self.assertIsNone(r.stamp_bounds)
        self.assertIsNot(r.obstacle_clear, True)
        self.assertIsNot(r.avoidance.actual, True)
        self.assertFalse(r.drive_channel_verified or r.speed_envelope_verified or r.watchdog_verified)

    def test_four_typed_current_named_records_and_both_conservative_bounds(self):
        r = self.at()
        self.assertIsNone(r.reason)
        self.assertEqual(r.pose, (1.5, -.25, .3, .1))
        self.assertEqual(r.stamp_bounds, (BASE+NS-10, BASE+NS+10))
        self.assertEqual(r.avoidance.status, "verified")
        self.assertIs(r.avoidance.actual, True)
        self.assertIs(r.avoidance.requested, True)
        self.assertEqual(r.avoidance.connection_epoch, 3)
        self.assertEqual(r.avoidance.read_at, (NS-10)/NS)
        self.assertTrue(r.obstacle_clear and r.watchdog_verified and r.drive_channel_verified and r.speed_envelope_verified)
        self.assertEqual(set(r.records), set(POSITIVES))
        for role, audit in r.records.items():
            self.assertEqual(audit["id"], self.raw[role]["id"])
            self.assertEqual(tuple(audit["bounds_ns"]), r.stamp_bounds)
            self.assertEqual(audit["sample_clock"], self.raw[role]["sample_clock"])
        json.dumps(r.records, allow_nan=False)

    def test_no_receipt_or_midpoint_fallback_even_one_ns(self):
        for role in POSITIVES:
            for failure in ("stale","late_receive","future_capture","outside","wrong_clock","missing_clock"):
                raw = copy.deepcopy(self.raw); row=raw[role]
                if failure == "stale": row["sample_clock"]["uncertainty_ns"] += 1; row["received_ns"] += 1
                if failure == "late_receive": row["received_ns"] = self.now+1
                if failure == "future_capture": row["received_ns"] -= 1
                if failure == "outside": row["sample_clock"]["tick_ns"] = 3*NS+100
                if failure == "wrong_clock": row["sample_clock"]["clock_id"] += "-old"
                if failure == "missing_clock": row["sample_clock"] = None
                with self.subTest(role=role, failure=failure):
                    r=self.at(raw)
                    self.unknown(r)
                    self.assertTrue(r.records[role]["reason"])

    def test_null_role_unlisted_values_and_binding_mismatch_are_not_clear(self):
        for role in POSITIVES:
            for missing in (False, True):
                raw = copy.deepcopy(self.raw)
                if missing: del raw[role]
                else: raw[role] = None
                with self.subTest(role=role, missing=missing): self.unknown(self.at(raw))
        for key, val in (("robot_id","other"),("connection_epoch",True),
                         ("odom_session","reboot"),("clock_id","wall")):
            raw = copy.deepcopy(self.raw); raw["binding"][key] = val
            with self.subTest(key=key): self.unknown(self.at(raw))

    def test_reset_start_and_ack_cannot_masquerade_as_feedback_or_hardware_witness(self):
        for role, key, val in (("avoidance","operation","SET"),("avoidance","status_code", False),
                              ("avoidance","actual",1),("channel","watchdog",True),
                              ("channel","drive",True),("channel","trial_id",""),
                              ("channel","channel_id","another-channel"),
                              ("obstacle","zone","front_camera"),("obstacle","result",True),
                              ("feedback","odom_pose",[0., 0., 0., math.nan]),
                              ("feedback","odom_pose",[0., 0., 0., 10**400])):
            raw=copy.deepcopy(self.raw); raw[role][key]=val
            with self.subTest(role=role,key=key, val=str(val)[:18]):
                self.unknown(self.at(raw))

    def test_negative_measured_states_are_available_to_navigation_not_elevated(self):
        for obstacle, expected in (("blocked",False),("unknown",None)):
            raw=copy.deepcopy(self.raw); raw["obstacle"]["result"]=obstacle
            raw["avoidance"]["actual"]=False
            raw["channel"].update(drive="not_tested", watchdog="unknown", speed_envelope="failed")
            r=self.at(raw)
            self.assertIsNone(r.reason)
            self.assertIs(r.obstacle_clear,expected)
            self.assertFalse(r.avoidance.actual)
            self.assertNotEqual(r.avoidance.status, "verified")
            self.assertFalse(r.watchdog_verified or r.drive_channel_verified or r.speed_envelope_verified)
        raw=copy.deepcopy(self.raw); raw["avoidance"]["status_code"]=17
        self.assertIsNot(self.at(raw).avoidance.actual, True)

    def test_conflicting_or_nonexact_boot_clock_binding_cannot_be_constructed(self):
        for changed in ("conflict","foreign_ref","boolean_epoch"):
            clocks, _ = fixtures(); identity = dict(BIND)
            if changed=="conflict":
                clocks["obstacle"]=mapping("feedback",origin=BASE+1)
            if changed=="foreign_ref": clocks["feedback"]["reference_clock_id"]="wall"
            if changed=="boolean_epoch": identity["connection_epoch"]=True
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                FeedbackEvidence(identity,clocks,"Go2-test")

    def test_clock_range_has_no_float_or_boolean_permission_and_no_receipt_renewal(self):
        for key, val in (("received_ns", True),("received_ns", float(BASE+NS))):
            raw=copy.deepcopy(self.raw); raw["channel"][key]=val
            self.unknown(self.at(raw))
        self.unknown(self.evidence.at(self.raw, self.now+1, max_age_ns=100, base_ns=BASE))
        self.unknown(self.at(base_ns=BASE+NS))

    def test_switch_uses_its_own_clock_interval_and_snapshots_are_detached(self):
        row = self.raw["avoidance"]
        row["sample_clock"].update(tick_ns=NS-20, uncertainty_ns=12)
        r = self.at(max_age_ns=130)
        self.assertIsNone(r.reason)
        self.assertEqual(r.stamp_bounds, (BASE+NS-10, BASE+NS+10))
        self.assertEqual(r.avoidance.read_at, (NS-32)/NS)
        self.assertEqual(tuple(r.records["avoidance"]["bounds_ns"]), (BASE+NS-32, BASE+NS-8))
        row["sample_clock"]["tick_ns"] = 22
        self.assertEqual(r.records["avoidance"]["sample_clock"]["tick_ns"], NS-20)

    def test_identical_shared_boot_mapping_is_valid_but_stamps_remain_role_specific(self):
        clocks, raw = fixtures()
        identity = {**BIND, "connection_epoch":1}
        raw["binding"] = dict(identity)
        clocks["channel"] = copy.deepcopy(clocks["obstacle"])
        raw["channel"]["sample_clock"]["clock_id"] = clocks["obstacle"]["source_clock_id"]
        codec = FeedbackEvidence(identity, clocks, "Go2-test")
        self.assertIsNone(codec.at(raw, self.now, max_age_ns=100,base_ns=BASE).reason)
        raw["binding"]["connection_epoch"] = True  # True == 1 in Python, never in this schema.
        self.unknown(codec.at(raw, self.now, max_age_ns=100,base_ns=BASE))
