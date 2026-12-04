"""Explicit custody/scope tests for local-only commissioning pre-review."""
from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from go2_site_replay import load_fleet_archive, review_dispatch_lab, review_file


class CommissioningPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from examples.make_go2_commissioning_fixture import make_fixture
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)/"packet"
        make_fixture(cls.folder)

    def source(self, name="complete"):
        return self.folder/f"commissioning.{name}.simulated.json"

    def packet(self, name="complete"):
        return json.loads(self.source(name).read_bytes())

    def write(self, doc, suffix=".json"):
        with tempfile.NamedTemporaryFile("w+b",dir=self.folder,prefix="test-",suffix=suffix,delete=False) as stream:
            raw = json.dumps(doc,ensure_ascii=False,allow_nan=False).encode()
            stream.write(raw)
        path = Path(stream.name)
        self.addCleanup(path.unlink,missing_ok=True)
        return {"path":path.name,"sha256":sha256(raw).hexdigest()}

    def load(self, ref):
        return json.loads((self.folder/ref["path"]).read_bytes())

    def check(self, packet, case="M4-3", robot="B", channel="precision"):
        rows=[r for r in packet["submissions"] if (r["case"],r["robot_id"],r["channel"])==(case,robot,channel)]
        self.assertEqual(len(rows),1)
        return rows[0]

    def review(self, packet=None, name="complete"):
        file = self.source(name) if packet is None else self.folder/self.write(packet)["path"]
        r = review_file(file)
        self.assertEqual(r["mode"],"offline_commissioning_audit")
        self.assertIs(r["motion_authorized"],False)
        self.assertIs(r["source_authenticity_verified"],False)
        value = r["review"]
        self.assertEqual(value["field_result"],"not_verified")
        self.assertIs(value["human_signoff_verified"],False)
        for stage in value["stages"].values():
            self.assertIs(stage["signed"],False)
        return value

    def test_full_example_checks_every_stage_and_both_robots_without_signoff(self):
        report = self.review()
        self.assertTrue(report["coverage_complete"])
        self.assertEqual(set(report["stages"]),{"SITE","M1","M2","M3","M4","M5"})
        self.assertTrue(all(x["required"]>0 for x in report["stages"].values()))
        self.assertEqual(report["counts"],{"simulated_covered":len(report["checks"])})
        self.assertEqual({r["robot_id"] for r in report["checks"] if r["case"]=="M5-2"},{"A","B"})
        for r in report["checks"]:
            if r["stop"]:
                self.assertFalse(r["stop"]["physical_stop_verified"])
                self.assertEqual(r["stop"]["measurement_result"],"stable_in_recording")

    def test_missing_member_channel_direction_cannot_be_filled_by_good_peer(self):
        r=self.review(name="incomplete")
        self.assertFalse(r["coverage_complete"])
        missing=[c for c in r["checks"] if c["status"]=="missing"]
        self.assertTrue(any(c["robot_id"]=="B" and c["channel"]=="precision" for c in missing))
        self.assertTrue(any(c["robot_id"]=="B" and c["direction"]=="forward" for c in missing))
        self.assertTrue(all(c["robot_id"]=="B" for c in missing))

    def test_wrong_scope_fixture_is_rejected_despite_valid_file_fingerprint(self):
        r=self.review(name="wrong-scope")
        self.assertFalse(r["coverage_complete"])
        self.assertTrue(any(c["status"]=="rejected" and c["reason"]=="observation_scope_mismatch"
                            for c in r["checks"]))

    def test_three_independent_binding_mismatches_are_rejected(self):
        for kind in ("map","firmware","service","boolean_epoch"):
            with self.subTest(bound_object=kind):
                packet=self.packet()
                item=self.check(packet)
                obs=self.load(item["artifact"])
                if kind=="map":
                    obs["binding"]["map_key"][1]+=1
                if kind=="firmware":
                    obs["binding"]["robot"]["firmware"]="other-board-build"
                if kind=="service":
                    obs["binding"]["service"]="other-channel"
                if kind=="boolean_epoch":
                    epoch=obs["binding"]["robot"]["connection_epoch"]
                    obs["binding"]["robot"]["connection_epoch"]=True if epoch==1 else float(epoch)
                item["artifact"]=self.write(obs)
                r=self.review(packet)
                self.assertIn("scope_binding_mismatch",
                              [v["reason"] for v in r["checks"] if v["status"]=="rejected"])

    def test_changed_protocol_bytes_do_not_regrade_old_records(self):
        packet=self.packet()
        packet["protocol"]=self.write(self.load(packet["protocol"]))
        r=self.review(packet)
        self.assertFalse(r["coverage_complete"])
        self.assertTrue(all(x["reason"]=="observation_protocol_mismatch" for x in r["checks"]))

    def test_ack_and_watchdog_alone_cannot_fill_independent_stop(self):
        packet=self.packet()
        item=self.check(packet)
        obs=self.load(item["artifact"]); raw=self.load(obs["source"]["artifact"])
        raw["events"]=[event for event in raw["events"] if event["type"]!="observation"]
        obs["source"]["artifact"]=self.write(raw); item["artifact"]=self.write(obs)
        r=self.review(packet)
        self.assertIn("independent_stop_not_observed",[x["reason"] for x in r["checks"]])

    def test_passing_field_shaped_row_remains_pending_and_mislabeled_simulation_is_rejected(self):
        for relabel_raw in (False,True):
            with self.subTest(field_shaped_fixture=relabel_raw):
                packet=self.packet()
                item=self.check(packet)
                obs=self.load(item["artifact"]); raw=self.load(obs["source"]["artifact"])
                packet["evidence_level"]=obs["evidence_level"]="field_declared"
                obs["source"]["kind"]="external_measurement"
                if relabel_raw:
                    raw["config"]["evidence_kind"]="field"
                    obs["source"]["artifact"]=self.write(raw)
                item["artifact"]=self.write(obs)
                packet["submissions"]=[item]
                r=self.review(packet)
                target=next(x for x in r["checks"] if x["case"]=="M4-3"
                            and x["robot_id"]=="B" and x["channel"]=="precision")
                if relabel_raw:
                    self.assertEqual(target["status"],"awaiting_human_review")
                    self.assertFalse(target["stop"]["physical_stop_verified"])
                else:
                    self.assertEqual(target["reason"],"raw_stop_level_mismatch")

    def test_duplicate_requirements_and_out_of_scope_submissions_do_not_upgrade_coverage(self):
        packet=self.packet()
        item=copy.deepcopy(self.check(packet))
        packet["submissions"].append(item)
        outside=dict(item,channel="unlisted-channel")
        packet["submissions"].append(outside)
        r=self.review(packet)
        self.assertFalse(r["coverage_complete"])
        self.assertEqual(r["out_of_scope_submissions"][0]["channel"],"unlisted-channel")
        self.assertIn("multiple_submissions_for_one_requirement",[x["reason"] for x in r["checks"]])

    def test_same_clock_trial_cannot_be_reused_as_two_independent_stop_requirements(self):
        packet=self.packet()
        first=self.check(packet,"M4-1","B","navigation")
        second=self.check(packet)
        a=self.load(first["artifact"]); b=self.load(second["artifact"])
        b["source"]=a["source"]; b["stop_request"]=a["stop_request"]
        second["artifact"]=self.write(b)
        r=self.review(packet)
        self.assertEqual(sum(x["reason"]=="stop_trial_reused" for x in r["checks"]),2)
        self.assertFalse(r["coverage_complete"])

    def test_relabeling_request_metadata_does_not_make_a_new_stop_occurrence(self):
        for shift, reason in ((0,"stop_trial_reused"),(1,"stop_native_samples_reused")):
            with self.subTest(request_shift_ns=shift):
                packet=self.packet()
                first=self.check(packet,"M4-1","B","navigation")
                second=self.check(packet)
                a=self.load(first["artifact"]); b=self.load(second["artifact"])
                raw=self.load(a["source"]["artifact"])
                alias="renamed-request"
                for row in raw["events"]:
                    if row.get("request_id")==a["stop_request"]["id"]:
                        row["request_id"]=alias
                        row["received_ns"]+=shift
                raw["events"].sort(key=lambda row:row["received_ns"])
                b["source"]["artifact"]=self.write(raw)
                b["stop_request"]=dict(a["stop_request"],id=alias,at_ns=a["stop_request"]["at_ns"]+shift)
                second["artifact"]=self.write(b)
                r=self.review(packet)
                self.assertEqual(sum(x["reason"]==reason for x in r["checks"]),2)

    def test_recorded_safety_failure_is_not_green_with_a_correct_hash(self):
        packet=self.packet()
        item=self.check(packet,"M3-1",None,None)
        obs=self.load(item["artifact"]); raw=self.load(obs["source"]["artifact"])
        metric="unexpected_motion_commands"
        obs["measurements"][metric]["value"]=1
        raw["synthetic_readings"][metric]["value"]=1
        obs["source"]["artifact"]=self.write(raw)
        item["artifact"]=self.write(obs)
        r=self.review(packet)
        row=next(x for x in r["checks"] if x["case"]=="M3-1")
        self.assertEqual(row["status"],"recorded_failure")
        self.assertFalse(r["coverage_complete"])

    def test_raw_stop_cannot_be_regraded_with_laxity_or_underreported_distance(self):
        for change, reason in (("lax_limits","raw_stop_rules_not_met"),
                               ("excess_distance","raw_stop_outside_locked_limit")):
            with self.subTest(change=change):
                packet=self.packet()
                item=self.check(packet,"M1-2","A","manual")
                obs=self.load(item["artifact"])
                raw=self.load(obs["source"]["artifact"])
                if change=="lax_limits":
                    raw["config"]["linear_stop_mps"]=0.9
                else:
                    readings=[e for e in raw["events"] if e["type"]=="observation"]
                    for e in readings[2:]:
                        e["x_m"]=.17
                obs["source"]["artifact"]=self.write(raw)
                item["artifact"]=self.write(obs)
                audited=self.review(packet)
                row=next(r for r in audited["checks"] if r["case"]=="M1-2" and r["robot_id"]=="A")
                self.assertEqual(row["reason"],reason)
                self.assertFalse(audited["coverage_complete"])

    def test_two_unrelated_robot_stop_trials_are_not_a_fleet_fault_trial(self):
        packet=self.packet()
        item=self.check(packet,"M5-2","B","formation")
        obs=self.load(item["artifact"]); raw=self.load(obs["source"]["artifact"])
        label="separate-device-fault"
        for event in raw["events"]:
            if event.get("request_id")==obs["stop_request"]["id"]:
                event["request_id"]=label
        obs["stop_request"]["id"]=label
        obs["source"]["artifact"]=self.write(raw); item["artifact"]=self.write(obs)
        r=self.review(packet)
        self.assertFalse(r["coverage_complete"])
        self.assertEqual(r["fleet_stop_group"]["status"],"different_declared_episodes")
        self.assertEqual(sum(x["reason"]=="fleet_stop_episode_mismatch" for x in r["checks"]),2)

    def test_renaming_a_synthetic_record_does_not_make_it_field_evidence(self):
        packet=self.packet()
        item=self.check(packet,"M3-1",None,None)
        obs=self.load(item["artifact"])
        source=obs["source"]["artifact"]
        raw=(self.folder/source["path"]).read_bytes()
        alias_path=self.folder/"renamed-synthetic-source.txt"
        alias_path.write_bytes(raw)
        self.addCleanup(alias_path.unlink,missing_ok=True)
        packet["evidence_level"]=obs["evidence_level"]="field_declared"
        obs["source"]["kind"]="external_measurement"
        obs["source"]["artifact"]=dict(source,path=alias_path.name)
        item["artifact"]=self.write(obs)
        packet["submissions"]=[item]
        value=self.review(packet)
        r=next(c for c in value["checks"] if c["case"]=="M3-1")
        self.assertEqual(r["reason"],"synthetic_raw_used_as_field")

    def test_repeated_disconnect_reports_do_not_reset_the_loss_timer(self):
        packet=self.packet()
        item=self.check(packet,"M1-2","A","manual")
        obs=self.load(item["artifact"]); raw=self.load(obs["source"]["artifact"])
        at=obs["stop_request"]["at_ns"]
        first=next(ev for ev in raw["events"] if ev["type"]=="connection" and ev["connected"])
        first["received_ns"]=at-700_000_000
        raw["events"].append(dict(first,connected=False,received_ns=at-600_000_000))
        raw["events"].sort(key=lambda ev:ev["received_ns"])
        obs["source"]["artifact"]=self.write(raw); item["artifact"]=self.write(obs)
        r=self.review(packet)
        row=next(x for x in r["checks"] if x["case"]=="M1-2" and x["robot_id"]=="A")
        self.assertEqual(row["reason"],"raw_stop_outside_locked_limit")
        delay=next(x for x in row["stop"]["derived_checks"] if x["metric"]=="max_disconnect_to_stop_s")
        self.assertGreater(delay["value"],.6)

    def test_packet_is_not_an_operator_display_or_navigation_dispatch_input(self):
        for reader in (review_dispatch_lab,load_fleet_archive):
            with self.subTest(reader=reader.__name__), self.assertRaisesRegex(ValueError,"fleet shadow"):
                reader(self.source())

    def test_declared_map_key_must_match_the_actual_verified_bundle(self):
        packet=self.packet()
        packet["scope"]["map_key"][1]+=1
        with self.assertRaisesRegex(ValueError,"map_identity_mismatch"):
            self.review(packet)


class CommissioningStopCrossChecks(unittest.TestCase):
    def test_manual_stop_without_link_loss_is_not_a_disconnect_trial(self):
        from examples.make_go2_site_fixture import stop_raw_clock_document
        from go2_commissioning import _stop_evidence

        doc=stop_raw_clock_document()
        config=doc["config"]
        robot_id=config["robot_id"]
        for event in doc["events"]:
            event["session_id"]="1:raw-odom"
        config["session_id"]="1:raw-odom"
        manual=next(e for e in doc["events"] if e["type"]=="stop_request" and e["reason"]=="manual")
        scope={"members":{robot_id:{"clock_id":config["clock_id"],"connection_epoch":1,
                                    "odom_session":"raw-odom"}}}
        request={"id":manual["request_id"],"at_ns":manual["received_ns"]}
        with self.assertRaisesRegex(ValueError,"disconnect_event_not_observed"):
            _stop_evidence(json.dumps(doc).encode(),request,scope,
                           {"robot_id":robot_id,"case":"M1-2"},"simulation")
