"""A saved map/session replay can verify software dispatch without opening a device."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import go2_site_replay
from examples.make_go2_fleet_shadow_fixture import make_fixture


class FleetDispatchReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = Path(cls.tmp.name)/"fixtures"
        make_fixture(cls.path)

    def case(self,name):
        return self.path/f"fleet.{name}.simulated.json"

    def lab(self,name):
        report = go2_site_replay.review_dispatch_lab(self.case(name))
        self.assertEqual(report["mode"],"offline_dispatch_lab")
        self.assertIs(report["motion_authorized"],False)
        self.assertIs(report["source_authenticity_verified"],False)
        self.assertEqual(report["review"]["transport_calls"],0)
        data = report["review"]["dispatch_lab"]
        self.assertEqual(data["hardware_gate"],"hard_disabled")
        self.assertEqual(data["device_rpc_calls"],0)
        self.assertEqual(data["physical_stop"],"unconfirmed")
        return report["review"], data

    def test_same_grounded_archive_motion_is_one_atomic_local_batch_and_closes_neutral(self):
        review,data = self.lab("good")
        batches = data["batches"]
        motion = [b for b in batches if b["kind"]=="motion"]
        zero = [b for b in batches if b["kind"]=="neutral"]
        self.assertEqual(len(motion),len(review["ticks"]))
        self.assertEqual(len(zero),1)
        for i,(batch,frame) in enumerate(zip(motion,review["ticks"])):
            self.assertEqual(batch["at_ns"],frame["now_ns"],i)
            self.assertEqual(batch["commands"],frame["shadow_intents"],i)
            self.assertEqual(set(batch["commands"]),{"A","B"})
        self.assertTrue(all(tuple(cmd)==(0,0,0) for cmd in zero[0]["commands"].values()))

    def test_wrong_boot_discards_later_valid_inputs_and_writes_terminal_local_zeros_only(self):
        review,data = self.lab("wrong-boot")
        batches=data["batches"]
        self.assertEqual([b["kind"] for b in batches],["motion","neutral"])
        self.assertEqual(batches[-1]["at_ns"],review["ticks"][1]["now_ns"])
        self.assertEqual(set(batches[-1]["commands"]),{"A","B"})
        self.assertTrue(all(tuple(v)==(0,0,0) for v in batches[-1]["commands"].values()))
        self.assertEqual(review["ticks"][1]["reason"],"feedback:clock_domain_mismatch")
        self.assertIsNone(review["ticks"][2]["observations"]["B"]["reason"])
        self.assertTrue(all(t["phase"]!="running" for t in review["ticks"][1:]))

    def test_normal_cli_api_and_desktop_loader_never_construct_the_dispatch_lab(self):
        with patch("go2_navigation_dispatch_lab.RecordedMotionTransport", side_effect=AssertionError("mock transport loaded by normal replay")):
            ordinary = go2_site_replay.review_file(self.case("good"))
            display, _ = go2_site_replay.load_fleet_archive(self.case("good"))
        self.assertEqual(ordinary,display)
        self.assertNotIn("dispatch_lab",ordinary["review"])

    def test_only_fleet_manifest_not_intermediate_report_can_be_rehearsed(self):
        saved=self.path/"rendered-report.json"
        saved.write_text(json.dumps(go2_site_replay.review_file(self.case("good"))),encoding="utf-8")
        self.addCleanup(saved.unlink,missing_ok=True)
        with self.assertRaisesRegex(ValueError,"fleet shadow manifest"):
            go2_site_replay.review_dispatch_lab(saved)

    def test_member_changes_after_retirement_selection_cannot_suppress_peers_zero(self):
        from motion_authority import MotionAuthority

        retire = MotionAuthority.retire_owned
        for change in ("disconnect","takeover"):
            with self.subTest(change=change):
                sampled = []
                def switch_after_select(auth, tickets, connection_for, owner, reason):
                    stopping=retire(auth,tickets,connection_for,owner,reason)
                    if "B" in stopping:
                        transport=connection_for.__self__
                        if change=="disconnect":
                            transport.disconnect("B")
                        else:
                            auth.transition("B",stopping["B"].connection,"manual","new owner")
                        sampled.append(auth)
                    return stopping
                with patch.object(MotionAuthority,"retire_owned",switch_after_select):
                    review,data=self.lab("wrong-boot")
                self.assertEqual(review["ticks"][1]["phase"],"stop_requested")
                self.assertEqual([b["kind"] for b in data["batches"]],["motion","neutral"])
                self.assertEqual(data["batches"][-1]["commands"],{"A":(0.,0.,0.)})
                owner="idle" if change=="disconnect" else "manual"
                self.assertEqual(sampled[0].status("B").owner,owner)
