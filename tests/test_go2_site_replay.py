"""Offline review files do not grant a robot control authority."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class SiteReplayTests(unittest.TestCase):
    def write(self, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "trace.json"
        path.write_text(data, encoding="utf-8")
        return path

    def test_stop_document_keeps_hash_and_has_no_motion_permission(self):
        import go2_site_replay as replay
        doc = dict(schema="unitree.go2-stop-observations", version=1,
                   config={"evidence_kind":"simulation"}, events=[{"type":"stop_request"}])
        path = self.write(json.dumps(doc))
        with patch("go2_stop_observation.analyze_stop_observations", return_value={
            "motion_authorized": True, "trials": [{"physical_stop": "unconfirmed"}],
        }) as analyzer:
            result = replay.review_file(path)
        analyzer.assert_called_once_with(doc["config"],doc["events"])
        self.assertEqual(result["input_sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(result["mode"],"offline_site_evidence")
        self.assertIs(result["motion_authorized"],False)
        self.assertNotIn("motion_authorized",result["review"])
        self.assertEqual(result["evidence_kind"],"simulation")

    def test_strict_json_rejects_duplicate_nonfinite_and_version_bool(self):
        from go2_site_replay import review_file
        schemas = (
            '{"schema":"unitree.go2-stop-observations","version":1,"version":1,"config":{},"events":[]}',
            '{"schema":"unitree.go2-stop-observations","version":true,"config":{},"events":[]}',
            '{"schema":"unitree.go2-stop-observations","version":1,"config":{"x":NaN},"events":[]}',
            '{"schema":"unitree.go2-stop-observations","version":1,"config":{"x":1e900},"events":[]}',
            '{"schema":"unitree.go2-stop-observations","version":1,"config":{"x":10000000000000000000},"events":[]}',
        )
        for text in schemas:
            with self.subTest(text=text),self.assertRaises(ValueError):
                review_file(self.write(text))

    def test_invalid_document_cli_exits_without_emitting_authority(self):
        from go2_site_replay import main
        path = self.write('{"schema":"anything","version":1}')
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as exc:
                main([str(path)])
        self.assertEqual(exc.exception.code,2)
        self.assertEqual(out.getvalue(),"")
        self.assertIn("Unsupported observation schema",err.getvalue())

    def test_raw_terrain_replay_reports_supported_hazard_and_stale_separately(self):
        from examples.make_go2_site_fixture import terrain_document
        from go2_site_replay import review_file
        capture = terrain_document()
        original = self.write(json.dumps(capture))
        review = review_file(original)
        self.assertFalse(review["source_authenticity_verified"])
        self.assertFalse(review["motion_authorized"])
        self.assertEqual(review["review"]["totals"],{"supported":1,"hazard":1,"unknown":1})
        self.assertEqual(review["review"]["records"][1]["terrain"]["reason"], "drop")

        # The old scan is advanced on the replay clock but its actual capture
        # time has not changed; do not count it twice.
        record = dict(capture["frames"][0], replay_now=10.1)
        capture["frames"].insert(1,record)
        duplicate = review_file(self.write(json.dumps(capture)))
        self.assertEqual(duplicate["review"]["records"][1]["terrain"]["reason"], "capture_not_advanced")
        self.assertEqual(duplicate["review"]["totals"]["supported"],1)
