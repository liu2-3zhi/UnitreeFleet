"""Validate actual portable artifacts, not just a list of expected files."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from go2_handoff_integrity import verify_archive, verify_directory
from go2_site_handoff import build_handoff

_REVISION = "d81f2a5a5f5e40c963c1605d33495718a19f35e3"


class HandoffBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.archive = cls.root/"handoff.zip"
        cls.meta = build_handoff(cls.archive,build_revision=_REVISION)

    def test_exported_payload_only_includes_allowlisted_offline_code_and_simulation(self):
        status=verify_archive(self.archive,expected_sha256=self.meta["sha256"])
        self.assertEqual(status["manifest"]["field_status"],"not_verified")
        self.assertFalse(status["manifest"]["human_signoff_verified"])
        self.assertFalse(status["manifest"]["motion_authorized"])
        with ZipFile(self.archive) as z:
            names=set(z.namelist())
            self.assertIn("source/go2_site_replay.py",names)
            self.assertIn("docs/field-record-template.md",names)
            self.assertIn("reproduce.py",names)
            self.assertNotIn("source/backend.py",names)
            self.assertFalse(any("testdata" in p or ".git" in p for p in names))
            self.assertFalse(any(p.endswith((".key",".pem",".aes",".env")) for p in names))
            fleet=json.loads(z.read("cases/fleet/fleet.good.simulated.json"))
            self.assertEqual(fleet["evidence_kind"],"simulation")
            commissioning=json.loads(z.read("cases/commissioning/commissioning.complete.simulated.json"))
            self.assertEqual(commissioning["scope"]["map_key"][0],"procedural-test-room")
            self.assertEqual(commissioning["evidence_level"],"simulation")

    def test_successful_export_is_deterministic_and_does_not_overwrite(self):
        other=self.root/"second.zip"
        new=build_handoff(other,build_revision=_REVISION)
        self.assertEqual(self.archive.read_bytes(),other.read_bytes())
        with self.assertRaises((ValueError,FileExistsError)):
            build_handoff(other,build_revision=_REVISION)
        self.assertEqual(sha256(other.read_bytes()).hexdigest(),new["sha256"])

    def test_verify_only_can_run_relocated_in_isolated_python_without_project_modules(self):
        folder=self.root/"a clean folder"/"Portable kit"
        with ZipFile(self.archive) as package:
            package.extractall(folder)
        self.assertEqual(verify_directory(folder)["file_count"],self.meta["file_count"])
        env={"PYTHONDONTWRITEBYTECODE":"1"}
        # -I ignores PYTHONPATH, the user site and current repo. The script
        # must explicitly select its own verified tree from __file__.
        run=subprocess.run([sys.executable,"-I","-B",str(folder/"reproduce.py"),"--verify-only"],
                           cwd=self.root,env=env,capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr.decode())
        report=json.loads(run.stdout)
        self.assertFalse(report["motion_authorized"])
        self.assertEqual(report["field_status"],"not_verified")
