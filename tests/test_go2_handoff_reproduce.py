"""Run the detached handoff CLI from an unrelated cwd, not via repository imports."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from examples.make_go2_commissioning_fixture import make_fixture as commissioning
from examples.make_go2_fleet_shadow_fixture import make_fixture as fleet
from examples.make_go2_site_fixture import stop_raw_clock_document, terrain_raw_clock_document

REPO = Path(__file__).resolve().parents[1]
SOURCE = """go2_avoidance go2_commissioning go2_commissioning_measurement go2_commissioning_scope
go2_fleet_evidence go2_fleet_shadow go2_fleet_terrain go2_formation_route go2_map_localization
go2_navigation_dispatch_lab go2_navigation_run go2_replay_clock go2_shadow_capture go2_site_replay
go2_stop_observation go2_terrain_safety lidar_mapping lidar_relief motion_authority offline_nav_map offline_navigation""".split()


class HandoffReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        cls.root = cls.base / "bundle"
        src = cls.root / "source"
        src.mkdir(parents=True)
        cls.away = cls.base / "empty-cwd"
        cls.away.mkdir()
        for filename in SOURCE:
            shutil.copyfile(REPO/f"{filename}.py", src/f"{filename}.py")
        shutil.copyfile(REPO/"go2_handoff_reproduce.py", cls.root/"reproduce.py")
        shutil.copyfile(REPO/"go2_handoff_integrity.py", cls.root/"go2_handoff_integrity.py")
        cases = cls.root / "cases"
        cases.mkdir()
        fleet(cases/"fleet", synthetic_only=True)
        commissioning(cases/"commissioning", synthetic_only=True)
        (cases/"site").mkdir()
        for name, doc in (("stop", stop_raw_clock_document()), ("terrain", terrain_raw_clock_document())):
            (cases/"site"/f"{name}.raw-clock.simulated.json").write_text(json.dumps(doc), encoding="utf-8")
        manifest = dict(schema="unitree.go2-onsite-handoff", version=1, build_revision="a"*40,
                        field_status="not_verified", motion_authorized=False, human_signoff_verified=False,
                        files={str(p.relative_to(cls.root).as_posix()):
                               dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
                               for p in cls.root.rglob("*") if p.is_file()})
        (cls.root/"MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

    def cli(self, *args, stdlib_only=False):
        # Preserve external installed wheels, never the developer checkout or
        # SDK tree. -S simulates a fresh Python installation for --verify-only.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            d for d in sys.path if d and "site-packages" in Path(d).parts and not Path(d).is_relative_to(REPO)))
        cmd = [sys.executable, "-B"] + (["-I", "-S"] if stdlib_only else [])
        return subprocess.run([*cmd, str(self.root/"reproduce.py"), *map(str,args)], cwd=self.away,
                              env=env, capture_output=True, text=True, timeout=120)

    def test_detached_runner_replays_all_cases_without_writing_its_tree(self):
        before = {p.relative_to(self.root) for p in self.root.rglob("*")}
        res = self.cli()
        self.assertEqual(res.returncode, 0, res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["mode"], "offline_reproduction")
        self.assertEqual(set(report["coverage"]), {"M1","M2","M3","M4","M5"})
        self.assertFalse(report["motion_authorized"])
        self.assertEqual(report["field_status"], "not_verified")
        self.assertEqual(report["commissioning"]["complete"]["counts"], {"simulated_covered":39})
        self.assertEqual(report["commissioning"]["incomplete"]["counts"], {"simulated_covered":37,"missing":2})
        self.assertEqual(report["commissioning"]["wrong-scope"]["counts"], {"simulated_covered":38,"rejected":1})
        self.assertEqual({p.relative_to(self.root) for p in self.root.rglob("*")}, before)

    def test_integrity_only_runs_on_stdlib_and_can_write_one_new_external_report(self):
        destination = self.away/"verify-report.json"
        r = self.cli("--verify-only", "--output", destination, stdlib_only=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(destination.read_text())
        self.assertEqual(data["mode"], "verified_directory_only")
        self.assertFalse(data["motion_authorized"])
        self.assertFalse(data.get("coverage"))
        for target in (destination, self.root/"new.json", self.root/"MANIFEST.json"):
            with self.subTest(target=target):
                self.assertNotEqual(self.cli("--verify-only","--output",target).returncode,0)
        self.assertFalse((self.root/"new.json").exists())

    def test_tamper_is_detected_before_packaged_replay_code_is_imported(self):
        script = self.root/"source/go2_site_replay.py"
        original = script.read_bytes()
        try:
            script.write_text("raise AssertionError('TAMPERED_CODE_WAS_EXECUTED')\n")
            run = self.cli()
        finally:
            script.write_bytes(original)
        self.assertNotEqual(run.returncode,0)
        self.assertNotIn("TAMPERED_CODE_WAS_EXECUTED",run.stderr)
        self.assertFalse(run.stdout.strip())

    def test_intact_but_wrong_test_case_must_fail_semantic_replay(self):
        # Changing both the file and its digest can pass a directory check.
        # It still must not produce a successful reproduction of a fault.
        doc = self.root/"MANIFEST.json"
        rel = "cases/fleet/fleet.wrong-boot.simulated.json"
        fault = self.root/rel
        before, bad = doc.read_bytes(), fault.read_bytes()
        try:
            raw = (fault.parent/"fleet.good.simulated.json").read_bytes()
            fault.write_bytes(raw)
            manifest = json.loads(before)
            manifest["files"][rel] = {"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
            doc.write_text(json.dumps(manifest))
            checked = self.cli("--verify-only", stdlib_only=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            replay = self.cli()
            self.assertNotEqual(replay.returncode, 0)
            self.assertIn("reproduction mismatch", replay.stderr)
            self.assertFalse(replay.stdout.strip())
        finally:
            doc.write_bytes(before)
            fault.write_bytes(bad)
