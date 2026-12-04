"""The field handoff must work without the source checkout's measured site PCD."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples import make_go2_commissioning_fixture as commissioning
from examples import make_go2_fleet_shadow_fixture as fleet
from go2_map_localization import load_map_bundle, replay_observations


def _review(path):
    run = subprocess.run([sys.executable, "-m", "go2_site_replay", str(path)], check=True,
                         capture_output=True, text=True)
    packet = json.loads(run.stdout)
    assert packet["motion_authorized"] is False
    return packet["review"]


def _digests(directory):
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}


@contextmanager
def _no_site_input(root):
    parse = fleet.PointCloudMap.from_pcd

    def only_parse_generated_text(data):
        if not isinstance(data, str) or "\n" not in data:
            raise AssertionError(f"Generator opened a PCD path: {data}")
        return parse(data)

    with patch.object(fleet, "_FIXTURE", root / "absent.pcd"), patch.object(
            fleet.PointCloudMap, "from_pcd", side_effect=only_parse_generated_text):
        yield


class SyntheticHandoffFixtures(unittest.TestCase):
    def test_fleet_reproducible_without_archived_scan_tracks_then_rejects_stale_boot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _no_site_input(root):
                for name in ("first", "second"):
                    fleet.make_fixture(root / name, synthetic_only=True)
            first = root / "first"
            self.assertEqual(_digests(first), _digests(root / "second"))
            jobs = first / "observations.json"
            bundle = load_map_bundle(first / "map.go2map")
            local = replay_observations(bundle, jobs)
            self.assertFalse(local["motion_authorized"])
            for row, expected in zip(local["robots"], [(0., 0., 0., 0.), (0., 2., 0., 0.)], strict=True):
                self.assertEqual((row["status"], row["pose_status"]), ("confirmed", "available"))
                np.testing.assert_allclose(row["map_pose"], expected, atol=.02)
            # Reusing fit labels as a holdout must not force a seeded pose through.
            unchecked = json.loads(jobs.read_bytes())
            unchecked["robots"][1]["check_pairs"] = unchecked["robots"][1]["landmark_pairs"]
            no_check = first / "no-independent-check.json"
            no_check.write_text(json.dumps(unchecked), encoding="utf-8")
            a, b = replay_observations(bundle, no_check)["robots"]
            self.assertEqual(a["status"], "confirmed")
            self.assertEqual((b["reason"], b["map_pose"]), ("no_independent_check", None))
            good = _review(first / "fleet.good.simulated.json")
            for tick in good["ticks"]:
                self.assertEqual(tick["reason"], "tracking")
                self.assertTrue(all(any(cmd) for cmd in tick["shadow_intents"].values()))
            bad = _review(first / "fleet.wrong-boot.simulated.json")
            self.assertEqual((bad["ticks"][1]["phase"], bad["ticks"][1]["robot"]), ("stop_requested", "B"))
            self.assertEqual(bad["physical_stop"], "unconfirmed")
            for tick in bad["ticks"][1:]:
                self.assertTrue(all(not any(cmd) for cmd in tick["shadow_intents"].values()))

    def test_commissioning_reuses_private_free_cloud_no_authorization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _no_site_input(root):
                fleet.make_fixture(root / "fleet", synthetic_only=True)
                commissioning.make_fixture(root / "packet", synthetic_only=True)
            self.assertEqual((root / "fleet/map.go2map").read_bytes(), (root / "packet/map.go2map").read_bytes())
            report = _review(root / "packet/commissioning.complete.simulated.json")
            self.assertEqual(report["counts"], {"simulated_covered": 39})
            self.assertTrue(report["coverage_complete"])
            self.assertFalse(report["motion_authorized"])
            self.assertEqual(report["field_result"], "not_verified")


if __name__ == "__main__":
    unittest.main()
