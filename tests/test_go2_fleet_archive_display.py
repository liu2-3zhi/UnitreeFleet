"""The fleet archive display consumes the very map and tick observations from verification."""
from contextlib import redirect_stdout
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import go2_fleet_shadow as fleet
from go2_site_replay import load_fleet_archive, main, review_file
from examples.make_go2_fleet_shadow_fixture import make_fixture
from examples.make_go2_site_fixture import terrain_raw_clock_document


class FleetArchiveDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / 'fleet'
        make_fixture(cls.root)

    def test_returns_identical_planner_map_without_separate_load_and_cli_same_schema(self):
        seen = []
        planner = fleet.plan_oriented_formation

        def record(nav, *args):
            seen.append(nav)
            return planner(nav, *args)

        manifest = self.root/'fleet.good.simulated.json'
        with (patch.object(fleet, 'plan_oriented_formation', side_effect=record),
              patch.object(fleet, 'load_map_bundle', wraps=fleet.load_map_bundle) as loads):
            report, nav = load_fleet_archive(manifest)
        loads.assert_called_once()
        self.assertEqual(len(seen),1)
        self.assertIs(seen[0],nav)
        self.assertEqual(nav.source_pcd.sha256,report['review']['map_source_sha256'])
        self.assertFalse(report['motion_authorized'])
        self.assertFalse(report['source_authenticity_verified'])
        self.assertEqual(report['review']['transport_calls'],0)
        with redirect_stdout(io.StringIO()) as stdout:
            main([str(manifest)])
        self.assertEqual(json.loads(stdout.getvalue()), json.loads(json.dumps(report)))

    def test_null_on_failed_member_but_later_measured_pose_not_initial_or_command(self):
        doc=json.loads((self.root/'fleet.wrong-boot.simulated.json').read_bytes())
        odom0=doc['ticks'][0]['members']['B']['feedback']['odom_pose']
        # Move the recorded body in its own odometry after the fleet already
        # halted. This is incoming evidence, not movement synthesized by replay.
        odom2=doc['ticks'][2]['members']['B']['feedback']['odom_pose']
        odom2[0] += .045
        path=self.root/'changed-body-display.json'
        path.write_text(json.dumps(doc),encoding='utf-8')
        report,_=load_fleet_archive(path)
        result=report['review']; before,halt,after,*_=result['ticks']
        b0=before['observations']['B']['map_pose']
        self.assertEqual(tuple(b0),tuple(result['start_poses']['B']))
        self.assertIsNone(halt['observations']['B']['map_pose'])
        self.assertIsNotNone(halt['observations']['A']['map_pose'])
        self.assertTrue(halt['observations']['B']['reason'])
        self.assertTrue(all(not any(v) for v in after['shadow_intents'].values()))
        b2=after['observations']['B']['map_pose']
        heading=b0[2]-odom0[3]
        self.assertAlmostEqual(b2[0],b0[0]+.045*math.cos(heading))
        self.assertAlmostEqual(b2[1],b0[1]+.045*math.sin(heading))
        self.assertAlmostEqual(b2[2],b0[2])

    def test_missing_channel_does_not_publish_otherwise_present_pose(self):
        doc=json.loads((self.root/'fleet.good.simulated.json').read_bytes())
        doc['ticks'][1]['members']['B']['channel']=None
        path=self.root/'missing-channel-display.json';path.write_text(json.dumps(doc),encoding='utf-8')
        report=review_file(path)['review']
        self.assertIsNone(report['ticks'][1]['observations']['B']['map_pose'])
        self.assertIsNotNone(report['ticks'][2]['observations']['B']['map_pose'])
        self.assertTrue(all(not any(v) for v in report['ticks'][2]['shadow_intents'].values()))

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFO test needs POSIX')
    def test_unwritten_fifo_is_rejected_promptly_without_waiting_for_a_writer(self):
        pipe=self.root/'nonregular-manifest.fifo'
        os.mkfifo(pipe)
        # Run out of process: a blocking open would otherwise hang the whole
        # suite (or a GUI worker) indefinitely. No writer is ever attached.
        code = ("import sys; from go2_site_replay import load_fleet_archive; "
                "load_fleet_archive(sys.argv[1])")
        proc=subprocess.run([sys.executable, '-c', code, str(pipe)],
                            capture_output=True, text=True, timeout=3)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('regular',proc.stderr)

    def test_symlink_to_regular_manifest_uses_verified_target_directory(self):
        link=self.root.parent/'selected-manifest.json'
        try:
            link.symlink_to(self.root/'fleet.good.simulated.json')
        except (NotImplementedError,OSError) as exc:
            self.skipTest(f'symlinks unavailable: {exc}')
        report, nav = load_fleet_archive(link)
        self.assertEqual(report['review']['map_source_sha256'], nav.source_pcd.sha256)

    def test_display_rejects_wrong_schema_and_digest(self):
        standalone=self.root/'terrain-display-negative.json'
        standalone.write_text(json.dumps(terrain_raw_clock_document()),encoding='utf-8')
        self.assertEqual(review_file(standalone)['input_schema'],'unitree.go2-terrain-shadow')
        with self.assertRaisesRegex(ValueError,'[Ff]leet'):
            load_fleet_archive(standalone)
        doc=json.loads((self.root/'fleet.good.simulated.json').read_bytes())
        doc['map']['sha256']='0'*64
        path=self.root/'bad-map-display.json';path.write_text(json.dumps(doc),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            load_fleet_archive(path)


if __name__=='__main__':
    unittest.main()
