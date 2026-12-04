"""UI accepts a computed frozen replay, never a supplied position or a stale worker."""
import hashlib,os,tempfile,time,unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt6.QtWidgets import QApplication
from offline_nav_dialog import OfflineNavDialog
from offline_nav_map import demo_map,PcdSource
from go2_map_localization import save_map_bundle


class LocalizationEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        raw=b'FIELDS x y z\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n0 0 0\n1 1 0\n'
        nav=replace(demo_map(),source_pcd=PcdSource('map.pcd',hashlib.sha256(raw).hexdigest(),0.))
        path=Path(self.tmp.name)/'test.go2map';save_map_bundle(nav,raw,path)
        self.d=OfflineNavDialog();self.addCleanup(self.d.close);self.assertTrue(self.d.load_file(path))
        self.records={'robots':[{'id':'captured-A','status':'confirmed','pose_status':'available','map_pose':(1.,1.,0.,.3)},
                                {'id':'captured-B','status':'review','pose_status':'unconfirmed_alignment','map_pose':None}]}

    def done(self):
        deadline=time.monotonic()+2
        while self.d._replay_job is not None and time.monotonic()<deadline:
            self.app.processEvents();self.d._poll_replay();time.sleep(.005)
        self.assertIsNone(self.d._replay_job)

    def test_observation_confirmation_controls_plan_and_never_drops_missing_member(self):
        with patch('go2_map_localization.replay_observations',return_value=self.records):
            self.assertTrue(self.d.replay_file('local-job.json'));self.done()
        self.assertEqual(self.d.leader_box.count(),2)
        self.d._picked(8.25,.25)
        self.assertIsNone(self.d.result)
        self.assertFalse(self.d.run_lab_button.isEnabled())
        self.assertIn('captured-B',self.d.status_label.text())
        self.d.team_box.setChecked(False)
        self.assertTrue(self.d.result.ok)
        self.assertEqual(set(self.d.result.paths),{'captured-A'})

    def test_late_replay_never_overwrites_replacement_map(self):
        release=Event()
        def delayed(*args):release.wait(1.5);return self.records
        with patch('go2_map_localization.replay_observations',side_effect=delayed):
            self.d.replay_file('delayed-job.json')
            self.d.set_map(demo_map())
            release.set();self.done()
        self.assertEqual(self.d.leader_box.itemText(0),'Go2-A')
        self.assertFalse(self.d.replay_button.isEnabled())
