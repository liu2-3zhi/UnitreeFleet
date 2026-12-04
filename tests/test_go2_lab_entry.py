import os
from pathlib import Path
import hashlib
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from offline_nav_dialog import OfflineNavDialog


class VirtualExecutionEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_map_click_never_starts_execution_and_selected_devices_are_forwarded(self):
        from go2_navigation_lab_dialog import NavigationLabDialog
        dlg=OfflineNavDialog();self.addCleanup(dlg.close)
        self.assertFalse(dlg.run_lab_button.isEnabled())
        self.assertIsNone(dlg.goal)
        dlg._picked(1.25,.75)
        self.assertTrue(dlg.run_lab_button.isEnabled())
        with patch('go2_navigation_lab_dialog.NavigationLabDialog',autospec=True) as ctor:
            ctor.assert_not_called()
            dlg.run_lab_button.click()
            kwargs=ctor.call_args.kwargs
            self.assertEqual(set(kwargs['poses']),{'Go2-A','Go2-B'})
            self.assertEqual(kwargs['leader'],'Go2-A')
            self.assertEqual(kwargs['goal'],(1.25,.75))
            self.assertIs(kwargs['nav'],dlg.grid)
            ctor.return_value.exec.assert_called_once_with()
            dlg.team_box.setChecked(False)
            dlg.run_lab_button.click()
            self.assertEqual(set(ctor.call_args.kwargs['poses']),{'Go2-A'})
        dlg._picked(999.,999.)
        self.assertFalse(dlg.run_lab_button.isEnabled())

    def test_load_and_resave_portable_map_without_following_a_filename(self):
        from go2_map_localization import load_map_bundle,save_map_bundle
        from offline_nav_map import PcdSource,demo_map
        from dataclasses import replace
        raw=b'FIELDS x y z\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n0 0 0\n1 1 0\n'
        grid=replace(demo_map(),source_pcd=PcdSource('no-such-file.pcd',hashlib.sha256(raw).hexdigest(),0.))
        dlg=OfflineNavDialog();self.addCleanup(dlg.close)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            save_map_bundle(grid,raw,d/'old.go2map')
            self.assertTrue(dlg.load_file(d/'old.go2map'))
            dlg.forbid_button.setChecked(True);dlg._picked(8.25,1.75)
            self.assertTrue(dlg.save_file(d/'edited.go2map'),dlg.status_label.text())
            updated=load_map_bundle(d/'edited.go2map')
            self.assertEqual(updated.pcd_bytes,raw)
            self.assertEqual(updated.nav.rows[7][20],'X')
            # A standalone JSON map may not keep or borrow raw bytes from a previous bundle.
            dlg.set_map(grid)
            self.assertFalse(dlg.save_file(d/'unbound.go2map'))
            self.assertFalse((d/'unbound.go2map').exists())
            self.assertFalse(dlg.save_file(d/'raw.pcd'))
