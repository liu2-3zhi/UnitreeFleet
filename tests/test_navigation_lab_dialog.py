"""Qt interaction tests; no manager, connection, SDK or physical robot."""
import math
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from go2_navigation_lab_dialog import NavigationLabDialog
from offline_nav_map import demo_map


class NavigationLabDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def dialog(self,goal=(1.25,.75)):
        nav=demo_map()
        d=NavigationLabDialog(nav=nav, poses=nav.poses(), leader='Go2-A', goal=goal)
        d.show();self.app.processEvents();self.addCleanup(d.close)
        return d

    def click(self,button):
        QTest.mouseClick(button,Qt.MouseButton.LeftButton)
        self.app.processEvents()

    def test_map_click_does_not_arm_then_explicit_run_arrives(self):
        d=self.dialog()
        self.assertEqual(d.lab.last.phase,'planned')
        self.assertFalse(d.timer.isActive())
        self.assertTrue(d.start_button.isEnabled())
        before=d.lab.poses
        QTest.mouseClick(d.canvas,Qt.MouseButton.LeftButton,pos=d.canvas.to_screen(1.25,.75).toPoint())
        self.assertEqual(d.lab.poses,before)
        self.assertEqual(d.lab.last.phase,'planned')
        self.click(d.start_button)
        self.assertTrue(d.timer.isActive())
        QTest.qWait(180)
        self.assertGreater(d.lab.elapsed,0.)
        for _ in range(220):
            if d.lab.done: break
            d._advance()
        self.assertEqual(d.lab.last.phase,'arrived')
        self.assertFalse(d.timer.isActive())
        self.assertGreater(len(d.canvas.traces['Go2-B']),2)
        self.assertEqual(d.members.rowCount(), 2)
        self.assertNotEqual(d.members.item(1,1).text(),d.members.item(1,2).text())
        self.assertLess(math.dist(d.lab.poses['Go2-B'][:2],d.route.targets['Go2-B']),.1)
        self.assertFalse(d.start_button.isEnabled())

    def test_manual_takeover_requests_stop_then_confirms_from_feedback(self):
        d=self.dialog();self.click(d.start_button)
        for _ in range(6):d._advance()
        self.click(d.takeover_button)
        self.assertEqual((d.lab.last.phase,d.lab.last.reason),('stop_requested','manual_takeover'))
        self.assertTrue(d.timer.isActive())
        self.assertFalse(d.start_button.isEnabled())
        for _ in range(20):
            if d.lab.done:break
            d._advance()
        self.assertEqual(d.lab.last.phase,'stopped')
        self.assertFalse(d.timer.isActive())

    def test_inject_member_disconnect_and_clear_cannot_resume(self):
        d=self.dialog();self.click(d.start_button)
        d.robot_box.setCurrentText('Go2-B')
        d.fault_box.setCurrentIndex(d.fault_box.findData('disconnect'))
        self.click(d.inject_button);d._advance()
        self.assertEqual((d.lab.last.phase,d.lab.last.robot),('stop_requested','Go2-B'))
        for _ in range(45):
            if d.lab.done:break
            d._advance()
        self.assertEqual(d.lab.last.phase,'stop_unconfirmed')
        self.click(d.clear_button)
        self.assertFalse(d.start_button.isEnabled())
        self.assertFalse(d.timer.isActive())
        self.assertEqual(d.lab.last.phase,'stop_unconfirmed')

    def test_selected_terrain_faults_and_obstacle_reach_the_controller(self):
        for kind, reason in [('drop','terrain:drop'),('missing_ground','terrain:missing_ground'),
                             ('obstacle','obstacle_or_unknown')]:
            with self.subTest(kind=kind):
                d=self.dialog();self.click(d.start_button)
                d.robot_box.setCurrentText('Go2-B')
                d.fault_box.setCurrentIndex(d.fault_box.findData(kind))
                self.click(d.inject_button);d._advance()
                self.assertEqual((d.lab.last.phase,d.lab.last.robot,d.lab.last.reason),
                                 ('stop_requested','Go2-B',reason))
                self.click(d.clear_button)
                self.assertEqual(d.lab.last.phase,'stop_requested')
                self.assertFalse(d.start_button.isEnabled())
                self.assertTrue(all(v==(0.,0.,0.) for v in d.lab.last.twists.values()))
                for _ in range(12):
                    if d.lab.done:break
                    d._advance()
                self.assertEqual(d.lab.last.phase,'stopped')
                d.close()

    def test_open_route_polylines_do_not_fill_map_between_members(self):
        d=self.dialog((8.25,.25))
        point=d.canvas.to_screen(5.,2.6).toPoint()
        self.assertEqual(d.canvas.grid.rows[9][14],'.')
        self.assertEqual(d.canvas.grab().toImage().pixelColor(point).name(),'#dae9e2')

    def test_blocked_goal_and_closing_cannot_execute(self):
        d=self.dialog((-200.,-200.))
        self.assertFalse(d.route.ok)
        self.assertIsNone(d.lab)
        self.assertFalse(d.start_button.isEnabled())
        self.assertFalse(d.inject_button.isEnabled())
        self.assertFalse(d.timer.isActive())
        d2=self.dialog();self.click(d2.start_button)
        d2.reject()
        self.assertFalse(d2.timer.isActive())
        self.assertNotEqual(d2.lab.last.phase,'running')


if __name__=='__main__':
    unittest.main()
