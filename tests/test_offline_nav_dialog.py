"""Exercise the virtual map canvas using real Qt events; no robot manager exists here."""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from i18n import tr
from offline_nav_dialog import OfflineNavDialog


class OfflineNavDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.dialog = OfflineNavDialog()
        self.dialog.resize(900, 660)
        self.dialog.show()
        self.app.processEvents()
        self.addCleanup(self.dialog.close)

    def click(self, world):
        canvas = self.dialog.canvas
        point = canvas.to_screen(*world).toPoint()
        self.assertTrue(canvas.rect().contains(point))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
        return canvas.to_world(QPointF(point))

    def test_pick_after_rotation_and_zoom_uses_original_map_coordinates(self):
        d = self.dialog
        self.assertIsNone(d.result)
        for _ in range(2):
            world = (5.16, 1.13)
            sp = d.canvas.to_screen(*world)
            back = d.canvas.to_world(sp)
            self.assertLess(math.dist(back, world), 1.e-8)
            actual = self.click(world)
            self.assertEqual(d.goal, actual)
            self.assertEqual(d.grid.world_to_cell(*actual), d.grid.world_to_cell(*world))
            self.assertNotEqual(actual, d.grid.cell_center(*d.grid.world_to_cell(*actual)))
            QTest.mouseClick(d.rotate_button, Qt.MouseButton.LeftButton)
            QTest.mouseClick(d.zoom_in_button, Qt.MouseButton.LeftButton)
        # Clicking the margin outside the map does not snap to the nearest ground cell.
        QTest.mouseClick(d.reset_button, Qt.MouseButton.LeftButton)
        QTest.mouseClick(d.canvas, Qt.MouseButton.LeftButton, pos=QPoint(1, 1))
        self.assertFalse(d.result.ok)
        self.assertEqual(d.result.reason, 'goal_outside')
        self.assertFalse(d.result.paths)

    def test_follower_goal_keepout_rechecks_formation_but_solo_can_reach(self):
        d = self.dialog
        d.leader_box.setCurrentText('Go2-A')
        self.click((8.25, .25))
        self.assertTrue(d.result.ok, d.status_label.text())
        self.assertEqual(set(d.result.paths), {'Go2-A', 'Go2-B'})
        follower = d.result.targets['Go2-B']
        QTest.mouseClick(d.forbid_button, Qt.MouseButton.LeftButton)
        self.click(follower)
        self.assertFalse(d.result.ok)
        self.assertFalse(d.result.paths)
        self.assertEqual(d.result.robot, 'Go2-B')
        self.assertIn('Go2-B', d.status_label.text())
        self.assertEqual(d.result.cell_kind, 'X')
        QTest.mouseClick(d.team_box, Qt.MouseButton.LeftButton)
        self.assertTrue(d.result.ok, d.status_label.text())
        self.assertEqual(list(d.result.paths), ['Go2-A'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'edited.json'
            self.assertTrue(d.save_file(path))
            self.assertTrue(d.load_file(path))
            self.assertIsNone(d.goal)
            self.assertIsNone(d.result)
            c, r = d.grid.world_to_cell(*follower)
            self.assertEqual(d.grid.rows[r][c], 'X')

    def test_position_loss_clears_routes_and_never_shrinks_a_formation(self):
        d = self.dialog
        self.click((8.25, .25))
        self.assertTrue(d.result.ok)
        with patch.object(type(d.grid), 'positions', return_value={'Go2-A': (.25, .25)}):
            self.click((8.25, .25))
            self.assertIsNone(d.result)
            self.assertIsNone(d.canvas.result)
            self.assertIn('Go2-B', d.status_label.text())
            d.team_box.setChecked(False)
            self.assertTrue(d.result.ok)
            d.leader_box.setCurrentText('Go2-B')
            self.assertIsNone(d.result)
            self.assertIsNone(d.canvas.result)

    def test_failed_load_does_not_leave_last_targets_or_paths_on_screen(self):
        d = self.dialog
        self.click((8.25, .25))
        self.assertTrue(d.result.ok)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.json'
            path.write_text('{broken', encoding='utf-8')
            self.assertFalse(d.load_file(path))
            self.assertIsNone(d.goal)
            self.assertIsNone(d.result)
            self.assertIsNone(d.canvas.result)

    def test_unlocalized_map_load_does_not_add_demo_robots(self):
        d = self.dialog
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unlocalized.json'
            self.assertTrue(d.save_file(path))
            package = json.loads(path.read_text(encoding='utf-8'))
            package['virtual_robots'] = []
            package['source_pcd'] = dict(name='recording.pcd', sha256='a'*64, floor_z=-.25)
            path.write_text(json.dumps(package), encoding='utf-8')
            self.assertTrue(d.load_file(path))
            self.assertEqual(d.leader_box.count(), 0)
            self.assertIn('recording.pcd', d.map_label.text())
            self.assertIn('-0.25', d.map_label.text())
            self.click((8.25, .25))
            self.assertIsNone(d.canvas.result)
            self.assertFalse(d.canvas.positions)
            self.assertIn(f'{d.goal[0]:.2f}', d.status_label.text())

    def test_hover_and_camera_do_not_move_the_goal_or_replan(self):
        d = self.dialog
        goal = self.click((8.25, .25))
        previous = d.result
        screen = d.canvas.to_screen(1.25, 1.25).toPoint()
        QTest.mouseMove(d.canvas, screen)
        hovered = d.canvas.to_world(QPointF(screen))
        col, row = d.grid.world_to_cell(*hovered)
        self.assertIn(f'({col}, {row})', d.cursor_label.text())
        self.assertIn(f'{hovered[0]:.2f}', d.cursor_label.text())
        QTest.mouseMove(d.canvas, QPoint(1, 1))
        self.assertIn(tr('地图外'), d.cursor_label.text())
        QTest.mouseClick(d.rotate_button, Qt.MouseButton.LeftButton)
        self.assertIn('+X ↑', d.axis_label.text())
        self.assertEqual(d.goal, goal)
        self.assertIs(d.result, previous)

    def test_new_leader_reuses_the_same_physical_goal(self):
        d = self.dialog
        goal = self.click((5.25, 2.75))
        d.leader_box.setCurrentText('Go2-B')
        self.assertEqual(d.goal, goal)
        self.assertEqual(d.result.targets['Go2-B'], goal)
        self.assertAlmostEqual(d.result.targets['Go2-A'][1], goal[1] - 1.5)

    def test_restriction_version_exhaustion_leaves_no_stale_route(self):
        import dataclasses
        d = self.dialog
        d.set_map(dataclasses.replace(d.grid, restrictions_revision=2**31 - 1))
        self.click((8.25, .25))
        self.assertTrue(d.result.ok)
        old = d.grid
        d.forbid_button.setChecked(True)
        # Call the slot directly so an unhandled callback exception fails the test.
        d._picked(8.25, 1.75)
        self.assertIs(old, d.grid)
        self.assertIsNone(d.result)
        self.assertIsNone(d.canvas.result)
