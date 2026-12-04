import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox


class FakeManager(QObject):
    avoidance_changed = pyqtSignal(str)
    robot_status_changed = pyqtSignal(str, str, str)
    robot_removed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.robots = {rid: NS(id=rid, name=rid, is_go2=(rid != "G1"), status=state, conn=object())
                       for rid, state in (("A", "connected"), ("B", "connected"), ("G1", "connected"),
                                          ("C", "disconnected"))}
        self.states = {}
        self.set_avoidance = Mock()
        self.refresh_avoidance = Mock()

    def get_robot(self, rid):
        return self.robots.get(rid)

    def avoidance_state(self, rid):
        return self.states.get(rid, NS(requested=None, actual=None, status='disconnected', detail=''))

    def motion_status(self, rid):
        return NS(owner="idle", reason="", generation=0)


class Go2SafetyPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from go2_safety_panel import Go2SafetyPanel
        self.mgr = FakeManager()
        self.panel = Go2SafetyPanel(self.mgr)
        self.addCleanup(self.panel.close)

    def row_text(self, row):
        table = self.panel.table
        return ' | '.join(table.item(row, i).text() for i in range(table.columnCount()))

    def test_readback_is_per_device_and_selection_does_not_send_commands(self):
        self.mgr.states.update(A=NS(requested=True,actual=True,status='verified',detail=''),
                               B=NS(requested=True,actual=False,status='mismatch',detail=''))
        self.panel.set_selection(['A','B','C','G1'])
        self.assertEqual(self.panel.table.rowCount(), 4)
        self.assertIn('已开启', self.row_text(0))
        self.assertIn('未生效', self.row_text(1))
        self.assertIn('离线', self.row_text(2))
        self.assertIn('不支持', self.row_text(3))
        self.mgr.set_avoidance.assert_not_called()
        self.panel.enable_button.click()
        self.assertEqual([c.args for c in self.mgr.set_avoidance.call_args_list], [('A', True), ('B', True)])

    def test_disable_requires_confirmation_and_invalidated_connections_do_not_receive_it(self):
        self.panel.set_selection(['A','B'])
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.No):
            self.panel.disable_button.click()
        self.mgr.set_avoidance.assert_not_called()

        def reconnect(*args):
            self.mgr.robots['A'].conn = object()
            return QMessageBox.StandardButton.Yes
        with patch.object(QMessageBox,'question',side_effect=reconnect):
            self.panel.disable_button.click()
        self.mgr.set_avoidance.assert_called_once_with('B', False)

    def test_late_notification_does_not_replace_current_selection(self):
        self.panel.set_selection(['B'])
        self.mgr.states['A'] = NS(requested=True,actual=True,status='verified',detail='')
        self.mgr.avoidance_changed.emit('A')
        self.assertEqual(self.panel.table.rowCount(), 1)
        self.assertEqual(self.panel.table.item(0,0).text(), 'B')
        self.panel.set_selection(['C','G1'])
        self.assertFalse(self.panel.enable_button.isEnabled())
        self.assertFalse(self.panel.disable_button.isEnabled())

    def test_stop_request_is_not_reported_as_confirmed_stationary(self):
        self.mgr.motion_status = lambda rid:NS(owner='stopping', reason='operator_stop',generation=4)
        self.panel.set_selection(['A'])
        self.assertIn('已请求停止', self.row_text(0))
        self.assertNotIn('已停稳', self.row_text(0))

    def test_refresh_only_reads_currently_online_go2_devices(self):
        self.panel.set_selection(['A', 'C', 'G1'])
        self.panel.refresh_button.click()
        self.mgr.refresh_avoidance.assert_called_once_with('A')
        self.mgr.set_avoidance.assert_not_called()

    def test_same_transport_reconnect_epoch_invalidates_modal_disable(self):
        self.mgr.states['A'] = NS(requested=True, actual=True, status='verified',
                                 detail='', connection_epoch=1)
        self.panel.set_selection(['A'])

        def reopen(*args):
            self.mgr.states['A'].connection_epoch = 2
            return QMessageBox.StandardButton.Yes

        with patch.object(QMessageBox, 'question', side_effect=reopen):
            self.panel.disable_button.click()
        self.mgr.set_avoidance.assert_not_called()

    def test_readback_age_is_visible_per_device_and_invalid_time_is_not_fabricated(self):
        self.mgr.states.update(A=NS(requested=True,actual=True,status='verified',detail='',read_at=98.5),
                               B=NS(requested=True,actual=False,status='mismatch',detail='',read_at=95.25),
                               C=NS(requested=True,actual=True,status='verified',detail='',read_at=97.))
        with patch("time.monotonic",return_value=100.0):
            self.panel.set_selection(['A','B','C','G1'])
            table=self.panel.table
            self.assertEqual(table.columnCount(),6)
            self.assertEqual(table.horizontalHeaderItem(5).text(),"回读时间")
            self.assertIn("1.5 秒前",table.item(0,5).text())
            self.assertIn("4.8 秒前",table.item(1,5).text())
            self.assertIn("98.500",table.item(0,5).toolTip())
            self.assertIn("本机单调时钟",table.item(1,5).toolTip())
            self.assertEqual(table.item(2,5).text(),"—")
            self.assertEqual(table.item(3,5).text(),"—")
            self.mgr.states['A'].status="pending"
            self.mgr.avoidance_changed.emit('A')
            self.assertEqual(table.item(0,5).text(),"—")
            self.mgr.states['B'].read_at=103.5  # future or from a different timebase
            self.mgr.avoidance_changed.emit('B')
            self.assertEqual(table.item(1,5).text(),"—")
        self.mgr.set_avoidance.assert_not_called()
        self.mgr.refresh_avoidance.assert_not_called()
