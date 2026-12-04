"""Qt frontend for offline map picking. Deliberately has no connection or motion API."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QTransform
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout, QWidget,
)

from i18n import tr
from offline_nav_map import demo_map, load_map, save_map
from offline_navigation import plan_formation


# The palette also documents the package legend. Unknown is not traversable.
_PALETTE = {'.': '#dae9e2', '#': '#536070', '?': '#aba9ba', 'X': '#df935f', '!': '#a75c6c'}
_ROBOT_COLORS = ('#006395', '#a7430d', '#594392', '#007862')
_CELL_LABELS = {'.': '可通行', '#': '墙体', '?': '未知', 'X': '禁行', '!': '落差', 'outside': '地图外'}
_REASONS = {
    'invalid_goal': '无效目标', 'invalid_positions': '无有效定位', 'invalid_map': '地图无效',
    'missing_leader': '领航机未定位', 'robot_overlap': '机器人间距不足',
    'start_outside': '起点在地图外', 'goal_outside': '目标在地图外',
    'start_blocked': '起点或机身占用范围不可通行', 'goal_blocked': '目标或机身占用范围不可通行',
    'no_path': '没有可通行路径', 'formation_no_path': '无法让全队按当前队形通过',
    'search_limit': '超过离线规划搜索上限',
    'too_many_robots': '虚拟设备数超过单次规划上限',
}


def _pen(color, width=1):
    pen = QPen(QColor(color))
    pen.setCosmetic(True)
    pen.setWidthF(width)
    return pen


class OfflineMapCanvas(QWidget):
    """Metric top-down view: one transform drives BOTH rendering and mouse picking."""
    picked = pyqtSignal(float, float)
    hovered = pyqtSignal(object)  # XY in map coordinates, or None after leaving/changing view
    view_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.grid = None
        self.result = None
        self.positions = {}
        self.goal = None
        self._raster = QImage()
        self._turns, self._zoom = 0, 1.
        self.setMinimumSize(340, 240)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName(tr("离线导航地图"))

    def set_map(self, grid):
        self.grid = grid
        # row 0 has the lowest y in map space. Y is flipped once by the camera,
        # not again when converting the source rows to a QImage.
        stride = (len(grid.rows[0]) + 3) & ~3
        chars = ''.join(_PALETTE)
        table = bytes.maketrans(chars.encode('ascii'), bytes(range(len(chars))))
        raw = b''.join(row.encode('ascii').translate(table).ljust(stride, b'\0') for row in grid.rows)
        img = QImage(raw, len(grid.rows[0]), len(grid.rows), stride, QImage.Format.Format_Indexed8)
        img.setColorTable([QColor(color).rgb() for color in _PALETTE.values()])
        self._raster = img.copy()
        self.hovered.emit(None)
        self.update()

    def set_overlay(self, positions, goal, result):
        self.positions, self.goal, self.result = positions, goal, result
        self.update()

    def _camera(self):
        grid = self.grid
        width = len(grid.rows[0]) * grid.resolution
        height = len(grid.rows) * grid.resolution
        rw, rh = (height, width) if self._turns % 2 else (width, height)
        scale = min(max(1, self.width()-32)/rw, max(1, self.height()-32)/rh) * self._zoom
        transform = QTransform()
        transform.translate(self.width()/2, self.height()/2)
        transform.scale(scale, -scale)
        transform.rotate(90 * self._turns)
        transform.translate(-grid.origin[0]-width/2, -grid.origin[1]-height/2)
        return transform

    def to_screen(self, x, y):
        return self._camera().map(QPointF(x, y))

    def to_world(self, pixel):
        inverse, ok = self._camera().inverted()
        if not ok:
            raise ValueError('invalid map-view transform')
        p = inverse.map(QPointF(pixel))
        return p.x(), p.y()

    def reset_view(self):
        self._turns, self._zoom = 0, 1.
        self._redraw_view()

    def rotate_view(self):
        self._turns = (self._turns + 1) % 4
        self._redraw_view()

    def zoom_view(self, factor):
        self._zoom = min(4., max(.5, self._zoom * factor))
        self._redraw_view()

    def _redraw_view(self):
        self.hovered.emit(None)
        self.view_changed.emit()
        self.update()

    def axis_arrows(self):
        return (('→', '↑'), ('↑', '←'), ('←', '↓'), ('↓', '→'))[self._turns]

    def mouseMoveEvent(self, event):
        if self.grid is not None:
            self.hovered.emit(self.to_world(event.position()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hovered.emit(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if self.grid is not None and event.button() == Qt.MouseButton.LeftButton:
            self.picked.emit(*self.to_world(event.position()))
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#25323a'))
        if self.grid is None:
            return
        model = self.grid
        w, h = len(model.rows[0]) * model.resolution, len(model.rows) * model.resolution
        painter.save()
        painter.setTransform(self._camera())
        painter.drawImage(QRectF(*model.origin, w, h), self._raster)
        painter.restore()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        paths = self.result.paths if self.result and self.result.ok else {}
        targets = self.result.targets if self.result else {}
        for i, robot in enumerate(dict.fromkeys((*model.robot_ids, *self.positions, *targets))):
            color = _ROBOT_COLORS[i % len(_ROBOT_COLORS)]
            path = paths.get(robot)
            if path:
                line = QPainterPath(self.to_screen(*path[0]))
                for waypoint in path[1:]:
                    line.lineTo(self.to_screen(*waypoint))
                painter.setPen(_pen(color, 3))
                painter.drawPath(line)
            if robot in self.positions:
                start = self.to_screen(*self.positions[robot])
                painter.setPen(_pen('#ffffff', 1.5))
                painter.setBrush(QColor(color))
                painter.drawEllipse(start, 5.5, 5.5)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(_pen(color))
                painter.drawText(start + QPointF(8, -5), robot)
            if robot in targets:
                point = self.to_screen(*targets[robot])
                painter.setPen(_pen(color if paths else '#ad1f32', 2.5))
                painter.drawLine(point+QPointF(-5,-5), point+QPointF(5,5))
                painter.drawLine(point+QPointF(-5,5), point+QPointF(5,-5))
        if self.goal:
            painter.setPen(_pen('#25323a', 1.5))
            painter.drawEllipse(self.to_screen(*self.goal), 8., 8.)


class OfflineNavDialog(QDialog):
    """Virtual-only planner; a manager/transport cannot be supplied to this dialog."""
    def __init__(self, parent=None, *, grid=None):
        super().__init__(parent)
        self.setWindowTitle(tr("离线点图预演"))
        self.resize(850, 640)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.goal = None
        self.result = None
        self._positions = {}
        self._replay_executor = self._replay_job = None
        self._replay_epoch = 0
        self._fleet_replay = None
        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(80)
        self._replay_timer.timeout.connect(self._poll_replay)
        layout = QVBoxLayout(self)

        def label(wrap=False):
            lab = QLabel()
            lab.setTextFormat(Qt.TextFormat.PlainText)
            lab.setWordWrap(wrap)
            layout.addWidget(lab)
            return lab

        self.map_label = label(True)
        row = QHBoxLayout()
        layout.addLayout(row)

        def button(container, text, callback):
            b = QPushButton(tr(text))
            b.setAutoDefault(False)
            container.addWidget(b)
            b.clicked.connect(callback)
            return b

        button(row, "打开地图包", self._open)
        button(row, "保存地图包", self._save)
        self.replay_button = button(row, "载入定位观测…", self._open_replay)
        button(row, "重置为示例地图", lambda: self.set_map(demo_map()))
        row.addStretch()
        row.addWidget(QLabel(tr("领航机")))
        self.leader_box = QComboBox()
        self.leader_box.setAccessibleName(tr("领航机"))
        row.addWidget(self.leader_box)
        self.team_box = QCheckBox(tr("保持队形（离线）"))
        self.team_box.setChecked(True)
        row.addWidget(self.team_box)

        self.canvas = OfflineMapCanvas()
        layout.addWidget(self.canvas, 1)
        readouts = QHBoxLayout()
        layout.addLayout(readouts)
        self.axis_label = QLabel()
        self.cursor_label = QLabel()
        self.cursor_label.setTextFormat(Qt.TextFormat.PlainText)
        readouts.addWidget(self.axis_label)
        readouts.addStretch()
        readouts.addWidget(self.cursor_label)
        self.legend_label = label(True)
        self.legend_label.setText(tr("浅绿：可通行　灰蓝：墙　紫灰：未知　橙：禁行　红：落差　● 起点　× 目标"))
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.forbid_button = button(tools, "添加禁行格", self._sync_hint)
        self.forbid_button.setCheckable(True)
        self.run_lab_button = button(tools, "转向与执行仿真…", self._open_execution_lab)
        self.run_lab_button.setToolTip(tr("独立计算转向路径，确认后仅驱动虚拟机器人。"))
        self.fleet_replay_button = button(tools, "编队档案回放…", self._open_fleet_replay)
        self.fleet_replay_button.setObjectName("offlineFleetReplayButton")
        self.fleet_replay_button.setToolTip(tr("复核已保存的模拟轨迹和逐机证据；不启动仿真或实机。"))
        tools.addStretch()
        self.rotate_button = button(tools, "旋转 90°", self.canvas.rotate_view)
        self.zoom_out_button = button(tools, "缩小", lambda: self.canvas.zoom_view(.8))
        self.zoom_in_button = button(tools, "放大", lambda: self.canvas.zoom_view(1.25))
        self.reset_button = button(tools, "复位视图", self.canvas.reset_view)
        self.hint_label = label(True)
        self.status_label = label(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status_label.setMinimumHeight(48)
        self.canvas.picked.connect(self._picked)
        self.canvas.hovered.connect(self._cursor_at)
        self.canvas.view_changed.connect(self._axes)
        self.leader_box.currentIndexChanged.connect(self._refresh)
        self.team_box.toggled.connect(self._refresh)
        self.set_map(demo_map() if grid is None else grid)

    def _sync_hint(self):
        self.hint_label.setText(tr("禁行编辑：点击可通行格添加禁行区；已有目标将重新检查。")
                                if self.forbid_button.isChecked() else
                                tr("目标点选：点击地图以预演路径。此窗口仅处理虚拟设备，不发送运动指令。"))

    def _axes(self):
        x, y = self.canvas.axis_arrows()
        self.axis_label.setText(tr("地图轴：+X {x}　+Y {y}", x=x, y=y))

    def _cursor_at(self, point):
        if point is None:
            self.cursor_label.setText(tr("移入地图以查看米制坐标和格状态。"))
            return
        x, y = point
        cell = self.grid.world_to_cell(x, y)
        if cell is None:
            state = tr("地图外")
        else:
            col, row = cell
            state = tr("格 ({col}, {row}) · {kind}", col=col, row=row,
                       kind=tr(_CELL_LABELS[self.grid.rows[row][col]]))
        self.cursor_label.setText(tr("指针 ({x:.2f}, {y:.2f}) m · {state}", x=x, y=y, state=state))

    def _title(self):
        text = tr("离线地图：{id} · 版本 {revision} · 分辨率 {metres:g} 米/格",
                  id=self.grid.map_id, revision=self.grid.revision, metres=self.grid.resolution)
        if self.grid.source_pcd is not None:
            source = self.grid.source_pcd
            text += '\n' + tr("PCD 草图：{file} · 假定水平地面 Z={z:g} m；不是实测通行许可。",
                               file=source.name, z=source.floor_z)
        self.map_label.setText(text)

    def set_map(self, grid, *, pcd_bytes=None):
        self._replay_epoch += 1
        self._observed_poses = None
        self._member_ids = grid.robot_ids
        self._bundle_pcd = pcd_bytes
        self.grid, self.goal, self.result = grid, None, None
        self.canvas.set_map(grid)
        self.canvas.reset_view()
        self.forbid_button.setChecked(False)
        self.leader_box.blockSignals(True)
        self.leader_box.clear()
        self.leader_box.addItems(list(self._member_ids))
        self.leader_box.blockSignals(False)
        self._title()
        self._sync_hint()
        self._refresh()

    def _picked(self, x, y):
        if self.forbid_button.isChecked():
            cell = self.grid.world_to_cell(x, y)
            if cell is None or self.grid.rows[cell[1]][cell[0]] != '.':
                self._reject_edit(tr("未修改地图：只能把地图内的可通行格标为禁行。"))
                return
            try:
                self.grid = self.grid.with_forbidden(*cell)
            except ValueError as exc:
                self._reject_edit(tr("禁行编辑失败，地图未修改：{detail}", detail=exc))
                return
            self.canvas.set_map(self.grid)
            self._title()
        else:
            self.goal = x, y
        self._refresh()
        self._cursor_at((x, y))

    def _reject_edit(self, message):
        self.result = None
        self.run_lab_button.setEnabled(False)
        self.canvas.set_overlay(self.canvas.positions, self.goal, None)
        self.status_label.setText(message)

    def _refresh(self):
        self.result = None
        self.replay_button.setEnabled(self._bundle_pcd is not None and self._replay_job is None)
        self._positions = (self.grid.positions() if self._observed_poses is None else
                           {r:pose[:2] for r,pose in self._observed_poses.items()})
        leader = self.leader_box.currentText()
        robots = self._member_ids if self.team_box.isChecked() else ((leader,) if leader else ())
        missing = [robot for robot in robots if robot not in self._positions]
        cell = self.grid.world_to_cell(*self.goal) if self.goal is not None else None
        self.run_lab_button.setEnabled(bool(robots and not missing and cell is not None
                                            and self.grid.rows[cell[1]][cell[0]] == '.'))
        if not robots:
            status = tr("地图可查看，但没有虚拟设备定位，不能预演路径。")
        elif missing:
            status = tr("不能预演：缺少可靠地图定位：{robots}", robots=', '.join(missing))
        elif self.goal is None:
            status = tr("已定位：{robots}。请选择目标。", robots=', '.join(robots))
        else:
            positions = {robot: self._positions[robot] for robot in robots}
            self.result = plan_formation(self.grid, positions, leader, self.goal)
            if self.result.ok:
                coords = '; '.join(f'{robot} ({x:.2f}, {y:.2f})' for robot, (x, y) in self.result.targets.items())
                status = tr("预演可达 · 地图目标（米）：{coords}", coords=coords)
            else:
                cause = tr(_REASONS.get(self.result.reason, "不能预演"))
                kind = self.result.cell_kind
                if kind:
                    cause += ' · ' + tr(_CELL_LABELS.get(kind, '未知'))
                bad_cell = getattr(self.result, 'cell', None)
                if bad_cell is not None:
                    cause += tr(" · 格 ({x}, {y})", x=bad_cell[0], y=bad_cell[1])
                status = tr("未生成路径：{robot} · {cause}", robot=self.result.robot or leader, cause=cause)
        self.canvas.set_overlay({r: self._positions[r] for r in robots if r in self._positions},
                                self.goal, self.result)
        if self.goal is not None and not (self.result and self.result.ok):
            status += tr(" · 所点地图坐标 ({x:.2f}, {y:.2f}) m", x=self.goal[0], y=self.goal[1])
        self.status_label.setText(status)

    def _open_execution_lab(self):
        if not self.run_lab_button.isEnabled() or self.goal is None:
            return
        from go2_navigation_lab_dialog import NavigationLabDialog

        leader = self.leader_box.currentText()
        ids = self._member_ids if self.team_box.isChecked() else (leader,)
        poses = self.grid.poses() if self._observed_poses is None else self._observed_poses
        if not ids or any(r not in poses for r in ids):
            self._refresh()
            return
        # Opening this modal view computes a new turning plan. Only the
        # child dialog's explicit Start action can advance the virtual clock.
        NavigationLabDialog(self, nav=self.grid, poses={r:poses[r] for r in ids},
                            leader=leader, goal=self.goal).exec()

    def _open_fleet_replay(self):
        """Open a viewer with its own archived map; don't replace the editing map."""
        dialog = self._fleet_replay
        if dialog is None:
            from go2_fleet_replay_dialog import FleetReplayDialog
            dialog = self._fleet_replay = FleetReplayDialog(self)
            dialog.finished.connect(lambda _result: self._release_fleet_replay(dialog))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _release_fleet_replay(self, dialog):
        if self._fleet_replay is dialog:
            self._fleet_replay = None
        dialog.deleteLater()

    def _use_observations(self, ids, poses):
        self._member_ids, self._observed_poses = tuple(ids), poses
        self.goal = None
        self.leader_box.blockSignals(True)
        self.leader_box.clear()
        self.leader_box.addItems(list(ids))
        self.leader_box.blockSignals(False)
        self._refresh()

    def _open_replay(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("选择离线定位观测"), "", "JSON (*.json)")
        if path:
            self.replay_file(path)

    def replay_file(self, path):
        if self._bundle_pcd is None or self._replay_job is not None:
            return False
        from go2_map_localization import MapBundle, replay_observations
        if self._replay_executor is None:
            self._replay_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="offline-map-fix")
        grid, raw = self.grid, self._bundle_pcd

        def compute():
            return replay_observations(MapBundle(grid, raw), path)

        self._replay_job = self._replay_executor.submit(compute), self._replay_epoch
        self._use_observations((), {})
        self.status_label.setText(tr("正在用各台扫描对已保存地图独立定位；不发送运动命令。"))
        self._replay_timer.start()
        return True

    def _poll_replay(self):
        if self._replay_job is None or not self._replay_job[0].done():
            return
        future, epoch = self._replay_job
        self._replay_job = None
        self._replay_timer.stop()
        if epoch != self._replay_epoch:
            self.replay_button.setEnabled(self._bundle_pcd is not None)
            return
        try:
            robots = future.result()['robots']
        except Exception as exc:
            self._refresh()
            self.status_label.setText(tr("定位回放失败，不能规划：{detail}",detail=exc))
            return
        poses = {r['id']:(r['map_pose'][0], r['map_pose'][1], r['map_pose'][3])
                 for r in robots if r['status']=='confirmed' and r['pose_status']=='available'}
        self._use_observations([r['id'] for r in robots], poses)
        self.status_label.setText(tr("离线观测已重定位：{good}/{total} 台。仅供虚拟预演。",
                                     good=len(poses), total=len(robots)))

    def done(self, result):
        if self._fleet_replay is not None:
            self._fleet_replay.close()
        self._replay_epoch += 1
        self._replay_timer.stop()
        self._replay_job = None
        if self._replay_executor is not None:
            self._replay_executor.shutdown(wait=False,cancel_futures=True)
            self._replay_executor = None
        super().done(result)

    def load_file(self, path):
        try:
            raw = None
            if Path(path).suffix.lower() == '.go2map':
                from go2_map_localization import load_map_bundle
                bundle = load_map_bundle(path)
                grid, raw = bundle.nav, bundle.pcd_bytes
            else:
                grid = load_map(path)
        except (ValueError, OSError) as exc:
            self._replay_epoch += 1
            self.goal = None
            self._refresh()
            self.status_label.setText(tr("打开失败，保留原地图：{detail}", detail=exc))
            return False
        self.set_map(grid, pcd_bytes=raw)
        return True

    def save_file(self, path, *, pcd=None):
        try:
            suffix = Path(path).suffix.lower()
            if suffix == '.go2map':
                from go2_map_localization import save_map_bundle
                src = self._bundle_pcd if pcd is None else pcd
                if src is None:
                    raise ValueError(tr("便携地图包需要原始 PCD，不会从文件名自动查找。"))
                save_map_bundle(self.grid, src, path)
            elif suffix == '.json':
                save_map(self.grid, path)
            else:
                raise ValueError(tr("请选择 .json 或 .go2map 文件。"))
        except (ValueError, OSError) as exc:
            self.status_label.setText(tr("保存失败：{detail}", detail=exc))
            return False
        self.status_label.setText(tr("地图包已保存：{path}", path=path))
        return True

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("打开地图包"), "", "Maps (*.json *.go2map)")
        if path:
            self.load_file(path)

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("保存地图包"), "", "JSON (*.json);;Go2 map (*.go2map)")
        if path:
            pcd = None
            if Path(path).suffix.lower() == '.go2map' and self.grid.source_pcd and self._bundle_pcd is None:
                pcd, _ = QFileDialog.getOpenFileName(self, tr("选择与地图摘要匹配的原始 PCD"), "", "PCD (*.pcd)")
                if not pcd:
                    return
            self.save_file(path, pcd=pcd)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    dlg = OfflineNavDialog()
    if len(sys.argv) == 2:
        dlg.load_file(Path(sys.argv[1]))
    dlg.show()
    sys.exit(app.exec())
