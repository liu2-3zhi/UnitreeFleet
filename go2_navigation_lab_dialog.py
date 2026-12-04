"""Virtual-only Qt execution lab: entering the view never arms or starts motion."""
import math

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPolygonF
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout,
                             QHeaderView, QLabel, QPushButton, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)

from go2_formation_route import plan_oriented_formation
from go2_navigation_lab import NavigationLab
from i18n import tr
from offline_nav_dialog import OfflineMapCanvas, _CELL_LABELS, _REASONS, _ROBOT_COLORS, _pen


_PHASES = {
    'planned': '等待明确开始', 'running': '虚拟运行中', 'stop_requested': '已请求停止，等待停稳反馈',
    'arrived': '已到达并停稳', 'stopped': '已确认停稳', 'stop_unconfirmed': '停稳未确认',
}
_FAULTS = {
    'missing_ground': '地面缺测', 'drop': '地面落差', 'obstacle': '前方障碍',
    'disconnect': '模拟失联', 'localization_lost': '模拟定位丢失',
}
_MESSAGES = {
    'needs_confirmation': '准备就绪，尚未开始', 'tracking': '正在跟踪同步路径',
    'waiting_for_formation': '领航等待队员跟上', 'goal_reached_stop_requested': '已接近目标，需持续停稳反馈',
    'measured_arrival': '位置、航向和停稳反馈已满足条件', 'cancelled': '操作员停止模拟任务',
    'manual_takeover': '操作员模拟接管', 'disconnected': '成员失联',
    'localization_unconfirmed': '成员定位未确认', 'obstacle_or_unknown': '障碍或障碍状态未知',
    'terrain:drop': '检测到虚拟地面落差', 'terrain:rise': '检测到虚拟凸起',
    'terrain:missing_ground': '缺少扫掠范围内的地面回波', 'arrival_not_verified': '到达未获反馈确认',
    'body_separation': '机器人间距不足', 'lab_time_limit': '达到虚拟运行上限',
    'braking_separation': '成员刹停范围可能重叠',
    'session_changed': '设备连接或里程计会话已变化',
    'avoidance_stale_or_wrong_session': '避障回读过期或不属于当前连接',
}


def _label(text=''):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def _point_text(p):
    return f'({p[0]:.2f}, {p[1]:.2f})' if p is not None else '—'


class _LabCanvas(OfflineMapCanvas):
    """Reuse the map's exact camera; world-coordinate paths survive view scaling."""
    def __init__(self, nav, poses, route, goal):
        super().__init__()
        self.set_map(nav)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setAccessibleName(tr('虚拟编队执行地图'))
        self.starts = dict(poses)
        self.current = dict(poses)
        self.targets = route.targets
        self.goal = (goal if goal is not None and route.reason != 'invalid_goal'
                     and nav.world_to_cell(*goal) is not None else None)
        self.lines, self.traces, self.trace_lines = {}, {}, {}
        for name, pose in self.starts.items():
            path = route.paths.get(name)
            if path:
                line = QPainterPath(QPointF(*path[0]))
                for p in path[1:]:
                    line.lineTo(*p)
                self.lines[name] = line
            self.traces[name] = [pose[:2]]
            self.trace_lines[name] = QPainterPath(QPointF(*pose[:2]))

    def set_poses(self, poses):
        self.current = dict(poses)
        for n, pose in poses.items():
            if math.dist(self.traces[n][-1], pose[:2]) >= .003:
                self.traces[n].append(pose[:2])
                self.trace_lines[n].lineTo(*pose[:2])
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, (name, start) in enumerate(self.starts.items()):
            color = _ROBOT_COLORS[i % len(_ROBOT_COLORS)]
            painter.save()
            painter.setTransform(self._camera())
            # Filled arrow brushes must not leak into the next member's open polyline.
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pen = _pen(color, 1.6)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            if name in self.lines:
                painter.drawPath(self.lines[name])
            painter.setPen(_pen(color, 3))
            painter.drawPath(self.trace_lines[name])
            painter.restore()
            p = self.to_screen(*start[:2])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(_pen(color, 1.6))
            painter.drawRect(QRectF(p.x()-4.5, p.y()-4.5, 9., 9.))
            if name in self.targets:
                t = self.to_screen(*self.targets[name])
                painter.setPen(_pen(color, 2.2))
                painter.drawLine(t+QPointF(-5,-5), t+QPointF(5,5))
                painter.drawLine(t+QPointF(-5,5), t+QPointF(5,-5))
            x, y, yaw = self.current[name]
            pos = self.to_screen(x, y)
            ahead = self.to_screen(x+math.cos(yaw), y+math.sin(yaw)) - pos
            unit = ahead / max(1e-8, math.hypot(ahead.x(), ahead.y()))
            side = QPointF(-unit.y(), unit.x())
            arrow = QPolygonF([pos+10.*unit, pos-6.*unit+5.*side, pos-6.*unit-5.*side])
            painter.setPen(_pen('#ffffff', 1.4))
            painter.setBrush(QColor(color))
            painter.drawPolygon(arrow)
            painter.setPen(_pen(color))
            painter.drawText(pos+QPointF(10,-8), name)


class NavigationLabDialog(QDialog):
    """One immutable planner snapshot, one virtual run, no real-robot controls."""

    def __init__(self, parent=None, *, nav, poses, leader, goal):
        super().__init__(parent)
        self.setWindowTitle(tr('转向编队虚拟执行'))
        self.resize(970, 735)
        self.route = plan_oriented_formation(nav, poses, leader, goal)
        self.lab = NavigationLab(nav, self.route, leader, poses) if self.route.ok else None
        self._leader = leader
        # Planner has already rejected bad poses: never project invalid coordinates
        # on a failed preview. Show the remaining valid members if available.
        self._poses = {n:tuple(p) for n,p in poses.items() if isinstance(n,str)
                       and isinstance(p,(tuple,list)) and len(p)==3 and all(
                           isinstance(v,(float,int)) and math.isfinite(v) for v in p)}
        self._faults = {}
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._advance)

        box = QVBoxLayout(self)
        title = _label(tr('转向编队虚拟执行'))
        font = title.font(); font.setPointSize(font.pointSize()+4); font.setBold(True);title.setFont(font)
        box.addWidget(title)
        box.addWidget(_label(tr('仅驱动虚拟机，不连接真实机器人。地图点击不会启动任务。')))
        self.canvas = _LabCanvas(nav, self._poses, self.route, goal)
        box.addWidget(self.canvas, 1)
        box.addWidget(_label(tr('□ 起点   × 目标   ▲ 当前位置与朝向   虚线：计划   实线：实际模拟轨迹')))
        self.status_label = _label()
        self.status_label.setAccessibleName(tr('任务状态'))
        box.addWidget(self.status_label)

        self.members = QTableWidget(len(self._poses), 5)
        self.members.setAccessibleName(tr('虚拟机位姿'))
        self.members.setHorizontalHeaderLabels([tr(s) for s in
                                               ('虚拟机', '起点 (m)', '当前位置 (m)', '目标 (m)', '当前航向')])
        self.members.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.members.verticalHeader().hide()
        self.members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.members.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.members.setAlternatingRowColors(True)
        self.members.setFixedHeight(min(185, 34+31*max(1,len(self._poses))))
        for row,n in enumerate(self._poses):
            data = [tr('{name}（领航）', name=n) if n==leader else n, _point_text(self._poses[n]),
                    '', _point_text(self.route.targets.get(n)), '']
            for col,value in enumerate(data):
                self.members.setItem(row,col,QTableWidgetItem(value))
        box.addWidget(self.members)

        def button(row, text, action):
            b = QPushButton(tr(text))
            b.setAutoDefault(False)
            b.clicked.connect(action);row.addWidget(b)
            return b

        actions = QHBoxLayout(); box.addLayout(actions)
        self.start_button = button(actions, '确认开始本次模拟', self._start)
        self.stop_button = button(actions, '停止模拟', lambda: self._cancel('cancelled'))
        self.takeover_button = button(actions, '模拟手动接管', lambda: self._cancel('manual_takeover'))
        actions.addStretch()
        self.close_button = button(actions, '关闭', self.reject)

        faults = QHBoxLayout(); box.addLayout(faults)
        faults.addWidget(_label(tr('虚拟故障')))
        self.robot_box = QComboBox(); self.robot_box.addItems(list(self._poses))
        self.robot_box.setAccessibleName(tr('故障成员'));faults.addWidget(self.robot_box)
        self.fault_box = QComboBox()
        for key, title in _FAULTS.items():self.fault_box.addItem(tr(title),key)
        self.fault_box.setAccessibleName(tr('故障类型'));faults.addWidget(self.fault_box)
        self.inject_button = button(faults,'注入故障',self._inject)
        self.clear_button = button(faults,'清除此成员故障',self._clear)
        faults.addStretch()
        self.fault_label = _label()
        box.addWidget(self.fault_label)
        self._refresh()

    def _start(self):
        if self.lab is not None and self.lab.last.phase=='planned':
            self.lab.start()
            if not self.lab.done:self.timer.start()
            self._refresh()

    def _advance(self):
        if self.lab is not None and not self.lab.done and self.lab.last.phase!='planned':
            self.lab.advance(.1)
            self._refresh()

    def _cancel(self, reason):
        if self.lab is not None and self.lab.last.phase=='running':
            self.lab.cancel(reason)
            self._refresh()

    def _inject(self):
        if self.lab is not None and not self.lab.done:
            n = self.robot_box.currentText()
            kind = self.fault_box.currentData()
            self.lab.inject(n, kind)
            self._faults[n] = kind
            self._refresh()

    def _clear(self):
        if self.lab is not None:
            n = self.robot_box.currentText()
            self.lab.inject(n, 'clear')
            self._faults.pop(n, None)
            self._refresh()

    def _refresh(self):
        if self.lab is None:
            phase='blocked'
            reason=(tr('当前有限搜索未找到安全队形路径') if self.route.reason in ('no_path','formation_no_path') else
                    tr(_REASONS.get(self.route.reason,'不能预演')))
            details=[tr('未生成转向编队路径'), self.route.robot, reason]
            if self.route.cell_kind:
                details += [tr(_CELL_LABELS.get(self.route.cell_kind,'未知'))]
            if self.route.cell:
                details += [tr('格 ({x}, {y})',x=self.route.cell[0],y=self.route.cell[1])]
            status=' · '.join(str(v) for v in details if v)
            self.timer.stop()
            current=self._poses
        else:
            s=self.lab.last; phase=s.phase;current=self.lab.poses
            self.canvas.set_poses(current)
            if self.lab.done:self.timer.stop()
            why = tr(_MESSAGES.get(s.reason,s.reason))
            if s.reason.startswith(('map_obstruction:', 'braking_map_obstruction:')):
                kind=s.reason.split(':',1)[1]
                why=tr(_CELL_LABELS.get(kind,'未知'))
                if s.reason.startswith('braking_'):
                    why=tr('刹停范围可能进入不可通行区域：{area}',area=why)
            detail=' · '.join(str(v) for v in (s.robot,why) if v)
            number = min(s.total,s.waypoint+1)
            status=tr('{phase} · {detail} · 路点 {index}/{total} · 模拟 {time:.1f} s',
                      phase=tr(_PHASES[phase]),detail=detail,index=number,total=s.total,time=self.lab.elapsed)
        color = ('#733809','#fff0ce') if phase in ('stop_requested','stop_unconfirmed','blocked') else (
                ('#1f5a41','#e4f2e8') if phase=='arrived' else ('#264a62','#e7eff5'))
        self.status_label.setStyleSheet(f'color:{color[0]}; background:{color[1]}; padding:7px; font-weight:bold;')
        self.status_label.setText(status)
        for i,n in enumerate(self._poses):
            pose=current[n]
            self.members.item(i,2).setText(_point_text(pose))
            self.members.item(i,4).setText(f'{math.degrees(math.remainder(pose[2],math.tau)):.1f}°')
        self.start_button.setEnabled(phase=='planned')
        self.stop_button.setEnabled(phase=='running')
        self.takeover_button.setEnabled(phase=='running')
        self.inject_button.setEnabled(phase in ('planned','running','stop_requested'))
        self.clear_button.setEnabled(bool(self._faults))
        active='; '.join(f'{n}: {tr(_FAULTS[k])}' for n,k in self._faults.items())
        notice = (tr('已注入：{faults}。清除后不会自动恢复任务。',faults=active)
                  if active else tr('当前无注入故障；停止的任务不会自动恢复。'))
        if phase == 'stop_unconfirmed' or any(k in ('disconnect','localization_lost')
                                             for k in self._faults.values()):
            notice += ' ' + tr('画面位置是仿真真值，不是失联设备的反馈。')
        self.fault_label.setText(notice)

    def done(self, result):
        self.timer.stop()
        if self.lab is not None and self.lab.last.phase=='running':
            self.lab.cancel('cancelled')
        super().done(result)
