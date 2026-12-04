"""Read-only Qt timeline for archived, simulated Go2 fleet shadow reports. No transport."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from i18n import tr
from offline_nav_dialog import OfflineMapCanvas
from offline_navigation import PlanResult


def load_fleet_archive(path):
    """Read both the verified map and its report in one worker operation."""
    from go2_site_replay import load_fleet_archive as load
    return load(path)


class _ReplayMapCanvas(OfflineMapCanvas):
    def __init__(self, parent):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setAccessibleName(tr("影子回放地图（只读）"))

    def clear_map(self):
        self.grid = None
        self._raster = QImage()
        self.set_overlay({}, None, None)

    def mousePressEvent(self, event):
        # In this viewer even the inherited goal-selection signal is disabled.
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.grid is None or self.result is None:
            return
        painter = QPainter(self)
        metrics = painter.fontMetrics()
        for name, xy in self.result.targets.items():
            anchor = self.to_screen(*xy)
            if not self.rect().contains(anchor.toPoint()):
                continue
            w = metrics.horizontalAdvance(name) + 8
            h = metrics.height() + 2
            left = min(max(0., anchor.x() + 7), max(0., self.width()-w))
            top = min(max(0., anchor.y() + 4), max(0., self.height()-h))
            rect = QRectF(left, top, w, h)
            painter.fillRect(rect, QColor(255, 255, 255, 228))
            painter.setPen(QColor("#25323a"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, name)


def _plain(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def _triplet(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        return None
    return tuple(value)


def _format(values):
    return "(" + ", ".join(f"{v:+.3f}" for v in values) + ")"


_PHASES = {"planned":"待确认", "running":"影子运行中", "stop_requested":"已请求停止",
           "stopped":"模拟已停止", "arrived":"模拟已到达", "stop_unconfirmed":"停稳未确认"}
_REASONS = {"tracking":"跟踪中", "feedback:clock_domain_mismatch":"反馈时钟启动代次不符",
            "team_observations_unsynchronized":"跨机观测不同步",
            "waiting_for_formation":"等待队形", "goal_reached_stop_requested":"已到达目标，等待停稳证据"}


def _explain(raw):
    return tr(_REASONS[raw]) if raw in _REASONS else raw or "—"


class FleetReplayDialog(QDialog):
    """One archive and tick at a time; never issue an intent to the SDK."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("编队影子证据回放"))
        self.resize(980, 760)
        self.report = None
        self._route = None
        self._closed = False
        self._pending = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="go2-fleet-archive")
        self.destroyed.connect(lambda _, pool=self._pool: pool.shutdown(wait=False, cancel_futures=True))
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(25)
        self._poll_timer.timeout.connect(self._poll)

        layout = QVBoxLayout(self)
        self.notice_label = _plain(tr("只读模拟回放：不连接设备、不发送运动指令；实机停稳未确认。"))
        self.notice_label.setStyleSheet("QLabel {font-weight: bold; padding: 6px;}")
        layout.addWidget(self.notice_label)
        controls = QHBoxLayout()
        self.load_button = QPushButton(tr("打开编队回放档案…"))
        self.load_button.clicked.connect(self._choose_file)
        controls.addWidget(self.load_button)
        controls.addStretch()
        self.canvas = _ReplayMapCanvas(self)
        for text, action in (("旋转", self.canvas.rotate_view), ("放大", lambda: self.canvas.zoom_view(1.25)),
                             ("缩小", lambda: self.canvas.zoom_view(.8)), ("重置视图", self.canvas.reset_view)):
            button = QPushButton(tr(text))
            button.clicked.connect(action)
            controls.addWidget(button)
        layout.addLayout(controls)
        self.status_label = _plain(tr("尚未载入回放档案"))
        layout.addWidget(self.status_label)
        layout.addWidget(self.canvas, 3)
        layout.addWidget(_plain(tr("线为规划路径，叉为目标，圆点仅代表本帧有证据的地图位置。")))

        navigation = QHBoxLayout()
        self.previous_button = QPushButton(tr("上一帧"))
        self.next_button = QPushButton(tr("下一帧"))
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName(tr("回放帧"))
        self.previous_button.clicked.connect(lambda: self.timeline.setValue(self.timeline.value()-1))
        self.next_button.clicked.connect(lambda: self.timeline.setValue(self.timeline.value()+1))
        self.timeline.valueChanged.connect(self._show_tick)
        for widget in (self.previous_button, self.timeline, self.next_button):
            navigation.addWidget(widget, 1 if widget is self.timeline else 0)
        layout.addLayout(navigation)

        self.phase_label = _plain()
        layout.addWidget(self.phase_label)
        self.detail_table = QTableWidget(0, 5)
        self.detail_table.setAccessibleName(tr("逐机回放证据"))
        self.detail_table.setHorizontalHeaderLabels([tr(s) for s in (
            "设备", "地图位姿（m, m, rad）", "影子意图（m/s, m/s, rad/s）", "原因", "证据记录")])
        self.detail_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detail_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.detail_table.verticalHeader().setVisible(False)
        header = self.detail_table.horizontalHeader()
        for col in (0, 1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        layout.addWidget(self.detail_table, 2)
        self._clear()

    def _clear(self):
        self.report = self._route = None
        self.canvas.clear_map()
        self.detail_table.setRowCount(0)
        self.phase_label.clear()
        self.phase_label.setToolTip("")
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.timeline.setEnabled(False)
        self.timeline.setRange(0, 0)

    def _choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("打开编队回放档案…"), "", "JSON (*.json)")
        if path:
            self.load_file(path)

    def load_file(self, path):
        if self._closed:
            return
        if self._pending is not None:
            self._pending[0].cancel()
        self._clear()
        self.status_label.setText(tr("正在验证回放档案：{name}", name=Path(path).name))
        self._pending = self._pool.submit(load_fleet_archive, path), Path(path).name
        self._poll_timer.start()

    def _poll(self):
        # Only the active future is observed; workers never hold or update a widget.
        if self._closed or self._pending is None:
            return
        future, name = self._pending
        if not future.done():
            return
        self._pending = None
        self._poll_timer.stop()
        try:
            report, grid = future.result()
            review = report["review"]
            if (report["motion_authorized"] is not False or review["physical_stop"] != "unconfirmed"
                    or review["transport_calls"] != 0 or not review["ticks"]):
                raise ValueError("expected a read-only fleet shadow report")
            self._route = PlanResult(True, "archived", paths=review["paths"], targets=review["targets"])
            self.canvas.set_map(grid)
            self.canvas.reset_view()
            self.report = report
            self.timeline.setRange(0, len(review["ticks"])-1)
            self.timeline.setValue(0)
            self.timeline.setEnabled(True)
            self.status_label.setText(tr("已载入：{name} · 地图 {map_id} · 领航 {leader}",
                                         name=name, map_id=grid.map_id, leader=review["leader"]))
            self._show_tick(0)
        except Exception as exc:
            self._clear()
            self.status_label.setText(tr("回放载入失败：{error}", error=str(exc)[:500]))

    def _show_tick(self, index):
        if self.report is None:
            return
        review = self.report["review"]
        rows = review["ticks"]
        tick = rows[index]
        self.previous_button.setEnabled(index > 0)
        self.next_button.setEnabled(index+1 < len(rows))
        halted_at = review.get("halted_at_ns")
        halted = halted_at is not None and tick["now_ns"] >= halted_at
        phase = tick["phase"]
        phase_text = f'{tr(_PHASES[phase])} [{phase}]' if phase in _PHASES else phase
        reason_text = _explain(tick["reason"])
        if tick["reason"] in _REASONS:
            reason_text += f' [{tick["reason"]}]'
        self.phase_label.setText(tr("帧 {frame}/{total} · 时间 {time} ns · 阶段 {phase} · 原因 {reason} · 关联设备 {robot}",
                                    frame=index+1, total=len(rows), time=tick["now_ns"],
                                    phase=phase_text, reason=reason_text, robot=tick["robot"] or "—"))
        self.phase_label.setToolTip(f'{phase}: {tick["reason"] or "—"}')
        cause_tick = next((t for t in rows if t["now_ns"] == halted_at), {}) if halted else {}
        poses = {}
        names = list(review["paths"])
        self.detail_table.setRowCount(len(names))
        for row_number, name in enumerate(names):
            obs = tick["observations"].get(name, {})
            pose = _triplet(obs.get("map_pose"))
            if pose is not None:
                poses[name] = pose[:2]
            twist = _triplet(tick["shadow_intents"].get(name))
            local_reason = obs.get("reason")
            if local_reason:
                reason = _explain(local_reason)
            elif halted and name != tick["robot"] and tick["robot"] is not None:
                reason = tr("本机证据有效；整队暂停")
            elif (halted and tick["now_ns"] > halted_at
                  and cause_tick.get("observations",{}).get(name,{}).get("reason")):
                reason = tr("本帧证据已恢复；旧任务保持停止")
            else:
                reason = _explain(tick["reason"])
            evidence = []
            for role in ("feedback", "avoidance", "obstacle", "channel"):
                ref = obs.get("records", {}).get(role) or {}
                evidence.append(f"{role}: {ref.get('id') or '—'}")
            bounds = (obs.get("ground_bounds_ns") or {}).get("capture")
            if bounds:
                evidence.append(tr("地面采时：[{lo}, {hi}] ns", lo=bounds[0], hi=bounds[1]))
            stop = review["stop_evidence"].get(name, {})
            receipt = stop.get("confirmed_on_receipt_ns")
            if (stop.get("measurement_result") == "stable_in_recording" and type(receipt) is int
                    and receipt <= tick["now_ns"]):
                evidence.append(tr("模拟记录内已稳定"))
            cells = (name, _format(pose) if pose is not None else tr("定位未确认"),
                     _format(twist) if twist is not None else "—", reason, "\n".join(evidence))
            for col, text in enumerate(cells):
                item = QTableWidgetItem(str(text))
                if col == 3:
                    item.setToolTip(f'{text}\nlocal: {local_reason or "—"}\n'
                                    f'group: {tick["reason"] or "—"}')
                else:
                    item.setToolTip(str(text))
                self.detail_table.setItem(row_number, col, item)
        self.detail_table.resizeRowsToContents()
        self.canvas.set_overlay(poses, self._route.targets.get(review["leader"]), self._route)

    def _retire(self):
        if not self._closed:
            self._closed = True
            self._poll_timer.stop()
            if self._pending is not None:
                self._pending[0].cancel()
                self._pending = None
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._clear()

    def done(self, code):
        self._retire()
        super().done(code)

    def closeEvent(self, event):
        self._retire()
        super().closeEvent(event)
