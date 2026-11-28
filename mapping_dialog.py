"""Qt workflow for manual LiDAR capture and offline 3D inspection."""

from __future__ import annotations

from concurrent.futures import Future
import math
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QDoubleSpinBox,
    QHeaderView,
    QCheckBox,
    QVBoxLayout,
)

from i18n import tr
from lidar_mapping import PointCloudMap, synthetic_demo
from mapping_viewer import open_point_cloud_viewer
from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED


class MappingDialog(QDialog):
    """Non-modal capture window so the operator can keep using movement controls."""

    def __init__(self, manager, selected_robot_id: Optional[str] = None,
                 parent=None, selected_robot_ids=None):
        super().__init__(parent)
        self._mgr = manager
        initial_ids = list(selected_robot_ids or [])
        if selected_robot_id and selected_robot_id not in initial_ids:
            initial_ids.insert(0, selected_robot_id)
        self._requested_robot_ids = set(initial_ids)
        self._select_all_by_default = not bool(initial_ids)
        self._selected_robot_id = selected_robot_id
        self._selected_robot_ids = set(initial_ids)
        self._map: Optional[PointCloudMap] = None
        self._active_robot_id: Optional[str] = None
        self._active_robot_ids: set[str] = set()
        self._operation: Optional[Future] = None
        self._operations: dict[str, Future] = {}
        self._operation_kind: dict[str, str] = {}
        self._poses: dict[str, tuple[float, float, float, float]] = {}
        self._target_rows: dict[str, dict] = {}
        self._stopping = False
        self._operation_timer = QTimer(self)
        self._operation_timer.setInterval(50)
        self._operation_timer.timeout.connect(self._poll_operation)
        self.setWindowTitle(tr("三维建图"))
        self.setMinimumWidth(500)
        self.setModal(False)
        self._build_ui()
        self._mgr.lidar_capture_status.connect(self._on_capture_status)
        self._mgr.lidar_capture_frame.connect(self._on_capture_frame)
        self._mgr.robot_status_changed.connect(self._refresh_targets)
        updated_signal = getattr(self._mgr, "robot_updated", None)
        if updated_signal is not None:
            updated_signal.connect(self._refresh_targets)
        self._mgr.robot_removed.connect(self._refresh_targets)
        self._refresh_targets()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        root.addWidget(QLabel(tr("采集设备（可多选）")))
        self._target_table = QTableWidget(0, 6)
        self._target_table.setHorizontalHeaderLabels(
            [tr("采集"), tr("设备"), tr("X (m)"), tr("Y (m)"),
             tr("Z (m)"), tr("偏航 (°)")])
        self._target_table.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection)
        self._target_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._target_table.verticalHeader().setVisible(False)
        self._target_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch)
        for column in (0, 2, 3, 4, 5):
            self._target_table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents)
        self._target_table.setMinimumHeight(90)
        root.addWidget(self._target_table)

        # Kept as a compatibility alias for older callers and tests.  The table
        # is the visible multi-device selector.
        self._target_combo = QComboBox()
        self._target_combo.setVisible(False)
        root.addWidget(self._target_combo)
        hint = QLabel(tr("各设备坐标会转换到同一张地图，默认偏移为 0。"))
        hint.setStyleSheet("color:#a6adc8; font-size:11px;")
        root.addWidget(hint)

        controls = QHBoxLayout()
        self._start_btn = QPushButton(tr("开始采集"))
        self._start_btn.clicked.connect(self._start_capture)
        self._stop_btn = QPushButton(tr("停止采集"))
        self._stop_btn.clicked.connect(self._stop_capture)
        self._stop_btn.setEnabled(False)
        controls.addWidget(self._start_btn)
        controls.addWidget(self._stop_btn)
        controls.addStretch()
        root.addLayout(controls)

        offline = QHBoxLayout()
        self._demo_btn = QPushButton(tr("加载离线示例"))
        self._demo_btn.clicked.connect(self._load_demo)
        self._import_btn = QPushButton(tr("导入 PCD"))
        self._import_btn.clicked.connect(self._import_pcd)
        offline.addWidget(self._demo_btn)
        offline.addWidget(self._import_btn)
        offline.addStretch()
        root.addLayout(offline)

        output = QHBoxLayout()
        self._view_btn = QPushButton(tr("打开三维视图"))
        self._view_btn.clicked.connect(self._open_viewer)
        self._export_btn = QPushButton(tr("导出 PCD"))
        self._export_btn.clicked.connect(self._export_pcd)
        output.addWidget(self._view_btn)
        output.addWidget(self._export_btn)
        output.addStretch()
        root.addLayout(output)

        self._stats = QLabel(tr("尚未加载点云"))
        self._stats.setWordWrap(True)
        self._stats.setStyleSheet("color:#89b4fa;")
        root.addWidget(self._stats)
        self._status = QLabel()
        self._status.setWordWrap(True)
        root.addWidget(self._status)
        root.addStretch()

    def select_robot(self, robot_id: Optional[str]):
        self.select_robots([robot_id] if robot_id else [])

    def select_robots(self, robot_ids):
        if not self._active_robot_ids:
            self._requested_robot_ids = set(robot_ids or [])
            self._select_all_by_default = False
            self._selected_robot_ids = set(robot_ids or [])
            self._selected_robot_id = next(iter(robot_ids or []), None)
            self._refresh_targets()

    def _refresh_targets(self):
        if self._active_robot_id is not None:
            return
        previous = set(self._selected_robot_ids)
        select_all = self._select_all_by_default
        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        self._target_table.setRowCount(0)
        self._target_rows.clear()
        candidates = [
            robot for robot in self._mgr.robots.values()
            if robot.robot_type == ROBOT_TYPE_GO2 and robot.status == STATUS_CONNECTED
        ]
        for robot in candidates:
            self._target_combo.addItem(robot.display_name, robot.id)
            row = self._target_table.rowCount()
            self._target_table.insertRow(row)
            checkbox = QCheckBox()
            checkbox.setChecked(robot.id in previous or select_all)
            checkbox.stateChanged.connect(
                lambda state, rid=robot.id: self._target_checkbox_changed(rid, state))
            self._target_table.setCellWidget(row, 0, checkbox)
            name_item = QTableWidgetItem(robot.display_name)
            name_item.setData(Qt.ItemDataRole.UserRole, robot.id)
            self._target_table.setItem(row, 1, name_item)
            controls = {}
            for column in (2, 3, 4):
                spin = QDoubleSpinBox()
                spin.setRange(-100.0, 100.0)
                spin.setDecimals(3)
                spin.setSingleStep(0.1)
                spin.setSuffix(" m")
                spin.setValue(self._poses.get(robot.id, (0, 0, 0, 0))[column - 2])
                self._target_table.setCellWidget(row, column, spin)
                controls[column] = spin
            yaw = QDoubleSpinBox()
            yaw.setRange(-180.0, 180.0)
            yaw.setDecimals(1)
            yaw.setSingleStep(5.0)
            yaw.setSuffix(" °")
            yaw.setValue(math.degrees(self._poses.get(robot.id, (0, 0, 0, 0))[3]))
            self._target_table.setCellWidget(row, 5, yaw)
            controls[5] = yaw
            controls[0] = checkbox
            self._target_rows[robot.id] = controls
        self._target_combo.blockSignals(False)
        if self._selected_robot_id:
            index = self._target_combo.findData(self._selected_robot_id)
            if index >= 0:
                self._target_combo.setCurrentIndex(index)
        self._selected_robot_ids = {
            rid for rid, controls in self._target_rows.items()
            if controls[0].isChecked()
        }
        if candidates:
            self._select_all_by_default = False
        self._selected_robot_id = next(iter(self._selected_robot_ids), None)
        self._start_btn.setEnabled(bool(self._selected_robot_ids))

    def _target_checkbox_changed(self, robot_id: str, state: int):
        if self._active_robot_ids:
            return
        if state:
            self._selected_robot_ids.add(robot_id)
            self._selected_robot_id = robot_id
        else:
            self._selected_robot_ids.discard(robot_id)
            if self._selected_robot_id == robot_id:
                self._selected_robot_id = next(iter(self._selected_robot_ids), None)
        self._start_btn.setEnabled(bool(self._selected_robot_ids))

    def _start_capture(self):
        if self._active_robot_ids:
            return
        robot_ids = [rid for rid, controls in self._target_rows.items()
                     if controls[0].isChecked()]
        if not robot_ids and self._target_combo.currentData():
            robot_ids = [self._target_combo.currentData()]
        if not robot_ids:
            return
        self._map = PointCloudMap(voxel_size=0.05)
        self._active_robot_ids = set(robot_ids)
        self._active_robot_id = robot_ids[0]
        self._operations.clear()
        self._operation_kind.clear()
        for robot_id in robot_ids:
            controls = self._target_rows.get(robot_id, {})
            pose = (
                controls.get(2).value() if controls.get(2) else 0.0,
                controls.get(3).value() if controls.get(3) else 0.0,
                controls.get(4).value() if controls.get(4) else 0.0,
                math.radians(controls.get(5).value()) if controls.get(5) else 0.0,
            )
            self._poses[robot_id] = pose
            future = (self._mgr.start_lidar_capture(robot_id, self._map)
                      if pose == (0.0, 0.0, 0.0, 0.0)
                      else self._mgr.start_lidar_capture(robot_id, self._map, pose))
            self._operations[robot_id] = future
            self._operation_kind[robot_id] = "start"
        self._target_table.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._demo_btn.setEnabled(False)
        self._import_btn.setEnabled(False)
        self._stats.setText(tr("尚未接收点云"))
        self._status.setText(tr("正在启动雷达采集…"))
        self._watch_future(next(iter(self._operations.values())))

    def _stop_capture(self):
        if not self._active_robot_ids or self._stopping:
            return
        self._stopping = True
        self._stop_btn.setEnabled(False)
        self._status.setText(tr("正在停止雷达采集…"))
        for robot_id in tuple(self._active_robot_ids):
            future = self._mgr.stop_lidar_capture(robot_id)
            self._operations[robot_id] = future
            self._operation_kind[robot_id] = "stop"
        self._watch_future(next(iter(self._operations.values())))

    def _watch_future(self, future: Future):
        self._operation = future
        self._operation_timer.start()

    def _poll_operation(self):
        if not self._operations:
            self._operation_timer.stop()
            return
        failures = []
        completed = []
        for robot_id, future in tuple(self._operations.items()):
            if not future.done():
                continue
            completed.append(robot_id)
            operation_kind = self._operation_kind.get(robot_id)
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{robot_id}: {exc}")
                if operation_kind == "start":
                    self._active_robot_ids.discard(robot_id)
            if operation_kind == "stop":
                self._active_robot_ids.discard(robot_id)
            else:
                self._operation_kind[robot_id] = "running"
        for robot_id in completed:
            self._operations.pop(robot_id, None)
        if self._operations:
            return
        self._operation = None
        self._operation_timer.stop()
        if failures and self._stopping:
            self._stopping = False
            self._stop_btn.setEnabled(True)
            self._status.setText(tr("停止部分采集失败：{msg}", msg="；".join(failures)))
            return
        if failures and not self._stopping:
            if self._active_robot_ids:
                self._operation = None
                self._operation_timer.stop()
                self._stop_btn.setEnabled(True)
                self._status.setText(tr("部分设备启动失败：{msg}",
                                        msg="；".join(failures)))
            else:
                self._finish_capture(tr("启动采集失败：{msg}", msg="；".join(failures)))
        elif self._stopping:
            self._finish_capture(tr("采集已停止，可以打开三维视图或导出 PCD"))

    def _finish_capture(self, message: str):
        self._active_robot_id = None
        self._active_robot_ids.clear()
        self._stopping = False
        self._operation = None
        self._operations.clear()
        self._operation_kind.clear()
        self._operation_timer.stop()
        self._target_table.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._demo_btn.setEnabled(True)
        self._import_btn.setEnabled(True)
        self._status.setText(message)
        self._refresh_targets()

    def _on_capture_status(self, robot_id: str, point_map: PointCloudMap, running: bool, message: str):
        if robot_id not in self._active_robot_ids or point_map is not self._map:
            return
        if not running:
            self._active_robot_ids.discard(robot_id)
            self._operations.pop(robot_id, None)
            self._operation_kind.pop(robot_id, None)
            if self._active_robot_ids:
                self._status.setText(tr("{robot} 已停止，其他设备仍在采集",
                                        robot=robot_id))
            else:
                self._finish_capture(message)
        elif not self._stopping:
            self._status.setText(message)

    def _on_capture_frame(self, robot_id: str, point_map: PointCloudMap,
                          frame_points: int, accumulated_points: int):
        if robot_id not in self._active_robot_ids or point_map is not self._map:
            return
        active = len(self._active_robot_ids)
        self._stats.setText(tr("{n} 台设备采集中，当前帧 {frame} 点，累计地图 {total} 点",
                               n=active, frame=frame_points, total=accumulated_points))
        if self._map is not None and self._map.stats()["cap_reached"]:
            self._status.setText(tr("采集已达到点数上限 {limit}，后续点未写入",
                                    limit=self._map.max_points))

    def _target_changed(self):
        """Compatibility hook for callers that used the old combo selector."""
        if not self._active_robot_ids and self._target_combo.currentData():
            self._selected_robot_ids = {self._target_combo.currentData()}
            self._selected_robot_id = self._target_combo.currentData()
            self._start_btn.setEnabled(True)

    def _load_demo(self):
        self._map = PointCloudMap(voxel_size=0.08, points=synthetic_demo(2600, seed=7))
        self._stats.setText(tr("已加载离线示例，共 {n} 点", n=self._map.point_count))
        self._status.setText(tr("离线示例用于没有实机时检查三维视图和导出流程"))

    def _import_pcd(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("导入 PCD"), "", "PCD (*.pcd);;All files (*)")
        if not path:
            return
        try:
            self._map = PointCloudMap.from_pcd(path, voxel_size=None, max_points=None)
        except Exception as exc:
            QMessageBox.warning(self, tr("导入失败"), str(exc))
            return
        self._stats.setText(tr("已导入 {name}，共 {n} 点", name=Path(path).name, n=self._map.point_count))
        self._status.setText(tr("PCD 已加载"))

    def _current_points(self) -> Optional[np.ndarray]:
        if self._map is not None:
            return self._map.snapshot(max_points=100000)
        return None

    def _open_viewer(self):
        points = self._current_points()
        if points is None or len(points) == 0:
            QMessageBox.information(self, tr("没有点云"), tr("请先开始采集、加载离线示例或导入 PCD。"))
            return
        try:
            open_point_cloud_viewer(points, title=tr("三维点云"), parent=self)
        except Exception as exc:
            QMessageBox.warning(self, tr("打开三维视图失败"), str(exc))
            return
        self._status.setText(tr("三维视图已打开，可拖拽旋转、滚轮缩放"))

    def _export_pcd(self):
        if self._map is None or self._map.point_count == 0:
            QMessageBox.information(self, tr("没有点云"), tr("请先开始采集、加载离线示例或导入 PCD。"))
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 PCD"), "unitree_map.pcd", "PCD (*.pcd)")
        if not path:
            return
        try:
            self._map.export_pcd(path)
        except Exception as exc:
            QMessageBox.warning(self, tr("导出失败"), str(exc))
            return
        self._status.setText(tr("PCD 已导出：{name}", name=Path(path).name))

    def done(self, result: int):
        self._stop_capture()
        super().done(result)
