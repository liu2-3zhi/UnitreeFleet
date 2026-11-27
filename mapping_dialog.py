"""Qt workflow for manual LiDAR capture and offline 3D inspection."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from i18n import tr
from lidar_mapping import PointCloudMap, synthetic_demo
from mapping_viewer import open_point_cloud_viewer
from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED

class MappingDialog(QDialog):
    """Non-modal capture window so the operator can keep using movement controls."""

    _operation_done = pyqtSignal(str, bool, str)

    def __init__(self, manager, selected_robot_id: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._mgr = manager
        self._selected_robot_id = selected_robot_id
        self._map: Optional[PointCloudMap] = None
        self._active_robot_id: Optional[str] = None
        self._closing = False
        self.setWindowTitle(tr("三维建图"))
        self.setMinimumWidth(500)
        self.setModal(False)
        self._build_ui()
        self._mgr.lidar_capture_status.connect(self._on_capture_status)
        self._mgr.lidar_capture_frame.connect(self._on_capture_frame)
        self._operation_done.connect(self._on_operation_done)
        self._refresh_targets()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        form = QFormLayout()
        self._target_combo = QComboBox()
        self._target_combo.currentIndexChanged.connect(self._target_changed)
        form.addRow(QLabel(tr("采集设备")), self._target_combo)
        root.addLayout(form)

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

    def _refresh_targets(self):
        previous = self._selected_robot_id
        self._target_combo.blockSignals(True)
        self._target_combo.clear()
        candidates = [
            robot for robot in self._mgr.robots.values()
            if robot.robot_type == ROBOT_TYPE_GO2 and robot.status == STATUS_CONNECTED
        ]
        for robot in candidates:
            self._target_combo.addItem(robot.display_name, robot.id)
        self._target_combo.blockSignals(False)
        if previous:
            index = self._target_combo.findData(previous)
            if index >= 0:
                self._target_combo.setCurrentIndex(index)
        self._target_changed()

    def _target_changed(self):
        if self._active_robot_id:
            return
        self._selected_robot_id = self._target_combo.currentData()
        self._start_btn.setEnabled(bool(self._selected_robot_id))

    def _start_capture(self):
        robot_id = self._target_combo.currentData()
        if not robot_id or self._active_robot_id:
            return
        self._map = PointCloudMap(voxel_size=0.05)
        self._active_robot_id = robot_id
        self._target_combo.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._demo_btn.setEnabled(False)
        self._import_btn.setEnabled(False)
        self._status.setText(tr("正在启动雷达采集…"))
        future = self._mgr.start_lidar_capture(robot_id, self._map)
        self._watch_future(future, "start")

    def _stop_capture(self):
        robot_id = self._active_robot_id
        if not robot_id:
            return
        self._stop_btn.setEnabled(False)
        self._status.setText(tr("正在停止雷达采集…"))
        self._watch_future(self._mgr.stop_lidar_capture(robot_id), "stop")

    def _watch_future(self, future: Future, operation: str):
        def done(completed: Future):
            try:
                completed.result()
            except Exception as exc:
                if not self._closing:
                    self._operation_done.emit(operation, False, str(exc))
            else:
                if not self._closing:
                    self._operation_done.emit(operation, True, "")
        future.add_done_callback(done)

    def _on_operation_done(self, operation: str, ok: bool, message: str):
        if operation == "start" and not ok:
            self._active_robot_id = None
            self._target_combo.setEnabled(True)
            self._start_btn.setEnabled(bool(self._selected_robot_id))
            self._stop_btn.setEnabled(False)
            self._demo_btn.setEnabled(True)
            self._import_btn.setEnabled(True)
            self._status.setText(tr("启动采集失败：{msg}", msg=message))
        elif operation == "stop":
            if not ok:
                self._stop_btn.setEnabled(bool(self._active_robot_id))
                self._status.setText(tr("停止采集失败：{msg}", msg=message))
            else:
                self._active_robot_id = None
                self._target_combo.setEnabled(True)
                self._start_btn.setEnabled(bool(self._selected_robot_id))
                self._demo_btn.setEnabled(True)
                self._import_btn.setEnabled(True)
                self._status.setText(tr("采集已停止，可以打开三维视图或导出 PCD"))
                self._refresh_targets()

    def _on_capture_status(self, robot_id: str, running: bool, message: str):
        if robot_id != self._active_robot_id:
            return
        self._status.setText(message)
        if not running:
            self._stop_btn.setEnabled(False)

    def _on_capture_frame(self, robot_id: str, frame_points: int, accumulated_points: int):
        if robot_id != self._active_robot_id:
            return
        self._stats.setText(tr("已接收当前帧 {frame} 点，累计地图 {total} 点",
                               frame=frame_points, total=accumulated_points))
        if self._map is not None and self._map.stats()["cap_reached"]:
            self._status.setText(tr("采集已达到点数上限 {limit}，后续点未写入",
                                    limit=self._map.max_points))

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

    def closeEvent(self, event):
        self._closing = True
        if self._active_robot_id:
            self._mgr.stop_lidar_capture(self._active_robot_id)
            self._active_robot_id = None
        try:
            self._mgr.lidar_capture_status.disconnect(self._on_capture_status)
            self._mgr.lidar_capture_frame.disconnect(self._on_capture_frame)
        except (TypeError, RuntimeError):
            pass
        event.accept()
