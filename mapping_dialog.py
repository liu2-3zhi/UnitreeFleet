"""Qt workflow for manual LiDAR capture and offline 3D inspection."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
import logging
import math
from pathlib import Path
from time import monotonic
from typing import Optional
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import QPoint, QSettings, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QCheckBox,
    QVBoxLayout,
    QWidget,
)

from i18n import tr
from lidar_mapping import (
    PointCloudMap, estimate_planar_preview, go2_centers_separated, localize_planar_candidates,
    refine_planar_alignment, refine_planar_candidate,
    registration_attempt, synthetic_demo, transform_points,
)
from live_preview_panel import _PreviewSurface
from mapping_viewer import open_point_cloud_viewer
from pointcloud_archive import PointCloudArchive
from precision_motion import PRECISION_MIN_SPEED_MPS
from backend import ROBOT_TYPE_GO2, STATUS_CONNECTED


_IDENTITY_POSE = (0.0, 0.0, 0.0, 0.0)
logger = logging.getLogger("unitree.mapping")
_REGISTERED_FRAMES = {"odom", "map", "world"}
_CYCLE_TRANSLATION_TOLERANCE_M = 0.15
_CYCLE_HEADING_TOLERANCE_DEG = 5.0


def _robot_center_xyz(value):
    """Return a finite body-center XYZ tuple from a ROBOTODOM payload."""
    if value is None:
        return None
    try:
        values = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if len(values) < 3 or not all(math.isfinite(item) for item in values[:3]):
        return None
    return values[:3]


def _metadata_robot_center(metadata):
    """Extract the latest trusted body center from capture/preview metadata."""
    if not isinstance(metadata, dict):
        return None
    center = _robot_center_xyz(metadata.get("robot_center"))
    if center is not None:
        return center
    last = metadata.get("last")
    if isinstance(last, dict):
        center = _robot_center_xyz(last.get("robot_center"))
        if center is not None:
            return center
    frames = metadata.get("frames")
    if isinstance(frames, (list, tuple)):
        for frame in reversed(frames):
            if isinstance(frame, dict):
                center = _robot_center_xyz(frame.get("robot_center"))
                if center is not None:
                    return center
    return None


@dataclass(frozen=True)
class _ScanAlignment:
    reference: str
    poses: dict
    frames: dict


@dataclass
class _MotionLocalization:
    pair: tuple[str, str]
    frames: dict
    distance: float
    attempt: str
    deadline: float
    stage: str = "before"
    future: Optional[Future] = None
    before: Optional[dict] = None
    collect_after: float = 0.0
    latest: dict = field(default_factory=dict)


_MOTION_DISTANCE_KEY = "mapping/motionLocalizationDistanceCm"
_MOTION_FRAME_COUNT = 4
_MOTION_SCAN_TIMEOUT = 8.0


def _compose_pose(parent, child):
    cosine, sine = math.cos(parent[3]), math.sin(parent[3])
    return (parent[0] + cosine * child[0] - sine * child[1],
            parent[1] + sine * child[0] + cosine * child[1],
            parent[2] + child[2], math.remainder(parent[3] + child[3], math.tau))


def _inverse_pose(pose):
    x, y, z, yaw = pose
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return (-cosine * x - sine * y, sine * x - cosine * y, -z, -yaw)


def _connected_poses(edges, reference_id):
    neighbors = {}
    for (target, source), pose in edges.items():
        neighbors.setdefault(target, []).append((source, pose))
        neighbors.setdefault(source, []).append((target, _inverse_pose(pose)))
    poses = {reference_id: _IDENTITY_POSE}
    pending = [reference_id]
    while pending:
        target = pending.pop()
        for source, pose in neighbors.get(target, ()):
            if source not in poses:
                poses[source] = _compose_pose(poses[target], pose)
                pending.append(source)
    return poses


class GroundCloudCanvas(_PreviewSurface):
    """Interactive 3D cloud view that records corresponding ground landmarks."""

    landmark_clicked = pyqtSignal(float, float, float)

    def __init__(self, parent=None):
        super().__init__(tr("三维点云"), parent)
        self.setMinimumSize(240, 210)
        self.setMaximumHeight(270)
        self._overlay = np.empty((0, 3), dtype=np.float64)
        self._landmarks: list[tuple[float, float, float]] = []
        self._landmark_name = ""
        self._origins = ()
        self._scene_radius = 0.5
        self._owner_name = ""
        self._message = tr("等待点云…")
        self._marking = False
        self._update_tooltip()

    def set_owner_name(self, name: str):
        name = str(name or "")
        if name != self._owner_name:
            self._owner_name = name
            self._update_tooltip()
            self.update()

    def _update_tooltip(self):
        tip = tr("左键拖拽旋转视角，右键拖拽平移，滚轮缩放")
        if self._marking:
            tip += "\n" + tr("左键单击标记对应点")
        if self._owner_name:
            tip += "\n" + self._owner_name
        self.setToolTip(tip)

    def set_cloud(self, points, overlay=None, landmarks=(), origins=(), *, landmark_name=""):
        points = np.asarray(points, dtype=np.float64)
        self._points = points if points.ndim == 2 and points.shape[1:] == (3,) else np.empty((0, 3))
        self._overlay = np.asarray(overlay, dtype=np.float64) if overlay is not None else np.empty((0, 3))
        if self._overlay.ndim != 2 or self._overlay.shape[1:] != (3,):
            self._overlay = np.empty((0, 3))
        self._landmarks = list(landmarks)
        self._landmark_name = landmark_name
        self._origins = tuple(origins)
        self._scene_radius = max(
            0.5,
            *(float(np.linalg.norm(cloud, axis=1).max(initial=0.0))
              for cloud in (self._points, self._overlay)),
            *(math.hypot(*origin) for _name, origin, _color in self._origins),
        )
        self._message = "" if len(self._points) else tr("等待点云…")
        self.update()

    def set_marking(self, enabled):
        if self._marking != enabled:
            self._marking = enabled
            self._update_tooltip()
            if not self._dragging:
                self.setCursor(self._idle_cursor())

    def _idle_cursor(self):
        return Qt.CursorShape.CrossCursor if self._marking else super()._idle_cursor()

    def clear_landmarks(self):
        self._landmarks.clear()
        self.update()

    def _on_view_click(self, position):
        if not self._marking or not len(self._points) or position.x() < self._height_scale_width:
            return
        pixels, depths, _radius = self._project(self._points, self._scene_radius)
        distances = np.sum((pixels - [position.x(), position.y()]) ** 2, axis=1)
        nearest = np.flatnonzero(distances == distances.min())
        point = self._points[nearest[np.argmin(depths[nearest])]]
        self.landmark_clicked.emit(*(float(value) for value in point))

    def paintEvent(self, event):
        if not len(self._points) and not len(self._overlay):
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11111b"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        radius = self._scene_radius
        height_range = self._height_range(self._points, self._overlay)
        self._draw_grid(painter, radius)
        for points, opacity in ((self._points, 0.65 if len(self._overlay) else 1.0),
                                (self._overlay, 1.0)):
            if len(points):
                pixels, depths, _ = self._project(points, radius)
                self._draw_height_points(painter, pixels, depths, points[:, 2], height_range,
                                         opacity=opacity)
        for index, point in enumerate(self._landmarks, 1):
            pixel = self._project(np.asarray([point]), radius)[0][0]
            x, y = int(pixel[0]), int(pixel[1])
            painter.setPen(QPen(QColor("#a6e3a1"), 2))
            painter.drawLine(x - 6, y, x + 6, y)
            painter.drawLine(x, y - 6, x, y + 6)
            label = (tr("对应 {peer} · {number}", peer=self._landmark_name, number=index)
                     if self._landmark_name else str(index))
            text_x = max(self._height_scale_width + 4,
                         min(x + 7, self.width() - painter.fontMetrics().horizontalAdvance(label) - 4))
            painter.drawText(text_x, y + 16, label)

        self._draw_height_scale(painter, height_range)
        for index, (name, xyz, color) in enumerate(self._origins):
            origin = self._project([xyz], radius)[0][0]
            ox, oy = round(float(origin[0])), round(float(origin[1]))
            painter.setPen(QPen(QColor("#e6f7ff"), 1))
            painter.setBrush(QColor(color))
            painter.drawEllipse(QPoint(ox, oy), 5, 5)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(color), 1))
            painter.drawEllipse(QPoint(ox, oy), 9 + 2 * index, 9 + 2 * index)
            if name:
                x = max(self._height_scale_width + 4,
                        min(ox + 12, self.width() - painter.fontMetrics().horizontalAdvance(name) - 4))
                painter.drawText(x, oy + (16 if index else -10), name)
        self._draw_orientation_axes(painter)


class MappingDialog(QDialog):
    """Non-modal capture window so the operator can keep using movement controls."""

    alignment_confirmed = pyqtSignal(str, object, object, object)

    def __init__(self, manager, selected_robot_id: Optional[str] = None,
                 parent=None, selected_robot_ids=None):
        super().__init__(parent)
        self._mgr = manager
        self._offline_nav_window = None
        initial_ids = list(selected_robot_ids or [])
        if selected_robot_id and selected_robot_id not in initial_ids:
            initial_ids.insert(0, selected_robot_id)
        self._requested_robot_ids = set(initial_ids)
        self._select_all_by_default = not bool(initial_ids)
        self._selected_robot_id = selected_robot_id
        self._selected_robot_ids = set(initial_ids)
        self._map: Optional[PointCloudMap] = None
        self._capture_maps: dict[str, PointCloudMap] = {}
        self._calibration_archive: Optional[PointCloudArchive] = None
        self._scan_archive: Optional[PointCloudArchive] = None
        self._scan_id = None
        self._scan_maps: dict[str, PointCloudMap] = {}
        self._confirmed_alignment: Optional[_ScanAlignment] = None
        self._scan_alignment: Optional[_ScanAlignment] = None
        self._scan_finished = False
        # Store each side of a correspondence in its own cloud coordinates.
        self._landmarks: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
        self._mark_robot_id: Optional[str] = None
        self._preview_ids = set()
        self._preview_started = {}
        self._preview_frames = {}
        self._preview_history = {}
        self._calibration_connections = {}
        self._motion: Optional[_MotionLocalization] = None
        self._motion_settings = QSettings("Unitree", "Unitree Fleet")
        self._alignment_future = None
        self._alignment_job = None
        self._merged_attempt = None
        self._pair_root = None
        self._pair_edges = {}
        self._pair_candidate = None
        self._pair_options = ()
        self._pair_provisional = False
        self._pair_preview_reason = ""
        self._pair_attempt = None
        self._pair_refined = False
        self._pair_from_motion = False
        self._merged_map: Optional[PointCloudMap] = None
        self._alignment_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pointcloud-align")
        self._active_robot_id: Optional[str] = None
        self._active_robot_ids: set[str] = set()
        self._operation: Optional[Future] = None
        self._operations: dict[str, Future] = {}
        self._operation_kind: dict[str, str] = {}
        self._capture_failures: list[str] = []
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
        self._mgr.mapping_preview_cloud.connect(self._on_preview_cloud)
        self._mgr.mapping_preview_status.connect(self._on_preview_status)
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
        self._target_table = QTableWidget(0, 2)
        self._target_table.setHorizontalHeaderLabels([tr("采集"), tr("设备")])
        self._target_table.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection)
        self._target_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._target_table.verticalHeader().setVisible(False)
        self._target_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch)
        self._target_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)
        self._target_table.setMinimumHeight(90)
        root.addWidget(self._target_table)

        marker_row = QHBoxLayout()
        self._preview_btn = QPushButton(tr("显示实时点云"))
        self._preview_btn.clicked.connect(self._toggle_preview)
        marker_row.addWidget(self._preview_btn)
        marker_row.addWidget(QLabel(tr("参考设备")))
        self._reference_combo = QComboBox()
        self._reference_combo.setMinimumContentsLength(12)
        self._reference_combo.currentIndexChanged.connect(self._reference_changed)
        marker_row.addWidget(self._reference_combo)
        marker_row.addStretch()
        root.addLayout(marker_row)

        # Kept as a compatibility alias for older callers and tests.  The table
        # is the visible multi-device selector.
        self._target_combo = QComboBox()
        self._target_combo.setVisible(False)
        root.addWidget(self._target_combo)
        mark_controls = QHBoxLayout()
        mark_controls.addWidget(QLabel(tr("当前设备")))
        self._mark_robot_combo = QComboBox()
        self._mark_robot_combo.currentIndexChanged.connect(self._mark_robot_changed)
        mark_controls.addWidget(self._mark_robot_combo, 1)
        mark_controls.addWidget(QLabel(tr("标记编号")))
        self._mark_number = QSpinBox()
        self._mark_number.setRange(1, 1)
        self._mark_number.setToolTip(tr("点击替换当前编号，调高编号添加对应点"))
        mark_controls.addWidget(self._mark_number)
        self._mark_clear_btn = QPushButton(tr("清除当前标记"))
        self._mark_clear_btn.clicked.connect(self._clear_current_landmarks)
        mark_controls.addWidget(self._mark_clear_btn)
        self._compare_btn = QPushButton(tr("对比点云并精配准"))
        self._compare_btn.setToolTip(tr("使用估算候选或共同特征标记作为精配准初值"))
        self._compare_btn.clicked.connect(self._compare_clouds)
        self._compare_btn.setEnabled(False)
        root.addLayout(mark_controls)

        self._mark_reference_check = QCheckBox(tr("查看参考设备点云"))
        self._mark_reference_check.toggled.connect(self._update_mark_views)
        root.addWidget(self._mark_reference_check)

        alignment_row = QHBoxLayout()
        self._guess_btn = QPushButton(tr("估算设备位置"))
        self._guess_btn.setToolTip(tr("比较参考设备和当前设备的点云，估算相对位置"))
        self._guess_btn.clicked.connect(self._guess_pair)
        self._guess_btn.setEnabled(False)
        alignment_row.addWidget(self._guess_btn)
        alignment_row.addWidget(self._compare_btn)
        self._confirm_pair_btn = QPushButton(tr("确认本组配准"))
        self._confirm_pair_btn.clicked.connect(self._confirm_pair)
        self._confirm_pair_btn.setEnabled(False)
        alignment_row.addWidget(self._confirm_pair_btn)
        self._discard_pair_btn = QPushButton(tr("放弃本组估算"))
        self._discard_pair_btn.clicked.connect(self._discard_pair)
        self._discard_pair_btn.setEnabled(False)
        alignment_row.addWidget(self._discard_pair_btn)
        self._apply_alignment_btn = QPushButton(tr("确认配准"))
        self._apply_alignment_btn.clicked.connect(self._apply_alignment)
        self._apply_alignment_btn.setEnabled(False)
        alignment_row.addWidget(self._apply_alignment_btn)
        alignment_row.addStretch()
        root.addLayout(alignment_row)

        motion_row = QHBoxLayout()
        self._allow_motion = QCheckBox(tr("允许移动定位"))
        self._allow_motion.toggled.connect(self._update_mark_views)
        motion_row.addWidget(self._allow_motion)
        self._motion_direction = QComboBox()
        self._motion_direction.addItem(tr("前进"), 1)
        self._motion_direction.addItem(tr("后退"), -1)
        motion_row.addWidget(self._motion_direction)
        self._motion_distance = QSpinBox()
        self._motion_distance.setRange(5, 100)
        self._motion_distance.setSuffix(" cm")
        try:
            distance = self._motion_settings.value(_MOTION_DISTANCE_KEY, 25, type=int)
        except (TypeError, ValueError):
            distance = 25
        self._motion_distance.setValue(distance)
        motion_row.addWidget(self._motion_distance)
        self._save_motion_default = QPushButton(tr("设为默认距离"))
        self._save_motion_default.clicked.connect(self._save_motion_distance)
        motion_row.addWidget(self._save_motion_default)
        self._localize_btn = QPushButton(tr("移动定位"))
        self._localize_btn.setToolTip(tr("移动当前设备，参考设备保持原位"))
        self._localize_btn.clicked.connect(self._start_motion_localization)
        motion_row.addWidget(self._localize_btn)
        self._cancel_localize_btn = QPushButton(tr("取消定位"))
        self._cancel_localize_btn.clicked.connect(self._request_motion_stop)
        self._cancel_localize_btn.hide()
        motion_row.addWidget(self._cancel_localize_btn)
        motion_row.addStretch()
        root.addLayout(motion_row)

        canvases = QHBoxLayout()
        mark_column = QVBoxLayout()
        self._mark_title = QLabel()
        self._mark_title.setWordWrap(True)
        mark_column.addWidget(self._mark_title)
        self._mark_canvas = GroundCloudCanvas()
        self._mark_canvas.landmark_clicked.connect(self._on_landmark_clicked)
        mark_column.addWidget(self._mark_canvas)
        comparison_column = QVBoxLayout()
        self._comparison_title = QLabel()
        self._comparison_title.setWordWrap(True)
        comparison_column.addWidget(self._comparison_title)
        self._candidate_combo = QComboBox()
        self._candidate_combo.setAccessibleName(tr("配准候选"))
        self._candidate_combo.currentIndexChanged.connect(self._choose_pair_option)
        self._candidate_combo.hide()
        comparison_column.addWidget(self._candidate_combo)
        self._comparison_canvas = GroundCloudCanvas()
        comparison_column.addWidget(self._comparison_canvas)
        canvases.addLayout(mark_column, 1)
        canvases.addLayout(comparison_column, 1)
        root.addLayout(canvases)

        controls = QHBoxLayout()
        self._start_btn = QPushButton(tr("开始采集"))
        self._start_btn.clicked.connect(self._start_capture)
        self._stop_btn = QPushButton(tr("停止采集"))
        self._stop_btn.clicked.connect(self._stop_capture)
        self._stop_btn.setEnabled(False)
        controls.addWidget(self._start_btn)
        controls.addWidget(self._stop_btn)
        self._merge_btn = QPushButton(tr("合成联合三维图"))
        self._merge_btn.clicked.connect(self._merge_scan)
        self._merge_btn.setEnabled(False)
        controls.addWidget(self._merge_btn)
        controls.addStretch()
        root.addLayout(controls)

        offline = QHBoxLayout()
        self._demo_btn = QPushButton(tr("加载离线示例"))
        self._demo_btn.clicked.connect(self._load_demo)
        self._import_btn = QPushButton(tr("导入 PCD"))
        self._import_btn.clicked.connect(self._import_pcd)
        offline.addWidget(self._demo_btn)
        offline.addWidget(self._import_btn)
        self._offline_nav_btn = QPushButton(tr("离线点图预演"))
        self._offline_nav_btn.setToolTip(tr("打开独立的虚拟导航地图，不读取或控制已连接设备"))
        self._offline_nav_btn.clicked.connect(self._open_offline_nav)
        offline.addWidget(self._offline_nav_btn)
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
            if self._requested_robot_ids != self._selected_robot_ids:
                self._invalidate_alignment()
            self._selected_robot_ids = self._requested_robot_ids.copy()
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
        if previous != self._selected_robot_ids:
            self._invalidate_alignment()
        self._sync_reference_combo(self._reference_combo.currentData())
        self._sync_mark_robot_combo()
        if candidates:
            self._select_all_by_default = False
        self._selected_robot_id = next(iter(self._selected_robot_ids), None)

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
        self._invalidate_alignment()
        self._sync_reference_combo(self._reference_combo.currentData())
        self._sync_mark_robot_combo()

    def _sync_reference_combo(self, preferred_robot_id: Optional[str] = None):
        if not hasattr(self, "_reference_combo"):
            return
        selected_ids = [
            rid for rid, controls in self._target_rows.items()
            if controls[0].isChecked()
        ]
        self._reference_combo.blockSignals(True)
        self._reference_combo.clear()
        for robot_id in selected_ids:
            robot = self._mgr.robots.get(robot_id)
            name = getattr(robot, "display_name", robot_id)
            self._reference_combo.addItem(name, robot_id)
        preferred_index = self._reference_combo.findData(preferred_robot_id)
        self._reference_combo.setCurrentIndex(
            preferred_index if preferred_index >= 0 else (0 if selected_ids else -1))
        self._reference_combo.blockSignals(False)

    def _sync_mark_robot_combo(self):
        if not hasattr(self, "_mark_robot_combo"):
            return
        old_id = self._mark_robot_combo.currentData()
        reference_id = self._reference_combo.currentData()
        candidates = [rid for rid in self._target_rows
                      if rid in self._selected_robot_ids and rid != reference_id]
        self._mark_robot_combo.blockSignals(True)
        self._mark_robot_combo.clear()
        for robot_id in candidates:
            robot = self._mgr.robots.get(robot_id)
            self._mark_robot_combo.addItem(getattr(robot, "display_name", robot_id), robot_id)
        index = self._mark_robot_combo.findData(old_id)
        self._mark_robot_combo.setCurrentIndex(index if index >= 0 else (0 if candidates else -1))
        self._mark_robot_combo.blockSignals(False)
        self._mark_robot_id = self._mark_robot_combo.currentData()
        if self._preview_ids and self._motion is None:
            self._sync_preview_devices()
        self._update_mark_views()

    def _mark_robot_changed(self):
        self._mark_robot_id = self._mark_robot_combo.currentData()
        self._update_mark_views()

    def _reference_changed(self):
        self._sync_mark_robot_combo()

    def _display_robot_id(self):
        reference_id = self._reference_combo.currentData()
        if self._mark_robot_id is None:
            return reference_id
        if self._mark_reference_check.isChecked() and self._mark_robot_id in self._selected_robot_ids:
            return reference_id
        return self._mark_robot_id

    def _display_landmark_key(self, pair):
        return pair if self._display_robot_id() == pair[0] else pair[::-1]

    @staticmethod
    def _map_robot_center(point_map):
        if point_map is None:
            return None
        return _metadata_robot_center(getattr(point_map, "capture_metadata", None))

    def _pair_robot_centers(self, pair, maps=None):
        reference, current = pair
        maps = self._capture_maps if maps is None else maps
        source = self._map_robot_center(maps.get(current))
        target = self._map_robot_center(maps.get(reference))
        return (source, target) if source is not None and target is not None else None

    def _pair_center_offset(self, pair, pose):
        centers = self._pair_robot_centers(pair)
        if centers is None:
            return None
        source, target = centers
        return transform_points([source], pose)[0] - target

    @staticmethod
    def _frame_robot_center(frame):
        return _robot_center_xyz(getattr(frame, "robot_center", None))

    def _invalidate_alignment(self):
        if self._motion is not None:
            self._request_motion_stop()
        if self._alignment_job is not None and self._alignment_job[0] != "scan_merge":
            self._cancel_alignment("inputs_changed")
        self._confirmed_alignment = None
        self._pair_root = None
        self._pair_edges.clear()
        self._set_pair_options()
        self._apply_alignment_btn.setEnabled(False)
        if not self._scan_maps:
            reference_id = self._reference_combo.currentData()
            self._map = self._capture_maps.get(
                reference_id, next(iter(self._capture_maps.values()), None))

    def _update_mark_views(self):
        robot_id = self._display_robot_id()
        pair = self._selected_pair()
        motion_active = self._motion is not None
        ready = self._alignment_future is None and not self._active_robot_ids and not motion_active
        show_marks = pair is not None and not self._preview_ids and not self._active_robot_ids
        marking = ready and show_marks
        if not robot_id:
            self._mark_title.setText(tr("三维点云"))
            self._mark_canvas.set_owner_name("")
            self._mark_canvas.set_cloud(np.empty((0, 3)))
        else:
            points = np.empty((0, 3))
            robot_center = None
            scanning = (self._active_robot_ids
                        or (len(self._selected_robot_ids) == 1 and robot_id in self._scan_maps))
            point_map = (self._scan_maps if scanning else self._capture_maps).get(robot_id)
            if self._preview_ids:
                if robot_id in self._preview_frames:
                    points, frame = self._preview_frames[robot_id]
                    robot_center = self._frame_robot_center(frame)
            elif point_map:
                points = point_map.snapshot()
                robot_center = self._map_robot_center(point_map)
            owner_name = (self._mark_robot_combo.currentText() if robot_id == self._mark_robot_id
                          else self._reference_combo.currentText())
            marks = ()
            peer_name = ""
            if show_marks:
                key = self._display_landmark_key(pair)
                marks = self._landmarks.get(key, ())
                peer_name = self._robot_name(key[1])
            self._mark_title.setText(
                tr("点云 {name} · 对应 {peer}", name=owner_name, peer=peer_name) if show_marks
                else tr("设备 {name} 的三维点云", name=owner_name))
            self._mark_canvas.set_owner_name(owner_name)
            origins = ((owner_name, robot_center, "#74c7ec"),) if robot_center is not None else ()
            self._mark_canvas.set_cloud(points, landmarks=marks, origins=origins,
                                        landmark_name=peer_name)
            self._mark_number.setMaximum(len(marks) + 1)
        self._update_comparison_view()
        self._mark_robot_combo.setEnabled(not self._active_robot_ids and not motion_active
                                          and bool(self._mark_robot_id))
        self._reference_combo.setEnabled(not self._active_robot_ids and not motion_active)
        self._target_table.setEnabled(not self._active_robot_ids and not motion_active)
        self._demo_btn.setEnabled(not self._active_robot_ids and not motion_active)
        self._import_btn.setEnabled(not self._active_robot_ids and not motion_active)
        self._mark_reference_check.setEnabled(
            ready and self._reference_combo.currentData() in self._selected_robot_ids
            and self._mark_robot_id in self._selected_robot_ids)
        self._candidate_combo.setVisible(
            not self._preview_ids and len(self._pair_options) > 1
            and self._pair_candidate is not None and self._pair_candidate[:2] == pair)
        self._guess_btn.setEnabled(ready and self._selected_pair(live=bool(self._preview_ids)) is not None)
        self._confirm_pair_btn.setEnabled(
            ready and not self._preview_ids and pair is not None and self._pair_refined and not self._pair_provisional
            and self._pair_candidate is not None
            and self._pair_candidate[:2] == pair)
        self._discard_pair_btn.setEnabled(
            ready and not self._preview_ids and self._pair_candidate is not None)
        self._apply_alignment_btn.setEnabled(
            ready and not self._preview_ids and self._pair_candidate is None
            and self._confirmed_alignment is None and self._pending_alignment() is not None)
        self._start_btn.setEnabled(ready and self._can_start_capture())
        self._merge_btn.setEnabled(
            ready and self._scan_finished and self._scan_alignment is not None
            and self._merged_map is None and not self._scan_issues())
        self._mark_clear_btn.setEnabled(marking)
        self._mark_number.setEnabled(marking)
        self._mark_canvas.set_marking(marking)
        self._preview_btn.setEnabled(ready and bool(self._selected_robot_ids or self._preview_ids))
        self._compare_btn.setEnabled(ready and not self._preview_ids and pair is not None)
        self._allow_motion.setEnabled(ready and not self._preview_ids and not self._pair_provisional)
        motion_enabled = (ready and self._allow_motion.isChecked() and not self._preview_ids
                          and not self._pair_provisional)
        self._motion_direction.setEnabled(motion_enabled)
        self._motion_distance.setEnabled(motion_enabled)
        self._save_motion_default.setEnabled(motion_enabled)
        self._localize_btn.setEnabled(
            motion_enabled and bool(pair) and len(self._pair_options) > 1
            and self._pair_candidate is not None and self._pair_candidate[:2] == pair)
        self._cancel_localize_btn.setVisible(motion_active)
        self._cancel_localize_btn.setEnabled(motion_active and self._motion.stage != "stopping")

    def _robot_name(self, robot_id):
        return getattr(self._mgr.robots.get(robot_id), "display_name", robot_id)

    def _cloud_summary(self, robot_ids, *, maps=None):
        maps = self._capture_maps if maps is None else maps
        summary = []
        for robot_id in sorted(robot_ids):
            cloud = maps.get(robot_id)
            sampling = cloud.stats() if cloud is not None else None
            details = dict(
                id=robot_id,
                name=self._robot_name(robot_id),
                points=sampling.pop("point_count") if sampling is not None else 0,
                frame=getattr(cloud, "coordinate_frame", None),
                markers=sum(len(points) for (owner, _), points in self._landmarks.items()
                            if owner == robot_id),
            )
            if sampling is not None:
                details["sampling"] = sampling
            if capture_metadata := getattr(cloud, "capture_metadata", None):
                details["capture_metadata"] = capture_metadata
            summary.append(details)
        return summary

    @staticmethod
    def _snapshot_preview(latest, history):
        samples = list(history or [latest])
        points, frame = latest
        if len(samples) > 1:
            cloud = PointCloudMap.full_resolution()
            for sample_points, _ in samples:
                cloud.add_frame(sample_points)
        else:
            cloud = PointCloudMap(voxel_size=None, points=points, max_points=None)
        cloud.coordinate_frame = frame.frame_id or None
        cloud.capture_metadata = {"frames": [metadata.diagnostics() for _, metadata in samples]}
        return cloud

    def _get_calibration_archive(self):
        if self._calibration_archive is None:
            self._calibration_archive = PointCloudArchive()
        return self._calibration_archive

    def _selected_pair(self, *, live=False):
        target_id = self._reference_combo.currentData()
        source_id = self._mark_robot_id
        if target_id != source_id and all(
            rid in self._selected_robot_ids and (
                rid in self._preview_frames if live else
                rid in self._capture_maps and self._capture_maps[rid].point_count)
            for rid in (target_id, source_id)
        ):
            return target_id, source_id
        return None

    def _toggle_preview(self):
        if self._preview_ids:
            self._stop_preview(freeze=True)
        elif self._selected_robot_ids:
            self._sync_preview_devices()
            self._status.setText(tr("正在等待实时点云…"))
            self._update_mark_views()

    def _sync_preview_devices(self, robot_ids=None):
        selected = set(self._selected_robot_ids if robot_ids is None else robot_ids)
        if selected == self._preview_ids:
            return
        started = monotonic()
        self._preview_started = {rid: self._preview_started.get(rid, started) for rid in selected}
        self._preview_ids = selected
        self._preview_frames = {rid: frame for rid, frame in self._preview_frames.items()
                                if rid in selected}
        self._preview_history = {rid: history for rid, history in self._preview_history.items()
                                 if rid in selected}
        self._mgr.set_mapping_preview(selected)
        logger.info("pointcloud_preview_requested devices=%r", self._cloud_summary(selected))
        self._preview_btn.setText(tr("定格点云") if selected else tr("显示实时点云"))

    def _stop_preview(self, *, freeze=False):
        if not self._preview_ids:
            return
        frames = {rid: sample for rid, sample in self._preview_frames.items()
                  if sample[1].connection is getattr(self._mgr.get_robot(rid), "conn", None)}
        history = self._preview_history
        missing = sorted(self._preview_ids - frames.keys())
        self._preview_ids = set()
        self._preview_started = {}
        self._preview_frames = {}
        self._preview_history = {}
        self._mgr.set_mapping_preview([])
        self._preview_btn.setText(tr("显示实时点云"))
        if freeze and frames:
            self._capture_maps = {}
            self._calibration_connections = {rid: frame.connection for rid, (_, frame) in frames.items()}
            self._capture_maps = {
                rid: self._snapshot_preview(latest, history.get(rid)) for rid, latest in frames.items()}
            self._landmarks.clear()
            self._invalidate_alignment()
            self._calibration_archive = PointCloudArchive()
            self._calibration_archive.submit(
                "calibration-inputs", self._capture_maps,
                dict(devices=self._cloud_summary(frames),
                     frames={rid: len(history.get(rid, ())) or 1 for rid in frames},
                     missing=missing))
            self._status.setText(tr("已定格 {count} 台设备的点云", count=len(frames)))
            logger.info("pointcloud_preview_frozen devices=%r frames=%r missing=%r",
                        self._cloud_summary(frames),
                        {rid: len(history.get(rid, ())) or 1 for rid in frames}, missing)
        else:
            logger.info("pointcloud_preview_stopped freeze=%s received=%d missing=%r",
                        freeze, len(frames), missing)
        self._update_mark_views()

    def _on_preview_cloud(self, robot_id, points, frame):
        if (robot_id not in self._preview_ids or not len(points)
                or frame.received_monotonic < self._preview_started[robot_id]
                or frame.connection is not getattr(self._mgr.get_robot(robot_id), "conn", None)):
            return
        frame_id = frame.frame_id
        motion = self._motion
        if motion is not None:
            if (motion.stage not in ("before", "after") or frame.source_ns is None
                    or frame.captured_monotonic is None
                    or frame.captured_monotonic < motion.collect_after):
                return
            if motion.frames[robot_id] != frame_id:
                self._finish_motion(tr("移动定位中断：设备坐标系已变化"))
                return
            last = motion.latest.get(robot_id)
            if last is not None:
                if last.clock != frame.clock:
                    self._finish_motion(tr("移动定位中断：设备采集时间基准已变化"))
                    return
                if frame.source_ns <= last.source_ns:
                    return
            motion.latest[robot_id] = frame
        first_scan = robot_id not in self._preview_frames
        previous = self._preview_frames.get(robot_id)
        if previous is not None:
            prior_frame = previous[1]
            if (prior_frame.frame_id != frame_id or prior_frame.clock != frame.clock
                    or prior_frame.connection is not frame.connection):
                self._preview_history.pop(robot_id, None)
        if frame_id in _REGISTERED_FRAMES:
            self._preview_history.setdefault(robot_id, deque(maxlen=10)).append((points, frame))
        self._preview_frames[robot_id] = (points, frame)
        if robot_id == self._display_robot_id() or first_scan:
            self._update_mark_views()
        if first_scan:
            logger.info("pointcloud_preview_first_frame device=%s name=%r points=%d frame=%r",
                        robot_id, self._robot_name(robot_id), len(points), frame_id)
            if motion is None:
                self._status.setText(tr("已收到 {count}/{total} 台设备的实时点云",
                                        count=len(self._preview_frames), total=len(self._preview_ids)))

    def _on_preview_status(self, robot_id, status):
        if robot_id in self._preview_ids and status in ("no_data", "error"):
            logger.warning("pointcloud_preview_unavailable device=%s name=%r status=%s",
                           robot_id, self._robot_name(robot_id), status)
            if self._motion is None:
                self._status.setText(tr("{name} 暂无可用点云", name=self._robot_name(robot_id)))

    def _save_motion_distance(self):
        self._motion_settings.setValue(_MOTION_DISTANCE_KEY, self._motion_distance.value())
        self._motion_settings.sync()

    def _motion_pair_connected(self, pair):
        for rid in pair:
            robot = self._mgr.get_robot(rid)
            conn = getattr(robot, "conn", None)
            if (robot is None or not conn or robot.status != STATUS_CONNECTED
                    or conn is not self._calibration_connections.get(rid)):
                return False
        return True

    def _calibration_connection_changed(self, robot_ids):
        for rid in robot_ids:
            if rid not in self._calibration_connections:
                continue
            robot = self._mgr.get_robot(rid)
            if (robot is None or robot.status != STATUS_CONNECTED
                    or getattr(robot, "conn", None) is not self._calibration_connections[rid]):
                return True
        return False

    def _start_motion_localization(self):
        if self._pair_provisional or not self._localize_btn.isEnabled():
            return
        pair = self._selected_pair()
        frames = {rid: getattr(self._capture_maps[rid], "coordinate_frame", None) for rid in pair}
        if (any(frame not in _REGISTERED_FRAMES for frame in frames.values())
                or not self._motion_pair_connected(pair)):
            self._status.setText(tr("请在当前连接中重新定格两台设备的点云并估算位置"))
            return
        distance = self._motion_direction.currentData() * self._motion_distance.value() / 100
        started = monotonic()
        self._motion = _MotionLocalization(
            pair, frames, distance, self._pair_attempt or uuid4().hex[:8],
            started + _MOTION_SCAN_TIMEOUT, collect_after=started)
        self._preview_history.clear()
        self._preview_frames.clear()
        self._sync_preview_devices(pair)
        self._status.setText(tr("正在获取移动前点云…"))
        self._update_mark_views()
        self._operation_timer.start()

    def _motion_snapshots(self, motion):
        return {rid: self._snapshot_preview(self._preview_frames[rid], self._preview_history[rid])
                for rid in motion.pair}

    def _poll_motion_localization(self):
        motion = self._motion
        if motion is None:
            return
        if motion.stage == "stopping":
            if motion.future.done():
                try:
                    motion.future.result()
                except Exception:
                    logger.exception("pointcloud_motion_stop_failed attempt=%s", motion.attempt)
                    self._finish_motion(tr("移动停止确认失败"))
                else:
                    self._finish_motion(tr("移动定位已取消"))
            return
        if not self._motion_pair_connected(motion.pair):
            self._request_motion_stop()
            return
        if motion.stage == "moving":
            if not motion.future.done():
                return
            try:
                motion.future.result()
            except Exception as exc:
                logger.warning("pointcloud_motion_failed attempt=%s", motion.attempt, exc_info=True)
                self._finish_motion(tr("移动定位失败：{msg}", msg=str(exc)))
                return
            self._preview_history.clear()
            self._preview_frames.clear()
            motion.stage = "after"
            motion.collect_after = monotonic() + 0.35
            motion.deadline = motion.collect_after + _MOTION_SCAN_TIMEOUT
            self._status.setText(tr("正在获取移动后点云…"))
            return
        if any(len(self._preview_history.get(rid, ())) < _MOTION_FRAME_COUNT for rid in motion.pair):
            if monotonic() >= motion.deadline:
                self._finish_motion(tr("移动定位超时：未收到两台设备的点云"))
            return
        maps = self._motion_snapshots(motion)
        target, source = motion.pair
        if motion.stage == "before":
            if any(cloud.point_count < 30 for cloud in maps.values()):
                self._finish_motion(tr("移动定位需要两台设备都有足够的点云"))
                return
            motion.before = maps
            motion.stage = "moving"
            logger.info("pointcloud_motion_requested attempt=%s pair=%r distance_m=%.2f",
                        motion.attempt, motion.pair, motion.distance)
            motion.future = self._mgr.start_precision_move(
                source, motion.distance, 0, speed_mps=PRECISION_MIN_SPEED_MPS)
            self._status.setText(tr("{name} 正在移动…", name=self._robot_name(source)))
            return
        self._motion = None
        self._stop_preview()
        self._status.setText(tr("正在比较移动前后的点云…"))
        self._submit_alignment(
            "motion", (motion.pair, maps, motion.attempt), maps, localize_planar_candidates,
            motion.before[source].snapshot(), motion.before[target].snapshot(),
            maps[source].snapshot(), maps[target].snapshot(), self._pair_options)
        self._get_calibration_archive().submit(
            f"motion-{self._alignment_job[2]}",
            {**{f"before-{rid}": cloud for rid, cloud in motion.before.items()},
             **{f"after-{rid}": cloud for rid, cloud in maps.items()}},
            dict(reference=target, source=source, estimate=motion.attempt,
                 distance_m=motion.distance, candidates=self._pair_options,
                 before=self._cloud_summary(motion.pair, maps=motion.before),
                 after=self._cloud_summary(motion.pair, maps=maps)))

    def _request_motion_stop(self):
        motion = self._motion
        if motion is None or motion.stage == "stopping":
            return
        if motion.stage == "moving" and not motion.future.done():
            motion.stage = "stopping"
            motion.future = self._mgr.cancel_precision_move(motion.pair[1])
            self._status.setText(tr("正在停止定位移动…"))
            self._update_mark_views()
            return
        self._finish_motion(tr("移动定位已取消"))

    def _finish_motion(self, message):
        motion, self._motion = self._motion, None
        self._stop_preview()
        self._status.setText(message)
        logger.info("pointcloud_motion_finished attempt=%s stage=%s status=%r",
                    motion.attempt, motion.stage, message)

    def _on_landmark_clicked(self, x, y, z):
        pair = self._selected_pair()
        if (self._preview_ids or pair is None or self._motion is not None
                or self._alignment_future is not None or self._active_robot_ids):
            return
        key = self._display_landmark_key(pair)
        robot_id, peer_id = key
        marks = self._landmarks.setdefault(key, [])
        index = self._mark_number.value() - 1
        replaced = index < len(marks)
        if not replaced:
            marks.append((x, y, z))
        else:
            marks[index] = (x, y, z)
        self._update_mark_views()
        logger.debug("pointcloud_marker_set device=%s peer=%s number=%d replaced=%s count=%d",
                     robot_id, peer_id, index + 1, replaced, len(marks))
        self._status.setText(tr("{name} 点云已更新标记 {number}（对应 {peer}）",
                                name=self._robot_name(robot_id), peer=self._robot_name(peer_id),
                                number=index + 1))

    def _clear_current_landmarks(self):
        pair = self._selected_pair()
        if pair is None or not self._mark_clear_btn.isEnabled():
            return
        key = self._display_landmark_key(pair)
        marks = self._landmarks.pop(key, ())
        logger.debug("pointcloud_markers_cleared device=%s peer=%s count=%d",
                     *key, len(marks))
        self._update_mark_views()

    @property
    def manual_landmarks(self):
        pair = self._selected_pair()
        if pair is None:
            return {}
        return {key[0]: tuple(self._landmarks[key]) for key in (pair, pair[::-1])
                if key in self._landmarks}

    def set_manual_landmarks(self, robot_id: str, points) -> None:
        """Set corresponding XYZ points on one side of the selected pair."""
        pair = self._selected_pair()
        if pair is None or robot_id not in pair:
            raise KeyError(robot_id)
        key = pair if robot_id == pair[0] else pair[::-1]
        values = np.asarray(points, dtype=np.float64)
        if values.size == 0:
            self._landmarks.pop(key, None)
            self._update_mark_views()
            return
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError("landmarks must have shape (N, 3) with finite values")
        self._landmarks[key] = [tuple(float(value) for value in row) for row in values]
        if robot_id == self._display_robot_id():
            self._update_mark_views()

    @staticmethod
    def _initial_pose(source_marks, target_marks):
        source = np.asarray(source_marks, dtype=np.float64)
        target = np.asarray(target_marks, dtype=np.float64)
        if len(source) < 2 or len(target) < 2 or len(source) != len(target):
            raise ValueError(tr("每台设备至少标记两对相同特征点"))
        source_xy, target_xy = source[:, :2], target[:, :2]
        centered_source = source_xy - source_xy.mean(axis=0)
        centered_target = target_xy - target_xy.mean(axis=0)
        if min(np.linalg.norm(centered_source, axis=1).max(),
               np.linalg.norm(centered_target, axis=1).max()) < 0.05:
            raise ValueError(tr("对应特征点过近，请选择相距更远的特征"))
        covariance = centered_source.T @ centered_target
        u, singular_values, vt = np.linalg.svd(covariance)
        if singular_values[0] < 1e-6:
            raise ValueError(tr("对应特征点无法确定航向，请检查标记编号"))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1, :] *= -1
            rotation = vt.T @ u.T
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        cosine, sine = math.cos(yaw), math.sin(yaw)
        rotated_center = np.array([[cosine, -sine], [sine, cosine]]) @ source_xy.mean(axis=0)
        translation = target_xy.mean(axis=0) - rotated_center
        return (float(translation[0]), float(translation[1]),
                float(np.mean(target[:, 2] - source[:, 2])), yaw)

    def _compare_clouds(self):
        if self._alignment_future is not None or self._active_robot_ids or self._motion is not None:
            return
        pair = self._selected_pair()
        if pair is None:
            return
        source_marks = self._landmarks.get(pair[::-1], ())
        target_marks = self._landmarks.get(pair, ())
        candidate = self._pair_candidate
        if self._pair_from_motion and candidate is not None and candidate[:2] == pair:
            self._start_pair_alignment(pair, candidate[2], seed_kind="motion")
            return
        try:
            initial = self._initial_pose(source_marks, target_marks)
        except ValueError as exc:
            candidate = self._pair_candidate
            if candidate is None or candidate[:2] != pair:
                logger.info("pointcloud_alignment_blocked reason=no_refinement_seed devices=%r",
                            self._cloud_summary(pair))
                self._status.setText(str(exc) if source_marks and target_marks else tr(
                    "请先估算设备位置，或为两台设备标记至少两对共同特征"))
                return
            if self._pair_provisional:
                self._status.setText(self._provisional_help())
                return
            self._start_pair_alignment(pair, candidate[2], seed_kind="candidate")
        else:
            self._start_pair_alignment(pair, initial, seed_kind="markers")

    def _guess_pair(self):
        if self._motion is not None or self._alignment_future is not None or self._active_robot_ids:
            return
        pair = self._selected_pair(live=bool(self._preview_ids))
        if pair is not None:
            self._stop_preview(freeze=True)
            self._start_pair_alignment(pair)
        else:
            logger.info("pointcloud_alignment_blocked reason=no_ready_pair reference=%r current=%r devices=%r",
                        self._reference_combo.currentData(), self._mark_robot_id,
                        self._cloud_summary(self._selected_robot_ids))

    def _start_pair_alignment(self, pair, initial=None, *, seed_kind=None):
        if self._calibration_connection_changed(pair):
            self._status.setText(tr("设备连接已变化，请重新预览并配准"))
            return
        if self._alignment_future is not None or self._active_robot_ids or self._motion is not None:
            return
        if initial is not None and self._pair_provisional and seed_kind != "markers":
            self._status.setText(self._provisional_help())
            return
        target, source = (self._capture_maps[rid].snapshot() for rid in pair)
        if initial is None:
            self._set_pair_options()
        else:
            self._pair_refined = False
        solver = refine_planar_alignment if initial is not None else estimate_planar_preview
        if initial is None and (centers := self._pair_robot_centers(pair)) is not None:
            solver = partial(solver, robot_centers=centers)
        elif seed_kind == "candidate":
            solver = refine_planar_candidate
        elif seed_kind == "markers":
            source_marks = tuple(self._landmarks[pair[::-1]])
            target_marks = tuple(self._landmarks[pair])
            solver = partial(solver, landmark_pairs=(source_marks, target_marks))
        args = (source, target, initial) if initial is not None else (source, target)
        self._status.setText(tr("正在对比 {reference} 与 {current} 的点云…",
                                reference=self._robot_name(pair[0]),
                                current=self._robot_name(pair[1])))
        self._submit_alignment("refine" if initial is not None else "pair", pair,
                               dict(zip(pair, (target, source))), solver, *args,
                               seed=initial, seed_kind=seed_kind)

    def _submit_alignment(self, kind, context, clouds, worker, *args, seed=None, seed_kind=None):
        attempt = uuid4().hex[:8]
        started = monotonic()
        maps = self._scan_maps if kind == "scan_merge" else clouds if kind == "motion" else None
        counts = {rid: cloud.point_count if maps is not None else len(cloud)
                  for rid, cloud in clouds.items()}
        log_context = context[0] if kind == "motion" else context
        logger.info("pointcloud_alignment_started attempt=%s kind=%s context=%r devices=%r "
                    "input_points=%r seed_kind=%s seed=%r",
                    attempt, kind, log_context, self._cloud_summary(clouds, maps=maps), counts,
                    seed_kind, seed)
        worker_context = copy_context()
        worker_context.run(registration_attempt.set, attempt)
        self._alignment_future = self._alignment_executor.submit(worker_context.run, worker, *args)
        self._alignment_job = (kind, context, attempt, started, seed, seed_kind)
        self._update_mark_views()
        self._operation_timer.start()

    def _cancel_alignment(self, reason):
        if self._alignment_future is not None:
            kind, _context, attempt, started, *_ = self._alignment_job
            cancelled = self._alignment_future.cancel()
            logger.info("pointcloud_alignment_discarded attempt=%s kind=%s reason=%s cancelled=%s elapsed_s=%.2f",
                        attempt, kind, reason, cancelled, monotonic() - started)
            self._alignment_job = self._alignment_future = None

    def _confirm_pair(self):
        candidate = self._pair_candidate
        if (self._pair_provisional or not self._pair_refined or candidate is None or candidate[:2] != self._selected_pair()
                or self._alignment_future is not None or self._active_robot_ids or self._motion is not None):
            return
        target, source, pose = candidate
        if self._calibration_connection_changed((target, source)):
            self._status.setText(tr("设备连接已变化，请重新预览并配准"))
            return
        edges = dict(self._pair_edges)
        edges.pop((target, source), None)
        edges.pop((source, target), None)
        alternate = _connected_poses(edges, target).get(source)
        if alternate is not None:
            residual = _compose_pose(_inverse_pose(alternate), pose)
            translation = math.hypot(*residual[:3])
            heading = abs(math.degrees(residual[3]))
            consistent = (translation <= _CYCLE_TRANSLATION_TOLERANCE_M
                          and heading <= _CYCLE_HEADING_TOLERANCE_DEG)
            logger.info("pointcloud_cycle_checked attempt=%s reference=%s current=%s "
                        "consistent=%s translation_m=%.3f heading_deg=%.2f",
                        self._pair_attempt, target, source, consistent, translation, heading)
            self._get_calibration_archive().submit(
                f"cycle-{uuid4().hex[:8]}", {},
                dict(attempt=self._pair_attempt, reference=target, source=source,
                     candidate=pose, alternate=alternate, translation_m=translation,
                     heading_deg=heading, consistent=consistent))
            if consistent:
                self._set_pair_options()
                self._status.setText(tr("闭环校验通过，偏差 {distance:.2f} m、{angle:.1f}°",
                                        distance=translation, angle=heading))
            else:
                self._status.setText(tr("闭环偏差过大（{distance:.2f} m、{angle:.1f}°），请检查本组和已有配准",
                                        distance=translation, angle=heading))
            self._update_mark_views()
            return
        edges[target, source] = pose
        root = self._pair_root or target
        corrections = _connected_poses(edges, root)
        self._pair_root, self._pair_edges = root, edges
        required = self._selected_robot_ids
        logger.info("pointcloud_pair_confirmed attempt=%s pair=%r candidate=%d root=%s linked=%r missing=%r",
                    self._pair_attempt, (target, source), max(1, self._candidate_combo.currentIndex() + 1),
                    root, sorted(corrections), sorted(required - corrections.keys()))
        self._get_calibration_archive().submit(
            f"pair-confirmed-{uuid4().hex[:8]}", {},
            dict(attempt=self._pair_attempt, reference=target, source=source, pose=pose))
        self._set_pair_options()
        self._confirmed_alignment = None
        if required == corrections.keys():
            if self._pending_alignment() is None:
                self._status.setText(tr("部分设备缺少已注册坐标系，请重新预览并配准"))
            else:
                self._status.setText(tr("所有设备已配准，等待确认配准"))
        else:
            self._status.setText(tr("已确认 {pairs} 组配准，当前参考坐标系已关联 {count}/{total} 台设备",
                                    pairs=len(edges), count=len(corrections), total=len(required)))
        self._update_mark_views()

    def _discard_pair(self):
        logger.info("pointcloud_pair_discarded attempt=%s", self._pair_attempt)
        self._set_pair_options()
        self._status.setText(tr("已放弃本组估算"))
        self._update_mark_views()

    @staticmethod
    def _provisional_help():
        return tr("仅供核查：不能确认、应用或用于移动定位。请在两云上标记至少两对共同特征后精配准，或重新采集。")

    def _provisional_position(self, pair, pose):
        offset = self._pair_center_offset(pair, pose)
        fields = dict(source=self._robot_name(pair[1]), target=self._robot_name(pair[0]),
                      yaw=math.degrees(pose[3]))
        if offset is not None:
            return tr("仅供核查 · {source} 相对 {target} 的机身中心 ΔX {x:.2f} m、ΔY {y:.2f} m、ΔZ {z:.2f} m；点云偏航 {yaw:.1f}°",
                      **fields, x=offset[0], y=offset[1], z=offset[2])
        frames = [getattr(self._capture_maps.get(rid), "coordinate_frame", None) or tr("局部坐标系")
                  for rid in pair[::-1]]
        return tr("仅供核查 · 点云坐标变换 {source} ({src}) → {target} ({dst})：X {x:.2f} m、Y {y:.2f} m、Z {z:.2f} m、偏航 {yaw:.1f}°；无机身中心，不是两机相对位置",
                  **fields, src=frames[0], dst=frames[1], x=pose[0], y=pose[1], z=pose[2])

    def _set_pair_options(self, pair=None, poses=(), attempt=None, *, refined=False, from_motion=False,
                          provisional=False, reason=""):
        self._pair_options = poses
        self._pair_provisional = bool(poses and provisional)
        self._pair_preview_reason = reason if self._pair_provisional else ""
        self._pair_candidate = (*pair, poses[0]) if poses else None
        self._pair_attempt = attempt if poses else None
        self._pair_refined = refined
        self._pair_from_motion = from_motion
        self._candidate_combo.blockSignals(True)
        self._candidate_combo.clear()
        if len(poses) > 1:
            for index, pose in enumerate(poses, 1):
                offset = self._pair_center_offset(pair, pose)
                x, y = pose[:2] if offset is None else offset[:2]
                if self._pair_provisional:
                    self._candidate_combo.addItem(tr("核查初值 {n}", n=index))
                    continue
                self._candidate_combo.addItem(tr(
                    "候选 {n} · X {x:.2f} m · Y {y:.2f} m · {yaw:.0f}°",
                    n=index, x=x, y=y, yaw=math.degrees(pose[3])))
        self._candidate_combo.blockSignals(False)

    def _choose_pair_option(self, index):
        if self._pair_candidate is None or not 0 <= index < len(self._pair_options):
            return
        pair = self._pair_candidate[:2]
        self._pair_candidate = (*pair, self._pair_options[index])
        logger.info("pointcloud_pair_candidate_selected attempt=%s pair=%r candidate=%d",
                    self._pair_attempt, pair, index + 1)
        self._update_comparison_view()

    def _poll_alignment(self):
        future = self._alignment_future
        if future is None or not future.done():
            return False
        kind, context, attempt, started, seed, seed_kind = self._alignment_job
        self._alignment_job, self._alignment_future = None, None
        try:
            result = future.result()
            if kind in ("pair", "refine"):
                constrained = False
                if seed_kind == "candidate" and result is not None:
                    constrained = result.constrained
                    result = result.pose
                provisional = kind == "pair" and result.provisional
                reason = result.reason if kind == "pair" else ""
                poses = result.poses if kind == "pair" else ((result,) if result is not None else ())
                centers = self._pair_robot_centers(context)
                if centers is not None:
                    separated = tuple(pose for pose in poses if go2_centers_separated(pose, *centers))
                    if len(separated) < len(poses):
                        logger.info("pointcloud_alignment_rejected attempt=%s reason=overlapping_bodies", attempt)
                        poses = separated
                self._archive_pair_attempt(kind, context, attempt, seed, seed_kind, poses,
                                           constrained=constrained, provisional=provisional, reason=reason)
                if self._calibration_connection_changed(context):
                    self._set_pair_options()
                    self._status.setText(tr("设备连接已变化，请重新预览并配准"))
                    logger.info("pointcloud_alignment_discarded attempt=%s kind=%s reason=connection_changed",
                                attempt, kind)
                    self._update_mark_views()
                    return True
                if kind == "pair" or poses:
                    self._set_pair_options(context, poses, attempt, refined=kind == "refine",
                                           provisional=provisional, reason=reason)
                logger.info("pointcloud_alignment_finished attempt=%s kind=%s candidates=%d elapsed_s=%.2f",
                            attempt, kind, len(poses), monotonic() - started)
                if not poses:
                    if kind == "refine":
                        if self._pair_provisional:
                            self._status.setText(tr("标点精配准未通过。") + self._provisional_help())
                        else:
                            self._status.setText(tr("精配准未通过，请检查候选或标记相同墙角、障碍物"))
                    else:
                        self._status.setText(tr("无法可靠估算位置，无可核查初值。请在两云上按相同编号标记至少两对共同特征后精配准，或扩大共视区域重新采集。"))
                elif provisional:
                    self._status.setText(self._provisional_help())
                elif len(poses) > 1:
                    self._status.setText(tr("发现 {n} 个相近的配准候选，请选择后精配准", n=len(poses)))
                else:
                    pose = poses[0]
                    if constrained:
                        self._status.setText(tr(
                            "已精配准匹配稳定的方向，弱约束方向保留估算值。请对比点云后确认本组配准。"))
                    elif kind == "refine":
                        self._status.setText(tr("精配准已完成，等待确认本组配准"))
                    else:
                        offset = self._pair_center_offset(context, pose)
                        if offset is None:
                            self._status.setText(tr("已估算点云配准，未获取两台设备的机身中心"))
                        else:
                            self._status.setText(tr(
                                "{name} 相对 {reference} 的机身中心 ΔX {x:.2f} m，ΔY {y:.2f} m，ΔZ {z:.2f} m",
                                name=self._robot_name(context[1]), reference=self._robot_name(context[0]),
                                x=offset[0], y=offset[1], z=offset[2]))
            elif kind == "motion":
                pair, maps, estimate_attempt = context
                if not self._motion_pair_connected(pair):
                    self._status.setText(tr("请在当前连接中重新定格两台设备的点云并估算位置"))
                    logger.info("pointcloud_motion_discarded attempt=%s reason=connection_changed", attempt)
                    self._update_mark_views()
                    return True
                centers = self._pair_robot_centers(pair, maps)
                if result is not None and centers is not None and not go2_centers_separated(result, *centers):
                    logger.info("pointcloud_alignment_rejected attempt=%s reason=overlapping_bodies", attempt)
                    result = None
                logger.info("pointcloud_motion_resolved attempt=%s estimate=%s pair=%r pose=%r",
                            attempt, estimate_attempt, pair, result)
                self._get_calibration_archive().submit(
                    f"motion-result-{attempt}", {},
                    dict(pair=pair, estimate=estimate_attempt, pose=result))
                if result is None:
                    self._status.setText(tr("移动后仍无法区分候选，可手动选择或补充标记"))
                else:
                    self._capture_maps.update(maps)
                    self._set_pair_options(pair, (result,), attempt, from_motion=True)
                    self._status.setText(tr("已自动选定移动定位结果，请进行精配准"))
            else:
                self._merged_map = result
                self._merged_attempt = attempt
                self._set_pair_options()
                self._map = self._merged_map
                logger.info("pointcloud_alignment_merged attempt=%s reference=%s devices=%r points=%d elapsed_s=%.2f",
                            attempt, context, sorted(self._scan_maps), self._map.point_count,
                            monotonic() - started)
                self._stats.setText(tr("联合点云已生成，共 {n} 点", n=self._map.point_count))
                self._status.setText(tr("联合三维图已生成，可查看或导出"))
                if self._scan_archive is not None:
                    self._scan_archive.submit(
                        f"combined-{self._scan_id}-{attempt}", {"combined": self._merged_map},
                        dict(reference=context, capture=self._scan_id,
                             poses=self._scan_alignment.poses, frames=self._scan_alignment.frames,
                             sampling=self._merged_map.stats()))
        except Exception as exc:
            logger.exception("pointcloud_alignment_failed attempt=%s kind=%s context=%r elapsed_s=%.2f",
                             attempt, kind, context, monotonic() - started)
            self._status.setText(tr("点云配准未通过：{msg}", msg=str(exc)))
        self._update_mark_views()
        return True

    def _archive_pair_attempt(self, kind, pair, attempt, seed, seed_kind, poses, *, constrained=False,
                              provisional=False, reason=""):
        target, source = pair
        clouds = {}
        transforms = {}
        if kind == "refine" and poses:
            clouds = {"reference": self._capture_maps[target],
                      "aligned_source": self._capture_maps[source]}
            transforms["aligned_source"] = poses[0]
        self._get_calibration_archive().submit(
            f"{kind}-{attempt}", clouds,
            dict(reference=target, source=source, seed=seed, seed_kind=seed_kind,
                 candidates=poses, refinement_constrained=constrained,
                 provisional=provisional, preview_reason=reason,
                 preceding_preview_reason=self._pair_preview_reason if kind == "refine" else "",
                 devices=self._cloud_summary(pair),
                 landmarks={key[0]: tuple(self._landmarks.get(key, ()))
                            for key in (pair, pair[::-1])}),
            poses=transforms)

    def _update_comparison_view(self):
        if self._preview_ids:
            self._clear_comparison()
            return
        pair = self._selected_pair()
        if pair is None:
            self._clear_comparison()
            return
        reference_id, robot_id = pair
        correction = None
        candidate = self._pair_candidate
        estimated = candidate is not None and candidate[:2] == pair
        if estimated:
            correction = candidate[2]
        elif self._pair_edges:
            correction = _connected_poses(self._pair_edges, reference_id).get(robot_id)
        if correction is None:
            self._clear_comparison()
            return
        reference_name, current_name = map(self._robot_name, pair)
        title = tr("设备原点：蓝色 {reference}，红色 {current}",
                   reference=reference_name, current=current_name)
        if estimated and self._pair_provisional:
            title += "\n" + self._provisional_position(pair, correction)
        self._comparison_title.setText(title)
        self._comparison_canvas.set_owner_name(
            tr("参考 {reference} / 当前 {current}",
               reference=reference_name, current=current_name))
        reference_points = self._capture_maps[reference_id].snapshot()
        source = self._capture_maps[robot_id].snapshot()
        if estimated and self._pair_provisional:
            estimate_name = tr("{name}（仅供核查）", name=current_name)
        else:
            estimate_name = tr("{name}（估算）", name=current_name) if estimated else current_name
        origins = []
        reference_center = self._map_robot_center(self._capture_maps[reference_id])
        if reference_center is not None:
            origins.append((reference_name, reference_center, "#74c7ec"))
        source_center = self._map_robot_center(self._capture_maps[robot_id])
        if source_center is not None:
            aligned_center = transform_points([source_center], correction)[0]
            origins.append((estimate_name, aligned_center, "#f38ba8"))
        self._comparison_canvas.set_cloud(
            reference_points, overlay=transform_points(source, correction),
            origins=origins)

    def _clear_comparison(self):
        self._comparison_title.setText(tr("三维配准对比"))
        self._comparison_canvas.set_owner_name("")
        self._comparison_canvas.set_cloud(np.empty((0, 3)))

    def _pending_alignment(self):
        if not self._pair_root:
            return None
        poses = _connected_poses(self._pair_edges, self._pair_root)
        if len(poses) < 2 or poses.keys() != self._selected_robot_ids:
            return None
        if self._calibration_connection_changed(poses):
            return None
        frames = {rid: getattr(self._capture_maps.get(rid), "coordinate_frame", None)
                  for rid in poses}
        if any(frame not in _REGISTERED_FRAMES for frame in frames.values()):
            return None
        return _ScanAlignment(self._pair_root, poses, frames)

    def _apply_alignment(self):
        if (self._pair_candidate is not None or self._preview_ids
                or self._alignment_future is not None or self._active_robot_ids or self._motion is not None):
            return
        confirmed = self._pending_alignment()
        if confirmed is None:
            return
        setter = getattr(self._mgr, "set_ground_alignment", None)
        if callable(setter):
            connections = {rid: self._calibration_connections[rid] for rid in confirmed.poses
                           if rid in self._calibration_connections}
            if setter(confirmed.reference, dict(confirmed.poses), dict(confirmed.frames),
                      connections=connections) is False:
                self._status.setText(tr("设备连接已变化，请重新预览并配准"))
                return
        self._confirmed_alignment = confirmed
        self.alignment_confirmed.emit(confirmed.reference, None,
                                      dict(confirmed.poses), dict(confirmed.frames))
        self._get_calibration_archive().submit(
            f"alignment-{uuid4().hex[:8]}", {},
            dict(reference=confirmed.reference, poses=confirmed.poses, frames=confirmed.frames))
        logger.info("pointcloud_alignment_applied reference=%s devices=%r",
                    confirmed.reference, self._cloud_summary(confirmed.poses))
        self._status.setText(tr("已确认配准，可以开始采集"))
        self._update_mark_views()

    def compare_point_clouds(self):
        return self._compare_clouds()

    def confirm_alignment(self):
        return self._apply_alignment()

    def _can_start_capture(self):
        if not self._selected_robot_ids:
            return False
        if len(self._selected_robot_ids) == 1:
            return True
        return (not self._preview_ids and self._pair_candidate is None
                and self._confirmed_alignment is not None
                and not self._calibration_connection_changed(self._selected_robot_ids)
                and self._confirmed_alignment.poses.keys() == self._selected_robot_ids)

    def _start_capture(self):
        if self._active_robot_ids or self._alignment_future is not None or self._motion is not None:
            return
        if not self._can_start_capture():
            self._status.setText(tr("请先完成并确认联合配准"))
            return
        robot_ids = [rid for rid, controls in self._target_rows.items()
                     if controls[0].isChecked()]
        if not robot_ids and self._target_combo.currentData():
            robot_ids = [self._target_combo.currentData()]
        if not robot_ids:
            return
        self._stop_preview()
        self._reset_scan()
        self._scan_alignment = self._confirmed_alignment if len(robot_ids) > 1 else None
        self._scan_archive = self._get_calibration_archive() if self._scan_alignment else PointCloudArchive()
        self._scan_id = uuid4().hex[:8]
        self._scan_maps = {robot_id: PointCloudMap.full_resolution() for robot_id in robot_ids}
        self._active_robot_ids = set(robot_ids)
        self._active_robot_id = robot_ids[0]
        self._operations.clear()
        self._operation_kind.clear()
        self._capture_failures.clear()
        reference_id = self._scan_alignment.reference if self._scan_alignment else robot_ids[0]
        self._map = self._scan_maps[reference_id]
        logger.info("pointcloud_capture_requested reference=%s devices=%r",
                    reference_id, self._cloud_summary(robot_ids, maps=self._scan_maps))
        for robot_id in robot_ids:
            future = self._mgr.start_lidar_capture(robot_id, self._scan_maps[robot_id])
            self._operations[robot_id] = future
            self._operation_kind[robot_id] = "start"
        self._target_table.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._demo_btn.setEnabled(False)
        self._import_btn.setEnabled(False)
        self._stats.setText(tr("尚未接收点云"))
        self._status.setText(tr("正在启动雷达采集…"))
        self._mark_robot_combo.setEnabled(False)
        self._reference_combo.setEnabled(False)
        self._mark_clear_btn.setEnabled(False)
        self._mark_canvas.set_marking(False)
        self._watch_future(next(iter(self._operations.values())))
        self._update_mark_views()

    def _stop_capture(self):
        if not self._active_robot_ids or self._stopping:
            return
        self._stopping = True
        self._capture_failures.clear()
        logger.info("pointcloud_capture_stop_requested devices=%r",
                    self._cloud_summary(self._active_robot_ids, maps=self._scan_maps))
        self._stop_btn.setEnabled(False)
        self._status.setText(tr("正在停止雷达采集…"))
        for robot_id in tuple(self._active_robot_ids):
            future = self._mgr.stop_lidar_capture(robot_id)
            self._operations[robot_id] = future
            self._operation_kind[robot_id] = "stop"
        self._watch_future(next(iter(self._operations.values())))

    def _reset_scan(self):
        self._scan_maps = {}
        self._scan_alignment = None
        self._scan_finished = False
        self._merged_map = None
        self._merged_attempt = None
        self._scan_archive = None
        self._scan_id = None

    def _scan_issues(self):
        if self._scan_alignment is None:
            return {}
        issues = {}
        for rid, expected in self._scan_alignment.frames.items():
            cloud = self._scan_maps.get(rid)
            if cloud is None or not cloud.point_count:
                issues[rid] = "no_points"
            elif (actual := getattr(cloud, "coordinate_frame", None)) != expected:
                issues[rid] = f"frame={actual!r}, expected={expected!r}"
        return issues

    def _merge_scan(self):
        plan = self._scan_alignment
        if (plan is None or not self._scan_finished or self._alignment_future is not None
                or self._merged_map is not None or self._scan_issues()):
            return
        self._status.setText(tr("正在合成联合三维图…"))
        maps = dict(self._scan_maps)
        self._submit_alignment("scan_merge", plan.reference, maps, self._merge_scanned_clouds,
                               maps, plan.poses)

    @staticmethod
    def _merge_scanned_clouds(maps, poses):
        merged = PointCloudMap(voxel_size=None, max_points=None)
        for rid, pose in poses.items():
            merged.add_frame(maps[rid].snapshot(), pose=pose)
        return merged

    def _watch_future(self, future: Future):
        self._operation = future
        self._operation_timer.start()

    def _poll_operation(self):
        self._poll_motion_localization()
        if self._alignment_future is not None:
            self._poll_alignment()
        if not self._operations:
            if self._alignment_future is None and self._motion is None:
                self._operation_timer.stop()
            return
        completed = []
        for robot_id, future in tuple(self._operations.items()):
            if not future.done():
                continue
            completed.append(robot_id)
            operation_kind = self._operation_kind.get(robot_id)
            try:
                future.result()
            except Exception as exc:
                logger.warning("pointcloud_capture_failed operation=%s device=%s error=%r",
                               operation_kind, robot_id, exc, exc_info=True)
                self._capture_failures.append(f"{self._robot_name(robot_id)}: {exc}")
                if operation_kind == "start":
                    self._active_robot_ids.discard(robot_id)
            else:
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
        failures, self._capture_failures = self._capture_failures, []
        if failures and self._stopping and self._active_robot_ids:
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
        self._scan_finished = True
        issues = self._scan_issues()
        logger.info("pointcloud_capture_finished devices=%r issues=%r status=%r",
                    self._cloud_summary(self._scan_maps, maps=self._scan_maps), issues, message)
        if self._scan_archive is not None:
            self._scan_archive.submit(
                f"capture-{self._scan_id}", self._scan_maps,
                dict(devices=self._cloud_summary(self._scan_maps, maps=self._scan_maps),
                     issues=issues, status=message,
                     reference=self._scan_alignment.reference if self._scan_alignment else None,
                     poses=self._scan_alignment.poses if self._scan_alignment else {}))
        self._active_robot_id = None
        self._active_robot_ids.clear()
        self._stopping = False
        self._operation = None
        self._operations.clear()
        self._operation_kind.clear()
        self._capture_failures.clear()
        self._operation_timer.stop()
        self._target_table.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._mark_robot_combo.setEnabled(True)
        self._reference_combo.setEnabled(True)
        self._mark_clear_btn.setEnabled(True)
        self._mark_canvas.set_marking(True)
        self._demo_btn.setEnabled(True)
        self._import_btn.setEnabled(True)
        if issues:
            message = tr("以下设备缺少有效采集点云或坐标系已变化：{names}",
                         names="、".join(self._robot_name(rid) for rid in issues))
        elif self._scan_alignment is not None:
            message = tr("采集已结束，可以合成联合三维图")
        self._status.setText(message)
        self._refresh_targets()

    def _on_capture_status(self, robot_id: str, point_map: PointCloudMap, running: bool, message: str):
        if robot_id not in self._active_robot_ids or point_map is not self._scan_maps.get(robot_id):
            return
        if not running:
            logger.info("pointcloud_capture_device_stopped devices=%r status=%r",
                        self._cloud_summary((robot_id,), maps=self._scan_maps), message)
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
        if robot_id not in self._active_robot_ids or point_map is not self._scan_maps.get(robot_id):
            return
        active = len(self._active_robot_ids)
        stats = tr("{n} 台设备采集中，当前帧 {frame} 点，累计地图 {total} 点",
                   n=active, frame=frame_points, total=accumulated_points)
        sampled = [self._robot_name(rid) for rid in sorted(self._active_robot_ids)
                   if self._scan_maps[rid].cap_reached]
        if sampled:
            stats += "\n" + tr("达到点数上限，已按空间采样：{names}", names="、".join(sampled))
        self._stats.setText(stats)
        self._update_mark_views()

    def _target_changed(self):
        """Compatibility hook for callers that used the old combo selector."""
        if not self._active_robot_ids and self._target_combo.currentData():
            self._selected_robot_ids = {self._target_combo.currentData()}
            self._selected_robot_id = self._target_combo.currentData()
            self._update_mark_views()

    def _load_demo(self):
        self._stop_preview()
        self._reset_scan()
        self._invalidate_alignment()
        self._map = PointCloudMap(points=synthetic_demo(2600, seed=7))
        self._capture_maps = {"offline": self._map}
        self._landmarks.clear()
        self._mark_canvas.set_marking(True)
        self._mark_robot_combo.blockSignals(True)
        self._mark_robot_combo.clear()
        self._mark_robot_combo.addItem(tr("离线示例"), "offline")
        self._mark_robot_combo.blockSignals(False)
        self._mark_robot_id = "offline"
        self._update_mark_views()
        self._stats.setText(tr("已加载离线示例，共 {n} 点", n=self._map.point_count))
        self._status.setText(tr("离线示例用于没有实机时检查三维视图和导出流程"))

    def _open_offline_nav(self):
        from offline_nav_dialog import OfflineNavDialog

        if self._offline_nav_window is None:
            try:
                window = OfflineNavDialog(self)  # Qt parent only; never pass the robot manager.
            except (OSError, ValueError) as exc:
                self._status.setText(tr("离线地图加载失败：{error}", error=str(exc)))
                return
            window.finished.connect(self._offline_nav_closed)
            self._offline_nav_window = window
        self._offline_nav_window.show()
        self._offline_nav_window.raise_()
        self._offline_nav_window.activateWindow()

    def _offline_nav_closed(self, _result):
        if self.sender() is self._offline_nav_window:
            self._offline_nav_window = None

    def _import_pcd(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("导入 PCD"), "", "PCD (*.pcd);;All files (*)")
        if not path:
            return
        try:
            imported = PointCloudMap.from_pcd(path, voxel_size=None, max_points=None)
        except Exception as exc:
            QMessageBox.warning(self, tr("导入失败"), str(exc))
            return
        self._stop_preview()
        self._reset_scan()
        self._invalidate_alignment()
        self._map = imported
        self._capture_maps = {"imported": self._map}
        self._landmarks.clear()
        self._mark_canvas.set_marking(True)
        self._mark_robot_combo.blockSignals(True)
        self._mark_robot_combo.clear()
        self._mark_robot_combo.addItem(Path(path).name, "imported")
        self._mark_robot_combo.blockSignals(False)
        self._mark_robot_id = "imported"
        self._update_mark_views()
        self._stats.setText(tr("已导入 {name}，共 {n} 点", name=Path(path).name, n=self._map.point_count))
        self._status.setText(tr("PCD 已加载"))

    def _output_map(self) -> Optional[PointCloudMap]:
        if self._scan_maps:
            if not self._scan_finished:
                return None
            return self._merged_map if len(self._scan_maps) > 1 else next(iter(self._scan_maps.values()))
        if len(self._capture_maps) > 1:
            return None
        return self._map

    def _current_points(self) -> Optional[np.ndarray]:
        map_obj = self._output_map()
        return map_obj.snapshot() if map_obj is not None else None

    def _output_unavailable(self, operation):
        if len(self._scan_maps) > 1 or len(self._capture_maps) > 1:
            self._log_output_blocked(operation, "unmerged")
            message = tr("请先确认配准、完成采集并合成联合三维图")
        else:
            self._log_output_blocked(operation, "empty")
            message = tr("请先完成采集、加载离线示例或导入 PCD。")
        QMessageBox.information(self, tr("没有点云"), message)

    def _open_viewer(self):
        points = self._current_points()
        if points is None or len(points) == 0:
            self._output_unavailable("view")
            return
        try:
            open_point_cloud_viewer(points, title=tr("三维点云"), parent=self)
        except Exception as exc:
            logger.exception("pointcloud_output_failed operation=view attempt=%s points=%d",
                             self._merged_attempt, len(points))
            QMessageBox.warning(self, tr("打开三维视图失败"), str(exc))
            return
        self._status.setText(tr("三维视图已打开，可拖拽旋转、滚轮缩放"))
        logger.info("pointcloud_output_finished operation=view attempt=%s points=%d",
                    self._merged_attempt, len(points))

    def _export_pcd(self):
        map_obj = self._output_map()
        if map_obj is None or map_obj.point_count == 0:
            self._output_unavailable("export")
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 PCD"), "unitree_map.pcd", "PCD (*.pcd)")
        if not path:
            return
        try:
            map_obj.export_pcd(path)
        except Exception as exc:
            logger.exception("pointcloud_output_failed operation=export attempt=%s points=%d",
                             self._merged_attempt, map_obj.point_count)
            QMessageBox.warning(self, tr("导出失败"), str(exc))
            return
        self._status.setText(tr("PCD 已导出：{name}", name=Path(path).name))
        logger.info("pointcloud_output_finished operation=export attempt=%s points=%d",
                    self._merged_attempt, map_obj.point_count)

    def _log_output_blocked(self, operation, reason):
        maps = self._scan_maps or self._capture_maps
        devices = self._selected_robot_ids | maps.keys()
        linked = _connected_poses(self._pair_edges, self._pair_root) if self._pair_root else {}
        logger.info(
            "pointcloud_output_blocked operation=%s reason=%s devices=%r "
            "confirmed_pairs=%d linked=%r missing=%r pending_candidate=%s attempt=%s",
            operation, reason, self._cloud_summary(devices, maps=maps), len(self._pair_edges),
            sorted(linked), sorted(devices - linked.keys()),
            self._pair_candidate is not None,
            self._alignment_job[2] if self._alignment_job else self._pair_attempt,
        )

    def done(self, result: int):
        if self._offline_nav_window is not None:
            self._offline_nav_window.close()
        self._request_motion_stop()
        self._stop_preview()
        self._cancel_alignment("dialog_closed")
        if self._alignment_executor is not None:
            self._alignment_executor.shutdown(wait=False, cancel_futures=True)
        self._alignment_executor = None
        self._stop_capture()
        super().done(result)

    def showEvent(self, event):
        self._mark_canvas.reset_view()
        self._comparison_canvas.reset_view()
        if self._alignment_executor is None:
            self._alignment_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pointcloud-align")
            self._update_mark_views()
        super().showEvent(event)
