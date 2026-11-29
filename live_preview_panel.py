"""Camera and LiDAR views for the selected robot."""

import math

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from i18n import tr
from point_cloud_colors import AXIS_COLORS, HEIGHT_COLORS


_TOP_PITCH = math.pi / 2
_HEIGHT_STEPS = 65


def _height_palette():
    rgb = np.array([QColor(color).getRgb()[:3] for color in HEIGHT_COLORS])
    positions = np.linspace(0.0, 1.0, len(rgb))
    steps = np.linspace(0.0, 1.0, _HEIGHT_STEPS)
    channels = [np.interp(steps, positions, column) for column in rgb.T]
    return tuple(QColor(*color) for color in np.rint(channels).astype(int).T.tolist())


_HEIGHT_PALETTE = _height_palette()
_HEIGHT_ARGB = np.asarray([color.rgba() for color in _HEIGHT_PALETTE], dtype=np.uint32)


class _PreviewSurface(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setAccessibleName(title)
        self.setMinimumHeight(130)
        self.setMaximumHeight(180)
        self.setMouseTracking(True)
        self._drag_button = Qt.MouseButton.NoButton
        self._dragging = False
        self._last_mouse = QPoint()
        self.clear("")
        self.reset_view()

    def reset_view(self):
        """Restore the default top-down XY view."""
        self._yaw = 0.0
        self._pitch = _TOP_PITCH
        self._zoom = 2.8
        self._pan = QPoint()
        if self._drag_button != Qt.MouseButton.NoButton:
            self._drag_button = Qt.MouseButton.NoButton
            self._dragging = False
            self.setCursor(self._idle_cursor())
        self.update()

    def clear(self, message):
        self._frame = None
        self._points = None
        self._message = message
        self._view_ready = False
        self._height_scale_width = 0
        self.update()

    def set_frame(self, frame):
        self._frame = frame
        self.update()

    def set_points(self, points):
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (3,):
            self._points = None
        else:
            self._points = values
        if self._points is not None and len(self._points):
            self._view_ready = True
        self.update()

    def mousePressEvent(self, event):
        if (event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton)
                and self._points is not None and len(self._points)
                and self._drag_button == Qt.MouseButton.NoButton):
            self._drag_button = event.button()
            self._last_mouse = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def _drag_to(self, current):
        delta = current - self._last_mouse
        if not self._dragging and delta.manhattanLength() < QApplication.startDragDistance():
            return
        self._dragging = True
        self._last_mouse = current
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if self._drag_button == Qt.MouseButton.LeftButton:
            self._yaw += delta.x() * 0.012
            self._pitch = max(-_TOP_PITCH, min(_TOP_PITCH, self._pitch + delta.y() * 0.012))
        else:
            self._pan += delta
        self.update()

    def mouseMoveEvent(self, event):
        if self._drag_button != Qt.MouseButton.NoButton:
            self._drag_to(event.position().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == self._drag_button:
            self._drag_to(event.position().toPoint())
            clicked = not self._dragging and event.button() == Qt.MouseButton.LeftButton
            self._drag_button = Qt.MouseButton.NoButton
            self._dragging = False
            self.setCursor(self._idle_cursor())
            if clicked:
                self._on_view_click(event.position())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _idle_cursor(self):
        return Qt.CursorShape.ArrowCursor

    def _on_view_click(self, position):
        pass

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            self._zoom = max(0.65, min(12.0, self._zoom * math.exp(-delta / 1200.0)))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11111b"))
        if self._frame is not None:
            size = self._frame.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            bounds = QRect(QPointF(0, 0).toPoint(), size)
            bounds.moveCenter(self.rect().center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(bounds, self._frame)
        elif self._points is not None and len(self._points):
            self._paint_points(painter)
        else:
            painter.setPen(QColor("#a6adc8"))
            painter.drawText(self.rect().adjusted(8, 0, -8, 0),
                             int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                             self._message)

    def _paint_points(self, painter):
        pixels, depths, radius = self._project(self._points)
        height_range = self._height_range(self._points)
        self._draw_grid(painter, radius)
        self._draw_height_points(painter, pixels, depths, self._points[:, 2], height_range)
        self._draw_height_scale(painter, height_range)

        # The sensor/body origin is the stable reference for this view.  It is
        # drawn last so dense point returns cannot hide the marker.
        origin = self._project(np.zeros((1, 3), dtype=np.float64), radius)[0][0]
        ox, oy = round(float(origin[0])), round(float(origin[1]))
        painter.setPen(QPen(QColor("#e6f7ff"), 2))
        painter.setBrush(QColor("#74c7ec"))
        painter.drawEllipse(QPoint(ox, oy), 5, 5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#74c7ec"), 1))
        painter.drawEllipse(QPoint(ox, oy), 9, 9)
        self._draw_orientation_axes(painter)

    @staticmethod
    def _height_range(*clouds):
        bounds = [(float(cloud[:, 2].min()), float(cloud[:, 2].max()))
                  for cloud in clouds if len(cloud)]
        if not bounds:
            return 0.0, 0.0
        lows, highs = zip(*bounds)
        return min(lows), max(highs)

    def _draw_height_points(self, painter, pixels, depths, heights, height_range, *, opacity=1.0):
        low, high = height_range
        if high > low:
            levels = np.clip((heights - low) / (high - low), 0.0, 1.0)
            bins = np.rint(levels * (_HEIGHT_STEPS - 1)).astype(int)
        else:
            bins = np.full(len(heights), _HEIGHT_STEPS // 2, dtype=int)
        pixel_ratio = self.devicePixelRatioF()
        width = round(self.width() * pixel_ratio)
        height = round(self.height() * pixel_ratio)
        coordinates = np.rint(pixels * pixel_ratio).astype(np.int32)
        inside = ((coordinates[:, 0] >= 0) & (coordinates[:, 0] < width)
                  & (coordinates[:, 1] >= 0) & (coordinates[:, 1] < height))
        if not np.any(inside):
            return
        indices = np.flatnonzero(inside)
        pixel_ids = coordinates[indices, 1] * width + coordinates[indices, 0]
        visible_depths = depths[indices]
        nearest = np.full(width * height, np.inf, dtype=np.float64)
        np.minimum.at(nearest, pixel_ids, visible_depths)
        visible = visible_depths == nearest[pixel_ids]
        winners = np.full(width * height, -1, dtype=np.intp)
        np.maximum.at(winners, pixel_ids[visible], indices[visible])
        occupied = winners >= 0
        raster = np.zeros(width * height, dtype=np.uint32)
        raster[occupied] = _HEIGHT_ARGB[bins[winners[occupied]]]
        image = QImage(raster.data, width, height, width * raster.itemsize,
                       QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(pixel_ratio)
        painter.save()
        painter.setOpacity(opacity)
        painter.drawImage(0, 0, image)
        painter.restore()

    def _draw_height_scale(self, painter, height_range):
        painter.save()
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        low, high = height_range
        varied = high > low
        decimals = min(8, max(2, math.ceil(-math.log10(high - low)) + 1)) if varied else 2
        strip = QRect(8, 28, 10, max(1, self.height() - 46))
        title = tr("高度 (m)")
        metrics = painter.fontMetrics()
        center_y = strip.y() + strip.height() // 2
        ticks = [(center_y, f"{low:.{decimals}f}")]
        if varied:
            ticks = [(strip.y() + 3, f"{high:.{decimals}f}"),
                     (center_y, f"{(low + high) / 2:.{decimals}f}"),
                     (strip.bottom() + 1, f"{low:.{decimals}f}")]
        label_x = strip.right() + 7
        label_width = max(metrics.horizontalAdvance(text) for _, text in ticks)
        width = max(metrics.horizontalAdvance(title) + 16, label_x + label_width + 5)
        self._height_scale_width = width + 3
        painter.fillRect(QRect(3, 5, width, self.height() - 10), QColor(17, 17, 27, 222))
        painter.setPen(QColor("#cdd6f4"))
        painter.drawText(8, 19, title)
        if varied:
            gradient = QLinearGradient(0, strip.bottom(), 0, strip.y())
            for index, color in enumerate(HEIGHT_COLORS):
                gradient.setColorAt(index / (len(HEIGHT_COLORS) - 1), QColor(color))
            painter.fillRect(strip, gradient)
        else:
            painter.fillRect(strip, _HEIGHT_PALETTE[_HEIGHT_STEPS // 2])
        for y, text in ticks:
            painter.drawLine(strip.right(), y, label_x - 3, y)
            painter.drawText(label_x, y + 4, text)
        painter.restore()

    def _project(self, points, radius=None):
        values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if radius is None:
            radius = max(float(np.linalg.norm(values, axis=1).max(initial=0.0)), 0.5)
        directions = self._camera_directions(values)
        distance = self._zoom * radius
        depths = distance + directions[:, 2]
        focal = max(1.0, min(self.width(), self.height()) * 0.82)
        scale = (focal / distance if self._is_top_view()
                 else focal / np.maximum(depths[:, None], radius * 0.08))
        center = [self.width() * 0.5 + self._pan.x(), self.height() * 0.5 + self._pan.y()]
        pixels = center + directions[:, :2] * scale
        return pixels, depths, radius

    def _is_top_view(self):
        return self._pitch >= _TOP_PITCH - 1e-6

    def _camera_directions(self, values):
        yaw, pitch = self._yaw, self._pitch
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        # Use +X as screen-up and +Y as screen-right in the initial top view.
        horizontal = values[:, 1] * cos_yaw - values[:, 0] * sin_yaw
        forward = values[:, 1] * sin_yaw + values[:, 0] * cos_yaw
        cos_pitch, sin_pitch = (0.0, 1.0) if self._is_top_view() else (math.cos(pitch), math.sin(pitch))
        vertical = values[:, 2] * cos_pitch + forward * sin_pitch
        depth = forward * cos_pitch - values[:, 2] * sin_pitch
        return np.column_stack((horizontal, -vertical, depth))

    def _orientation_directions(self):
        return self._camera_directions(np.eye(3))

    def _draw_orientation_axes(self, painter):
        bounds = QRectF(self.width() - 84, 8, 76, 72)
        origin = bounds.center()
        axis_count = 2 if self._is_top_view() else 3
        directions = self._orientation_directions()[:axis_count]
        tips = [origin + QPointF(x * 20, y * 20) for x, y, _ in directions]
        colors = [QColor(color) for color in AXIS_COLORS[:axis_count]]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#313244"), 1))
        painter.setBrush(QColor(17, 17, 27, 230))
        painter.drawRoundedRect(bounds, 5, 5)

        for index in np.argsort(directions[:, 2])[::-1]:
            tip, color = tips[index], colors[index]
            x, y, depth = directions[index]
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(color)
            if math.hypot(x, y) < 0.12:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(origin, 4, 4)
                if depth < 0:
                    painter.setBrush(color)
                    painter.drawEllipse(origin, 1.8, 1.8)
                else:
                    for sign in (-1, 1):
                        painter.drawLine(origin + QPointF(-2, -2 * sign),
                                         origin + QPointF(2, 2 * sign))
            else:
                painter.drawLine(origin, tip)
                painter.drawEllipse(tip, 2.3, 2.3)

        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        used = []
        for index, (tip, color) in enumerate(zip(tips, colors)):
            dx, dy, _ = directions[index]
            angle = math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.12 else 3 * math.pi / 4
            for step in (0, 1, -1, 2, -2, 3, -3, 4):
                offset = angle + step * math.pi / 4
                center = tip + QPointF(11 * math.cos(offset), 11 * math.sin(offset))
                label = QRectF(center.x() - 5, center.y() - 7, 10, 14)
                if (bounds.contains(label)
                        and not any(label.intersects(previous) for previous in used)
                        and not any(label.contains(other) for other in tips)):
                    break
            used.append(label)
            painter.setPen(color)
            painter.drawText(label, int(Qt.AlignmentFlag.AlignCenter), "XYZ"[index])
        painter.restore()

    def _draw_grid(self, painter, radius):
        grid_radius = max(radius, 0.5)
        step = max(0.25, grid_radius / 4.0)
        values = np.arange(-grid_radius, grid_radius + step * 0.5, step)
        painter.setPen(QPen(QColor("#252538"), 1))
        for value in values:
            for line in (
                np.array([[-grid_radius, value, 0.0], [grid_radius, value, 0.0]]),
                np.array([[value, -grid_radius, 0.0], [value, grid_radius, 0.0]]),
            ):
                projected, _depth, _ = self._project(line, grid_radius)
                painter.drawLine(QPointF(*projected[0]), QPointF(*projected[1]))
        for axis, color in zip(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), AXIS_COLORS):
            line = np.array([[0.0, 0.0, 0.0], [axis[0] * grid_radius, axis[1] * grid_radius, 0.0]])
            projected, _depth, _ = self._project(line, grid_radius)
            painter.setPen(QPen(QColor(color), 1))
            painter.drawLine(QPointF(*projected[0]), QPointF(*projected[1]))


class LivePreviewPanel(QWidget):
    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self._manager = manager
        self._selection = None
        self._active_robot_id = None

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 5, 6, 2)
        row.setSpacing(6)
        self._camera = self._add_view(row, tr("摄像头"))
        self._cloud = self._add_view(row, tr("实时三维点云"))
        self.hide()

        manager.live_preview_frame.connect(self._on_frame)
        manager.live_preview_cloud.connect(self._on_cloud)
        manager.live_preview_status.connect(self._on_status)

    @staticmethod
    def _add_view(row, title):
        column = QVBoxLayout()
        column.setSpacing(3)
        heading = QLabel(title)
        heading.setStyleSheet("color:#a6adc8; padding-left:2px;")
        column.addWidget(heading)
        surface = _PreviewSurface(title)
        if title == tr("实时三维点云"):
            surface.setToolTip(tr("左键拖拽旋转视角，右键拖拽平移，滚轮缩放"))
        column.addWidget(surface)
        row.addLayout(column, 1)
        return surface

    def set_robot(self, robot_id, connected, supports_lidar):
        selection = (robot_id, connected, supports_lidar) if robot_id else None
        if selection == self._selection:
            return
        if selection and (not self._selection or self._selection[0] != robot_id):
            self._cloud.reset_view()
        self._selection = selection
        self.setVisible(selection is not None)

        waiting = tr("等待设备连接…")
        self._camera.clear(tr("等待摄像头画面…") if connected else waiting)
        cloud_message = tr("等待点云…") if connected else waiting
        self._cloud.clear(cloud_message if supports_lidar else tr("该设备暂不支持点云预览"))

        target = robot_id if connected else None
        if target != self._active_robot_id:
            self._active_robot_id = target
            self._manager.set_live_preview(target)

    def _on_frame(self, robot_id, frame):
        if robot_id == self._active_robot_id:
            self._camera.set_frame(frame)

    def _on_cloud(self, robot_id, points):
        if robot_id == self._active_robot_id:
            self._cloud.set_points(points)

    def _on_status(self, robot_id, channel, status):
        if robot_id != self._active_robot_id:
            return
        view = self._camera if channel == "camera" else self._cloud
        if status == "no_data":
            view.clear(tr("暂未收到雷达点云") if channel == "cloud" else tr("暂未收到数据"))
        elif status == "stalled" and channel == "cloud":
            view.clear(tr("雷达点云已中断，等待恢复…"))
        elif status == "error":
            view.clear(tr("预览连接失败"))
