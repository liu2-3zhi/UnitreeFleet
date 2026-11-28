import logging.handlers
import os
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

with patch.object(logging.handlers, "RotatingFileHandler", return_value=logging.NullHandler()):
    from backend import STATUS_CONNECTED, STATUS_DISCONNECTED, RobotInfo, RobotManager
    from live_preview_panel import _PreviewSurface
    from main_window import ControlPanel, LogPanel


@pytest.fixture
def panel():
    app = QApplication.instance() or QApplication([])
    manager = RobotManager()
    for robot_id, robot_type in [("go2", "go2"), ("g1", "g1")]:
        robot = RobotInfo(robot_id, robot_id, robot_type)
        robot.status = STATUS_CONNECTED
        manager._robots[robot_id] = robot
    try:
        with patch.object(manager, "set_live_preview", create=True) as select:
            control = ControlPanel(manager, LogPanel())
            control.resize(750, 650)
            control.show()
            app.processEvents()
            try:
                yield control, manager, select
            finally:
                control.close()
    finally:
        manager.shutdown()
        manager._thread.join(3)


def test_preview_follows_single_device_and_connection_status(panel):
    control, manager, select = panel
    control.on_selection_changed(["go2"])
    select.assert_called_once_with("go2")
    assert control._live_preview.isVisible()

    control.on_selection_changed(["go2", "g1"])
    select.assert_called_with(None)
    assert control._live_preview.isHidden()

    control.on_selection_changed(["g1"])
    select.assert_called_with("g1")
    assert control._live_preview.isVisible()
    assert control._live_preview._cloud._message == "该设备暂不支持点云预览"

    manager.get_robot("g1").status = STATUS_DISCONNECTED
    manager.robot_status_changed.emit("g1", STATUS_DISCONNECTED, "")
    select.assert_called_with(None)
    assert control._live_preview._camera._message == "等待设备连接…"

    manager.get_robot("g1").status = STATUS_CONNECTED
    manager.robot_status_changed.emit("g1", STATUS_CONNECTED, "")
    select.assert_called_with("g1")


def test_live_surfaces_render_and_clear_data_for_the_selected_device(panel):
    control, manager, _ = panel
    control.on_selection_changed(["go2"])
    preview = control._live_preview
    frame = QImage(160, 90, QImage.Format.Format_RGB888)
    frame.fill(QColor("#ff0000"))
    points = np.array([[0.0, 0.0, 0.7], [1.0, 1.0, 0.1]])
    manager.live_preview_frame.emit("g1", frame)
    assert preview._camera._frame is None

    manager.live_preview_frame.emit("go2", frame)
    manager.live_preview_cloud.emit("go2", points)
    rendered = preview._camera.grab().toImage()
    assert rendered.pixelColor(rendered.width() // 2, rendered.height() // 2).red() == 255
    cloud = preview._cloud.grab().toImage()
    center = cloud.pixelColor(cloud.width() // 2, cloud.height() // 2)
    assert center.blue() >= center.red()
    assert preview._cloud._points is points

    control.on_selection_changed(["g1"])
    assert preview._camera._frame is None
    assert preview._cloud._points is None
    manager.live_preview_cloud.emit("go2", points)
    assert preview._cloud._points is None


def test_point_cloud_origin_projects_to_canvas_center_and_marker_is_drawn_last():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(320, 180)
    surface.set_points(np.array([[1.0, 0.0, 0.0]]))
    app.processEvents()

    projected, _depth, _radius = surface._project(np.zeros((1, 3)))
    assert projected[0] == pytest.approx([160.0, 90.0])

    image = surface.grab().toImage()
    assert image.pixelColor(160, 90) == QColor("#74c7ec")
    surface.close()


def test_point_cloud_supports_mouse_orbit_and_wheel_zoom():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(320, 180)
    surface.set_points(np.array([[1.0, 0.0, 0.0]]))
    surface.show()
    app.processEvents()

    point = np.array([[1.0, 0.0, 0.0]])
    initial, _depth, _radius = surface._project(point)
    QTest.mousePress(surface, Qt.MouseButton.LeftButton, pos=QPoint(100, 80))
    QTest.mouseMove(surface, QPoint(130, 100))
    QTest.mouseRelease(surface, Qt.MouseButton.LeftButton, pos=QPoint(130, 100))
    after_orbit, _depth, _radius = surface._project(point)
    assert (surface._yaw, surface._pitch) != pytest.approx((0.0, 0.58))
    assert after_orbit[0] != pytest.approx(initial[0])

    zoom_before = surface._zoom
    wheel = QWheelEvent(
        QPointF(160, 90), QPointF(160, 90), QPoint(), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(surface, wheel)
    after_zoom, _depth, _radius = surface._project(point)
    assert surface._zoom < zoom_before
    assert after_zoom[0] != pytest.approx(after_orbit[0])
    surface.close()
