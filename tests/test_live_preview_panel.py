import logging.handlers
import math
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
    from live_preview_panel import _HEIGHT_PALETTE, _PreviewSurface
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


def test_main_cloud_preview_recovers_after_timeout_without_resetting_camera(panel):
    control, manager, _ = panel
    control.on_selection_changed(["go2"])
    preview = control._live_preview
    camera = QImage(8, 6, QImage.Format.Format_RGB888)
    manager.live_preview_frame.emit("go2", camera)

    manager.live_preview_status.emit("go2", "cloud", "no_data")
    assert preview._cloud._message == "暂未收到雷达点云"
    manager.live_preview_cloud.emit("go2", np.array([[0.0, 0.0, 0.7]]))
    manager.live_preview_status.emit("go2", "cloud", "stalled")
    assert preview._cloud._points is None
    assert preview._cloud._message == "雷达点云已中断，等待恢复…"

    latest = np.array([[1.0, 1.0, 0.1]])
    manager.live_preview_cloud.emit("go2", latest)
    assert preview._cloud._points is latest
    assert preview._camera._frame is camera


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


def test_height_scale_uses_cloud_z_range_and_renders_a_gradient():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(320, 180)
    surface.set_points(np.array([[1.0, 0.0, -0.6], [1.0, 0.0, 2.4]]))
    app.processEvents()

    assert surface._height_range(surface._points) == (-0.6, 2.4)
    image = surface.grab().toImage()
    low = image.pixelColor(13, 158)
    high = image.pixelColor(13, 34)
    assert low.blue() > low.red()
    assert high.red() > high.blue()
    surface.close()


def test_default_top_view_sees_higher_points_in_front():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(320, 180)
    points = np.array([
        [1.0, 1.0, -1.0], [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
    ])

    pixels, depths, _radius = surface._project(points)
    assert surface._pitch == pytest.approx(math.pi / 2)
    assert pixels[0] == pytest.approx(pixels[1])
    assert depths[1] < depths[0]
    assert pixels[2, 0] == pytest.approx(160) and pixels[2, 1] < 90
    assert pixels[3, 0] > 160 and pixels[3, 1] == pytest.approx(90)
    assert pixels[4, 0] < 160 and pixels[4, 1] == pytest.approx(90)
    surface.set_points(points)
    app.processEvents()
    image = surface.grab().toImage()
    x, y = np.rint(pixels[1] * image.devicePixelRatio()).astype(int)
    assert image.pixelColor(int(x), int(y)) == _HEIGHT_PALETTE[-1]
    surface.close()


def test_reopened_live_point_cloud_resets_to_default_xy_view(panel):
    control, manager, _select = panel
    control.on_selection_changed(["go2"])
    cloud = control._live_preview._cloud
    points = np.array([[0.0, 1.0, 1.0]])
    manager.live_preview_cloud.emit("go2", points)
    assert cloud._points is points
    original_view = cloud._yaw, cloud._pitch, cloud._zoom
    cloud._yaw, cloud._pitch, cloud._zoom = 1.0, 0.5, 6.0

    control.on_selection_changed(["go2", "g1"])
    control.on_selection_changed(["go2"])

    assert (cloud._yaw, cloud._pitch, cloud._zoom) == original_view


def test_orientation_axes_follow_projection_and_hide_z_from_top_view():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(200, 130)
    surface.set_points(np.array([[1.0, 0.0, 0.5]]))
    app.processEvents()

    directions = surface._orientation_directions()
    assert directions[0] == pytest.approx([0.0, -1.0, 0.0])
    assert directions[1] == pytest.approx([1.0, 0.0, 0.0])
    assert directions[2] == pytest.approx([0.0, 0.0, -1.0])
    def renders_z_axis():
        image = surface.grab().toImage()
        return any(image.pixelColor(x, y) == QColor("#89b4fa")
                   for x in range(116, 192) for y in range(8, 80))

    assert not renders_z_axis()

    surface._yaw = math.pi / 3
    surface._pitch = math.pi / 4
    assert renders_z_axis()
    directions = surface._orientation_directions()
    pixels, _, _ = surface._project(np.eye(3), radius=1.0)
    for direction, pixel in zip(directions, pixels):
        offset = pixel - [100, 65]
        assert np.dot(direction[:2], offset) > 0
        assert np.linalg.det(np.stack((direction[:2], offset))) == pytest.approx(0.0)
    surface.close()


def test_flat_cloud_height_scale_renders_one_color():
    app = QApplication.instance() or QApplication([])
    surface = _PreviewSurface("点云")
    surface.resize(320, 180)
    surface.set_points(np.array([[1.0, 0.0, 7.25], [-1.0, 0.0, 7.25]]))
    app.processEvents()

    assert surface._height_range(surface._points) == (7.25, 7.25)
    image = surface.grab().toImage()
    assert image.pixelColor(13, 34) == image.pixelColor(13, 158)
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
    QTest.mouseMove(surface, QPoint(130, 60))
    QTest.mouseRelease(surface, Qt.MouseButton.LeftButton, pos=QPoint(130, 60))
    after_orbit, _depth, _radius = surface._project(point)
    assert surface._yaw != 0.0
    assert surface._pitch < math.pi / 2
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
