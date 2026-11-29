import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QUrl

from mapping_viewer import (
    build_point_cloud_html,
    cleanup_point_cloud_viewer,
    normalize_points,
    open_point_cloud_viewer,
)


class MappingViewerTests(unittest.TestCase):
    def test_normalize_points_accepts_sequences_and_xyz_mappings(self):
        points = normalize_points([(1, 2, 3), {"x": 4, "y": 5, "z": 6}])

        self.assertEqual(points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_normalize_points_accepts_numpy_map_snapshots(self):
        points = normalize_points(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))

        self.assertEqual(points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_html_embeds_points_without_network_dependencies(self):
        html = build_point_cloud_html([(1, 2, 3)], title="测试点云")

        self.assertIn("测试点云", html)
        self.assertIn('id="zoom-in"', html)
        self.assertIn('id="zoom-out"', html)
        self.assertIn('id="reset-view"', html)
        self.assertIn('canvas.getContext("webgl2"', html)
        self.assertIn('canvas.getContext("webgl"', html)
        self.assertIn("1.0,2.0,3.0", html)
        self.assertNotIn("<script src=", html.lower())
        self.assertNotIn("<link rel=\"preload\"", html.lower())

    def test_html_escapes_title_inside_inline_script(self):
        html = build_point_cloud_html([], title="</script><script>alert(1)")

        self.assertNotIn("</script><script>alert", html)
        self.assertIn("\\u003c/script\\u003e", html)

    def test_html_uses_unitree_axes_pixel_points_and_event_driven_render(self):
        html = build_point_cloud_html([(1, 2, 3)], title="Axes")

        self.assertIn("const nativeToScene = (x, y, z) => [y, z, -x]", html)
        self.assertIn("nativeToScene(...POINTS[index])", html)
        self.assertIn("new THREE.Vector3(...nativeToScene(...axis))", html)
        self.assertIn("sceneAxes.geometry.applyMatrix4(new THREE.Matrix4().makeBasis(...axesDirections))", html)
        self.assertIn("size: 3, vertexColors: true, sizeAttenuation: false", html)
        self.assertIn("window.addEventListener(\"resize\", requestRender)", html)
        self.assertNotIn("renderer.render(scene, camera); requestAnimationFrame(render)", html)

    def test_html_has_metric_height_legend_and_top_down_reset(self):
        html = build_point_cloud_html([(1, 2, -0.6), (4, 5, 2.4)])

        self.assertIn('id="height-scale"', html)
        self.assertIn('aria-label="高度 (m)"', html)
        self.assertIn("2.40", html)
        self.assertIn("-0.60", html)
        self.assertIn("const TOP_PITCH = Math.PI / 2", html)
        self.assertIn("const topCamera = new THREE.OrthographicCamera()", html)
        self.assertIn("camera = topView ? topCamera : orbitCamera", html)
        self.assertIn("yaw = 0; pitch = TOP_PITCH;", html)

    def test_html_contains_camera_relative_orientation_inset(self):
        with patch("mapping_viewer._three_source", return_value=""):
            html = build_point_cloud_html([(1, 2, 3)])

        self.assertIn('id="orientation-axes"', html)
        self.assertIn('width="76" height="72"', html)
        self.assertIn("camera.quaternion.clone().invert()", html)
        self.assertIn('axisCount === 2 ? "XY" : "XYZ"', html)
        self.assertIn("sceneAxes.geometry.setDrawRange(0, axisCount * 2)", html)
        self.assertIn("drawOrientationAxes(axisCount);", html)

    def test_height_filter_starts_at_exact_extrema_and_omits_empty_cloud(self):
        with patch("mapping_viewer._three_source", return_value=""):
            html = build_point_cloud_html([(100, 200, 0.10000001), (-100, -200, -0.01000002)])
            empty_html = build_point_cloud_html([])

        self.assertIn('id="min-height" type="number" step="any" value="-0.01000002"', html)
        self.assertIn('id="max-height" type="number" step="any" value="0.10000001"', html)
        self.assertIn('id="reset-height"', html)
        self.assertNotIn('id="height-filter"', empty_html)

    def test_cleanup_viewer_removes_temporary_file(self):
        with patch("mapping_viewer.QDesktopServices.openUrl", return_value=True):
            output = open_point_cloud_viewer([(0, 0, 0)])

        self.assertTrue(output.is_file())
        cleanup_point_cloud_viewer(output)
        self.assertFalse(output.exists())

    def test_open_viewer_writes_html_and_opens_local_url(self):
        with patch("mapping_viewer.QDesktopServices.openUrl", return_value=True) as open_url:
            output = open_point_cloud_viewer([(0, 0, 0)], title="Offline viewer")

        self.addCleanup(lambda: output.unlink(missing_ok=True))
        self.assertTrue(output.is_file())
        self.assertEqual(output.suffix, ".html")
        open_url.assert_called_once()
        opened_url = open_url.call_args.args[0]
        self.assertIsInstance(opened_url, QUrl)
        self.assertEqual(Path(opened_url.toLocalFile()), output)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8").split("const POINTS = ", 1)[1].split(";", 1)[0]), [[0.0, 0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
