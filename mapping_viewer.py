"""Offline Three.js point-cloud viewer for UnitreeFleet."""

from __future__ import annotations

import html
import json
import logging
import math
import os
import sys
import tempfile
import atexit
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from i18n import get_language, tr
from point_cloud_colors import HEIGHT_COLORS

logger = logging.getLogger(__name__)
_VIEWER_FILES: set[Path] = set()


def _cleanup_viewer_files() -> None:
    for path in tuple(_VIEWER_FILES):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove point-cloud viewer %s", path, exc_info=True)
        finally:
            _VIEWER_FILES.discard(path)


atexit.register(_cleanup_viewer_files)


def normalize_points(points: Iterable[Any]) -> list[list[float]]:
    """Convert point records to finite ``[x, y, z]`` triples."""
    if points is None:
        raise TypeError("points must be an iterable of point records")
    shape = getattr(points, "shape", None)
    if shape is not None and len(shape) == 2 and shape[1] == 3:
        points = points.tolist()
    normalized: list[list[float]] = []
    for index, point in enumerate(points):
        try:
            if isinstance(point, Mapping):
                values = (point["x"], point["y"], point["z"])
            elif all(hasattr(point, axis) for axis in ("x", "y", "z")):
                values = (point.x, point.y, point.z)
            elif isinstance(point, Sequence) and not isinstance(point, (str, bytes, bytearray)):
                if len(point) < 3:
                    raise ValueError("a sequence must contain at least three values")
                values = (point[0], point[1], point[2])
            else:
                raise ValueError("expected an x/y/z mapping, object, or sequence")
            converted = [float(value) for value in values]
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"invalid point at index {index}: {exc}") from exc
        if not all(math.isfinite(value) for value in converted):
            raise ValueError(f"invalid point at index {index}: coordinates must be finite")
        normalized.append(converted)
    return normalized


def _three_source() -> str:
    """Load the bundled Three.js UMD build, including PyInstaller resources."""
    candidates = [Path(__file__).with_name("three.min.js")]
    if getattr(sys, "_MEIPASS", None):
        candidates.append(Path(sys._MEIPASS) / "three.min.js")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError("three.min.js is missing from the application bundle")


def build_point_cloud_html(points: Iterable[Any], title: str = "Point Cloud") -> str:
    """Build a self-contained HTML document with a Three.js point cloud."""
    normalized = normalize_points(points)
    safe_title = str(title) if title is not None else "Point Cloud"
    points_json = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    english = get_language() == "en"
    count_label = "points" if english else "个点"
    context_lost_label = ("WebGL context lost; reload to restore" if english
                          else "WebGL 上下文已丢失，请重新加载")
    zoom_in_label = "Zoom in" if english else "放大"
    zoom_out_label = "Zoom out" if english else "缩小"
    reset_label = "Reset view" if english else "重置视图"
    height_label = tr("高度 (m)")
    palette_json = json.dumps(HEIGHT_COLORS)
    height_legend = ""
    if normalized:
        low = min(point[2] for point in normalized)
        high = max(point[2] for point in normalized)
        if high > low:
            decimals = min(8, max(2, math.ceil(-math.log10(high - low)) + 1))
            values = [high, (low + high) / 2, low]
            gradient = "linear-gradient(to top, " + ", ".join(HEIGHT_COLORS) + ")"
        else:
            decimals = 2
            values = [low]
            gradient = HEIGHT_COLORS[len(HEIGHT_COLORS) // 2]
        ticks = "".join(f"<span>{value:.{decimals}f}</span>" for value in values)
        height_legend = f"""<div id="height-scale" aria-label="{height_label}">
  <span>{height_label}</span>
  <div id="height-ramp"><div id="height-strip" style="background:{gradient}"></div><div id="height-ticks">{ticks}</div></div>
</div>"""
    title_json = (json.dumps(safe_title, ensure_ascii=False)
                  .replace("<", "\\u003c")
                  .replace(">", "\\u003e")
                  .replace("&", "\\u0026"))
    document_title = html.escape(safe_title, quote=True)
    three_source = _three_source()
    return f'''<!doctype html>
<html lang="{"en" if english else "zh-CN"}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{document_title}</title>
  <style>
    :root {{ color-scheme: dark; }}
    html, body {{ width: 100%; height: 100%; margin: 0; overflow: hidden; background: #10151c; color: #d8e1ea; font: 13px "Segoe UI", sans-serif; }}
    #canvas {{ display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }}
    #canvas.dragging {{ cursor: grabbing; }}
    #hud {{ position: fixed; top: 12px; left: 14px; padding: 8px 10px; background: rgba(16,21,28,.78); border: 1px solid #354454; border-radius: 4px; pointer-events: none; line-height: 1.45; }}
    #status {{ color: #f0c674; }}
    #height-scale {{ margin-top: 6px; }}
    #height-ramp {{ display: flex; gap: 6px; margin-top: 4px; font-variant-numeric: tabular-nums; }}
    #height-strip {{ width: 10px; height: clamp(56px, 24vh, 144px); }}
    #height-ticks {{ display: flex; flex-direction: column; justify-content: space-between; line-height: 1; }}
    #height-ticks:has(:only-child) {{ justify-content: center; }}
    #origin-marker {{ position: fixed; top: 50%; left: 50%; width: 8px; height: 8px; box-sizing: content-box; transform: translate(-50%, -50%); border: 1px solid #e6f7ff; border-radius: 50%; background: #74c7ec; pointer-events: none; }}
    #controls {{ position: fixed; top: 12px; right: 14px; display: flex; gap: 6px; }}
    .control {{ width: 34px; height: 34px; padding: 0; border: 1px solid #526273; border-radius: 4px; background: #1b2733; color: #e5edf5; font: 20px "Segoe UI Symbol", sans-serif; cursor: pointer; }}
    .control:hover {{ background: #2a3948; }}
    .control:focus-visible {{ outline: 2px solid #63b3ed; outline-offset: 2px; }}
  </style>
</head>
<body>
<canvas id="canvas" aria-label="3D point cloud"></canvas>
{"<div id='origin-marker' aria-hidden='true'></div>" if normalized else ""}
<div id="hud"><strong id="title"></strong><br><span id="count"></span><br><span id="status" role="status" aria-live="polite"></span>{height_legend}</div>
<div id="controls">
  <button class="control" id="zoom-in" type="button" aria-label="{zoom_in_label}" title="{zoom_in_label}">+</button>
  <button class="control" id="zoom-out" type="button" aria-label="{zoom_out_label}" title="{zoom_out_label}">−</button>
  <button class="control" id="reset-view" type="button" aria-label="{reset_label}" title="{reset_label}">↻</button>
</div>
<script>{three_source}</script>
<script>
"use strict";
const POINTS = {points_json};
const VIEWER_TITLE = {title_json};
document.getElementById("title").textContent = VIEWER_TITLE;
document.getElementById("count").textContent = POINTS.length.toLocaleString() + " {count_label}";
const canvas = document.getElementById("canvas");
const webgl = canvas.getContext("webgl2", {{antialias: true, preserveDrawingBuffer: false}})
  || canvas.getContext("webgl", {{antialias: true, preserveDrawingBuffer: false}});
if (!webgl) throw new Error("WebGL is unavailable");
const renderer = new THREE.WebGLRenderer({{canvas, context: webgl, antialias: true, preserveDrawingBuffer: false}});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x10151c);
const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1000);
const positions = new Float32Array(POINTS.length * 3);
const colors = new Float32Array(POINTS.length * 3);
const heightColors = {palette_json}.map(hex => {{
  const value = Number.parseInt(hex.slice(1), 16);
  return [(value >> 16) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255];
}});
let minZ = Infinity;
let maxZ = -Infinity;
let boundingRadius = 0.001;
for (let index = 0; index < POINTS.length; index++) {{
  const point = POINTS[index];
  const displayPoint = [point[0], point[2], -point[1]];
  positions.set(displayPoint, index * 3);
  minZ = Math.min(minZ, point[2]);
  maxZ = Math.max(maxZ, point[2]);
  boundingRadius = Math.max(boundingRadius, Math.hypot(...displayPoint));
}}
if (!POINTS.length) boundingRadius = 1;
const center = new THREE.Vector3();
const extent = boundingRadius * 2;
const zSpan = maxZ - minZ;
const color = new THREE.Color();
for (let index = 0; index < POINTS.length; index++) {{
  const height = zSpan > 0 ? (POINTS[index][2] - minZ) / zSpan : 0.5;
  const position = height * (heightColors.length - 1);
  const start = Math.floor(position);
  const amount = position - start;
  const from = heightColors[start];
  const to = heightColors[Math.min(start + 1, heightColors.length - 1)];
  color.setRGB(
    from[0] + (to[0] - from[0]) * amount,
    from[1] + (to[1] - from[1]) * amount,
    from[2] + (to[2] - from[2]) * amount,
    THREE.SRGBColorSpace
  );
  colors.set([color.r, color.g, color.b], index * 3);
}}
const geometry = new THREE.BufferGeometry();
geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
const material = new THREE.PointsMaterial({{size: 3, vertexColors: true, sizeAttenuation: false}});
scene.add(new THREE.Points(geometry, material));
scene.add(new THREE.AxesHelper(extent * 0.35));
const TOP_PITCH = Math.PI / 2;
let yaw = 0, pitch = TOP_PITCH, distance = extent * 2.8;
let renderPending = false;
let fitted = false;
function render() {{
  const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
  renderer.setSize(width, height, false); camera.aspect = width / height;
  camera.near = Math.max(extent / 10000, 0.000001); camera.far = Math.max(extent * 100, 1);
  camera.updateProjectionMatrix();
  const verticalFov = THREE.MathUtils.degToRad(camera.fov);
  const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * camera.aspect);
  const limitingFov = Math.min(verticalFov, horizontalFov);
  const fitDistance = boundingRadius / Math.sin(limitingFov / 2) * 1.08;
  if (!fitted) distance = fitDistance;
  fitted = true;
  const sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);
  const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw);
  camera.position.set(distance * cosPitch * sinYaw, distance * sinPitch, distance * cosPitch * cosYaw);
  camera.up.set(-sinPitch * sinYaw, cosPitch, -sinPitch * cosYaw);
  camera.lookAt(center); renderer.render(scene, camera); renderPending = false;
}}
function requestRender() {{
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(render);
}}
let dragging = false, lastX = 0, lastY = 0;
canvas.addEventListener("pointerdown", event => {{ dragging = true; lastX = event.clientX; lastY = event.clientY; canvas.classList.add("dragging"); canvas.setPointerCapture(event.pointerId); }});
canvas.addEventListener("pointermove", event => {{
  if (!dragging) return;
  yaw -= (event.clientX - lastX) * 0.01;
  pitch = Math.max(-TOP_PITCH, Math.min(TOP_PITCH, pitch + (event.clientY - lastY) * 0.01));
  lastX = event.clientX; lastY = event.clientY; requestRender();
}});
function stopDragging(event) {{
  if (!dragging) return;
  dragging = false; canvas.classList.remove("dragging");
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
}}
canvas.addEventListener("pointerup", stopDragging);
canvas.addEventListener("pointercancel", stopDragging);
canvas.addEventListener("wheel", event => {{ event.preventDefault(); distance = Math.max(extent * 0.08, Math.min(extent * 100, distance * Math.exp(event.deltaY * 0.001))); requestRender(); }}, {{passive: false}});
document.getElementById("zoom-in").addEventListener("click", () => {{ distance = Math.max(extent * 0.08, distance * 0.8); requestRender(); }});
document.getElementById("zoom-out").addEventListener("click", () => {{ distance = Math.min(extent * 100, distance * 1.25); requestRender(); }});
document.getElementById("reset-view").addEventListener("click", () => {{ yaw = 0; pitch = TOP_PITCH; fitted = false; requestRender(); }});
window.addEventListener("resize", requestRender);
canvas.addEventListener("webglcontextlost", event => {{ event.preventDefault(); document.getElementById("status").textContent = "{context_lost_label}"; }});
requestRender();
</script>
</body>
</html>'''


def open_point_cloud_viewer(points: Iterable[Any], title: str = "Point Cloud", parent=None) -> Path:
    """Write the offline viewer and open it in the system browser."""
    del parent
    html_document = build_point_cloud_html(points, title)
    descriptor, temporary_path = tempfile.mkstemp(prefix="unitreefleet-point-cloud-", suffix=".html")
    os.close(descriptor)
    output = Path(temporary_path)
    output.write_text(html_document, encoding="utf-8", newline="\n")
    _VIEWER_FILES.add(output)
    opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(output.resolve())))
    if not opened:
        logger.warning("Could not open point-cloud viewer at %s", output)
    return output


def cleanup_point_cloud_viewer(path: os.PathLike[str] | str) -> None:
    """Remove a viewer HTML file created by :func:`open_point_cloud_viewer`."""
    output = Path(path)
    _VIEWER_FILES.discard(output)
    output.unlink(missing_ok=True)


__all__ = ["build_point_cloud_html", "cleanup_point_cloud_viewer", "normalize_points", "open_point_cloud_viewer"]
