"""Offline Three.js point-cloud viewer for UnitreeFleet."""

from __future__ import annotations

import atexit
import base64
import html
import json
import logging
import math
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from i18n import get_language, tr
from point_cloud_colors import AXIS_COLORS, HEIGHT_COLORS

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
    if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] == 3 and points.dtype.kind in "fiu":
        dtype = "<f4" if points.dtype.kind == "f" and points.dtype.itemsize <= 4 else "<f8"
        coordinates = points.astype(dtype, copy=False)
        if not np.isfinite(coordinates).all():
            raise ValueError("point coordinates must be finite")
    else:
        coordinates = np.asarray(normalize_points(points), dtype="<f8").reshape(-1, 3)
    point_count = len(coordinates)
    if point_count:
        # A height interval becomes a single draw range in both WebGL 1 and 2.
        coordinates = coordinates[np.argsort(coordinates[:, 2], kind="stable")]
    point_data = base64.b64encode(memoryview(coordinates).cast("B")).decode("ascii") if point_count else ""
    safe_title = str(title) if title is not None else "Point Cloud"
    english = get_language() == "en"
    count_label = "points" if english else "个点"
    context_lost_label = ("WebGL context lost; reload to restore" if english
                          else "WebGL 上下文已丢失，请重新加载")
    zoom_in_label = "Zoom in" if english else "放大"
    zoom_out_label = "Zoom out" if english else "缩小"
    reset_label = "Reset view" if english else "重置视图"
    height_label = tr("高度 (m)")
    height_filter_label = tr("筛选高度 (m)")
    min_label = tr("最低")
    max_label = tr("最高")
    show_all_label = tr("显示全部高度")
    palette_json = json.dumps(HEIGHT_COLORS)
    axes_palette_json = json.dumps(AXIS_COLORS)
    height_legend = ""
    height_filter = ""
    if point_count:
        low = float(coordinates[0, 2])
        high = float(coordinates[-1, 2])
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
        height_filter = f"""<div id="height-filter" aria-label="{height_filter_label}">
  <span>{height_filter_label}</span>
  <div id="height-range">
    <label>{min_label}<input id="min-height" type="number" step="any" value="{low!r}"></label>
    <label>{max_label}<input id="max-height" type="number" step="any" value="{high!r}"></label>
    <button id="reset-height" type="button" title="{show_all_label}" aria-label="{show_all_label}">↺</button>
  </div>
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
    #hud {{ position: fixed; top: 12px; left: 14px; max-width: max(56px, calc(100vw - 162px)); overflow-wrap: anywhere; padding: 8px 10px; background: rgba(16,21,28,.78); border: 1px solid #354454; border-radius: 4px; pointer-events: none; line-height: 1.45; }}
    #status {{ color: #f0c674; }}
    #height-scale {{ margin-top: 6px; }}
    #height-ramp {{ display: flex; gap: 6px; margin-top: 4px; font-variant-numeric: tabular-nums; }}
    #height-strip {{ width: 10px; height: clamp(56px, 24vh, 144px); }}
    #height-ticks {{ display: flex; flex-direction: column; justify-content: space-between; line-height: 1; }}
    #height-ticks:has(:only-child) {{ justify-content: center; }}
    #height-filter {{ margin-top: 8px; pointer-events: auto; }}
    #height-range {{ display: grid; grid-template-columns: 1fr 1fr auto; gap: 4px; align-items: center; margin-top: 4px; }}
    #height-range label {{ display: grid; grid-template-columns: auto minmax(0, 1fr); align-items: center; gap: 3px; font-size: 11px; }}
    #height-range input {{ width: 58px; min-width: 0; box-sizing: border-box; padding: 3px 4px; border: 1px solid #526273; border-radius: 3px; background: #10151c; color: #e5edf5; font: inherit; }}
    #reset-height {{ width: 25px; height: 25px; border: 1px solid #526273; border-radius: 3px; background: #1b2733; color: #e5edf5; cursor: pointer; }}
    #reset-height:hover {{ background: #2a3948; }}
    #origin-marker {{ position: fixed; top: 50%; left: 50%; width: 8px; height: 8px; box-sizing: content-box; transform: translate(-50%, -50%); border: 1px solid #e6f7ff; border-radius: 50%; background: #74c7ec; pointer-events: none; }}
    #orientation-axes {{ position: fixed; top: 12px; right: 14px; width: 76px; height: 72px; background: rgba(16,21,28,.9); border: 1px solid #354454; border-radius: 5px; pointer-events: none; }}
    #controls {{ position: fixed; top: 92px; right: 14px; display: flex; gap: 6px; }}
    .control {{ width: 34px; height: 34px; padding: 0; border: 1px solid #526273; border-radius: 4px; background: #1b2733; color: #e5edf5; font: 20px "Segoe UI Symbol", sans-serif; cursor: pointer; }}
    .control:hover {{ background: #2a3948; }}
    .control:focus-visible {{ outline: 2px solid #63b3ed; outline-offset: 2px; }}
  </style>
</head>
<body>
<canvas id="canvas" aria-label="3D point cloud"></canvas>
<canvas id="orientation-axes" width="76" height="72" aria-label="XY"></canvas>
{"<div id='origin-marker' aria-hidden='true'></div>" if point_count else ""}
<div id="hud"><strong id="title"></strong><br><span id="count" aria-live="polite"></span><br><span id="status" role="status" aria-live="polite"></span>{height_legend}{height_filter}</div>
<div id="controls">
  <button class="control" id="zoom-in" type="button" aria-label="{zoom_in_label}" title="{zoom_in_label}">+</button>
  <button class="control" id="zoom-out" type="button" aria-label="{zoom_out_label}" title="{zoom_out_label}">−</button>
  <button class="control" id="reset-view" type="button" aria-label="{reset_label}" title="{reset_label}">↻</button>
</div>
<script id="point-data" type="application/octet-stream" data-float-bytes="{coordinates.dtype.itemsize}">{point_data}</script>
<script>{three_source}</script>
<script>
"use strict";
const pointCount = {point_count};
const VIEWER_TITLE = {title_json};
document.getElementById("title").textContent = VIEWER_TITLE;
document.getElementById("count").textContent = pointCount.toLocaleString() + " {count_label}";
const canvas = document.getElementById("canvas");
const webgl = canvas.getContext("webgl2", {{antialias: true, preserveDrawingBuffer: false}})
  || canvas.getContext("webgl", {{antialias: true, preserveDrawingBuffer: false}});
if (!webgl) throw new Error("WebGL is unavailable");
const renderer = new THREE.WebGLRenderer({{canvas, context: webgl, antialias: true, preserveDrawingBuffer: false}});
const [maxViewportWidth, maxViewportHeight] = webgl.getParameter(webgl.MAX_VIEWPORT_DIMS);
const maxRenderbufferSize = webgl.getParameter(webgl.MAX_RENDERBUFFER_SIZE);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x10151c);
const orbitCamera = new THREE.PerspectiveCamera(45, 1, 0.001, 1000);
const topCamera = new THREE.OrthographicCamera();
let camera = topCamera;
const axesCanvas = document.getElementById("orientation-axes");
const axesContext = axesCanvas.getContext("2d");
const axesColors = {axes_palette_json};
// Native X is up, Y is right, and Z is toward the camera in the top view.
const nativeToScene = (x, y, z) => [y, z, -x];
const axesDirections = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(
  axis => new THREE.Vector3(...nativeToScene(...axis))
);
const positions = new Float32Array(pointCount * 3);
const colors = new Float32Array(pointCount * 3);
const dataElement = document.getElementById("point-data");
const floatBytes = Number(dataElement.dataset.floatBytes);
const heights = floatBytes === 4 ? new Float32Array(pointCount) : new Float64Array(pointCount);
let boundingRadius = pointCount ? 0.001 : 1;
{{
  const binary = atob(dataElement.textContent);
  dataElement.remove();
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
  const coordinates = new DataView(bytes.buffer);
  for (let index = 0; index < pointCount; index++) {{
    const offset = index * 3;
    const start = offset * floatBytes;
    const x = floatBytes === 4 ? coordinates.getFloat32(start, true) : coordinates.getFloat64(start, true);
    const y = floatBytes === 4 ? coordinates.getFloat32(start + 4, true) : coordinates.getFloat64(start + 8, true);
    const z = floatBytes === 4 ? coordinates.getFloat32(start + 8, true) : coordinates.getFloat64(start + 16, true);
    positions[offset] = y;
    positions[offset + 1] = z;
    positions[offset + 2] = -x;
    heights[index] = z;
    boundingRadius = Math.max(boundingRadius, Math.hypot(x, y, z));
  }}
}}
const heightColors = {palette_json}.map(hex => {{
  const value = Number.parseInt(hex.slice(1), 16);
  return [(value >> 16) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255];
}});
const minZ = heights[0];
const maxZ = heights[pointCount - 1];
const center = new THREE.Vector3();
const extent = boundingRadius * 2;
const zSpan = maxZ - minZ;
const color = new THREE.Color();
for (let index = 0; index < pointCount; index++) {{
  const height = zSpan > 0 ? (heights[index] - minZ) / zSpan : 0.5;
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
  const offset = index * 3;
  colors[offset] = color.r;
  colors[offset + 1] = color.g;
  colors[offset + 2] = color.b;
}}
const geometry = new THREE.BufferGeometry();
geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
geometry.boundingSphere = new THREE.Sphere(center, boundingRadius);
geometry.setDrawRange(0, pointCount);
const material = new THREE.PointsMaterial({{size: 3, vertexColors: true, sizeAttenuation: false}});
scene.add(new THREE.Points(geometry, material));
const sceneAxes = new THREE.AxesHelper(extent * 0.35);
sceneAxes.geometry.applyMatrix4(new THREE.Matrix4().makeBasis(...axesDirections));
sceneAxes.setColors(...axesColors.map(color => new THREE.Color(color)));
scene.add(sceneAxes);
const TOP_PITCH = Math.PI / 2;
let yaw = 0, pitch = TOP_PITCH, distance = extent * 2.8;
let renderPending = false;
let fitted = false;
function drawOrientationAxes(axisCount) {{
  if (!axesContext) return;
  axesCanvas.setAttribute("aria-label", axisCount === 2 ? "XY" : "XYZ");
  const context = axesContext;
  context.setTransform(axesCanvas.width / 76, 0, 0, axesCanvas.height / 72, 0, 0);
  context.clearRect(0, 0, 76, 72);
  const inverse = camera.quaternion.clone().invert();
  const axes = axesDirections.slice(0, axisCount).map((direction, index) => {{
    const axis = direction.clone().applyQuaternion(inverse);
    return {{
      x: 38 + axis.x * 20, y: 36 - axis.y * 20, depth: axis.z,
      color: axesColors[index], label: "XYZ"[index],
      collapsed: Math.hypot(axis.x, axis.y) < 0.12
    }};
  }});
  context.lineWidth = 1.5;
  for (const axis of [...axes].sort((a, b) => a.depth - b.depth)) {{
    context.strokeStyle = context.fillStyle = axis.color;
    context.beginPath();
    if (axis.collapsed) {{
      context.arc(38, 36, 4, 0, Math.PI * 2);
      context.stroke();
      context.beginPath();
      if (axis.depth > 0) {{
        context.arc(38, 36, 1.8, 0, Math.PI * 2);
        context.fill();
      }} else {{
        context.moveTo(36, 34);
        context.lineTo(40, 38);
        context.moveTo(36, 38);
        context.lineTo(40, 34);
        context.stroke();
      }}
    }} else {{
      context.moveTo(38, 36);
      context.lineTo(axis.x, axis.y);
      context.stroke();
      context.beginPath();
      context.arc(axis.x, axis.y, 2.3, 0, Math.PI * 2);
      context.fill();
    }}
  }}
  context.font = "bold 11px Segoe UI, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  const placed = [];
  for (const axis of axes) {{
    const angle = axis.collapsed ? 3 * Math.PI / 4 : Math.atan2(axis.y - 36, axis.x - 38);
    let x, y;
    for (const step of [0, 1, -1, 2, -2, 3, -3, 4]) {{
      const offset = angle + step * Math.PI / 4;
      x = axis.x + 11 * Math.cos(offset);
      y = axis.y + 11 * Math.sin(offset);
      if (x < 5 || x > 71 || y < 7 || y > 65) continue;
      if (placed.some(label => Math.abs(label.x - x) < 10 && Math.abs(label.y - y) < 14)) continue;
      if (axes.some(tip => Math.abs(tip.x - x) < 5 && Math.abs(tip.y - y) < 7)) continue;
      break;
    }}
    placed.push({{x, y}});
    context.fillStyle = axis.color;
    context.fillText(axis.label, x, y);
  }}
}}
function render() {{
  const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
  const screenScale = window.devicePixelRatio || 1;
  const renderScale = Math.min(screenScale,
    Math.min(maxViewportWidth, maxRenderbufferSize) / width,
    Math.min(maxViewportHeight, maxRenderbufferSize) / height);
  if (renderer.getPixelRatio() !== renderScale) renderer.setPixelRatio(renderScale);
  renderer.setSize(width, height, false);
  const axesWidth = Math.round(76 * screenScale), axesHeight = Math.round(72 * screenScale);
  if (axesCanvas.width !== axesWidth) axesCanvas.width = axesWidth;
  if (axesCanvas.height !== axesHeight) axesCanvas.height = axesHeight;
  const aspect = width / height;
  const verticalFov = THREE.MathUtils.degToRad(orbitCamera.fov);
  const halfFovTangent = Math.tan(verticalFov / 2);
  const horizontalFov = 2 * Math.atan(halfFovTangent * aspect);
  const limitingFov = Math.min(verticalFov, horizontalFov);
  const fitDistance = boundingRadius / Math.sin(limitingFov / 2) * 1.08;
  if (!fitted) distance = fitDistance;
  fitted = true;
  const topView = pitch >= TOP_PITCH - 1e-6;
  camera = topView ? topCamera : orbitCamera;
  const cameraDistance = topView ? Math.max(distance, boundingRadius * 1.05) : distance;
  if (topView) {{
    const halfHeight = distance * halfFovTangent;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.right = halfHeight * aspect;
    camera.left = -camera.right;
  }} else {{
    camera.aspect = aspect;
  }}
  camera.near = Math.max(extent / 10000, 0.000001);
  camera.far = Math.max(cameraDistance + extent, 1);
  camera.updateProjectionMatrix();
  const sinPitch = topView ? 1 : Math.sin(pitch);
  const cosPitch = topView ? 0 : Math.cos(pitch);
  const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw);
  camera.position.set(cameraDistance * cosPitch * sinYaw, cameraDistance * sinPitch, cameraDistance * cosPitch * cosYaw);
  camera.up.set(-sinPitch * sinYaw, cosPitch, -sinPitch * cosYaw);
  camera.lookAt(center);
  const axisCount = topView ? 2 : 3;
  sceneAxes.geometry.setDrawRange(0, axisCount * 2);
  renderer.render(scene, camera);
  drawOrientationAxes(axisCount);
  renderPending = false;
}}
function requestRender() {{
  if (renderPending) return;
  renderPending = true;
  requestAnimationFrame(render);
}}
const minHeightInput = document.getElementById("min-height");
const maxHeightInput = document.getElementById("max-height");
const resetHeightButton = document.getElementById("reset-height");
function heightBoundary(height, inclusive) {{
  let lo = 0, hi = pointCount;
  while (lo < hi) {{
    const middle = Math.floor((lo + hi) / 2);
    if (heights[middle] < height || (inclusive && heights[middle] === height)) lo = middle + 1;
    else hi = middle;
  }}
  return lo;
}}
function applyHeightFilter() {{
  if (!minHeightInput || !maxHeightInput) return;
  const minimum = Number.parseFloat(minHeightInput.value);
  const maximum = Number.parseFloat(maxHeightInput.value);
  const status = document.getElementById("status");
  if (!Number.isFinite(minimum) || !Number.isFinite(maximum)) {{
    status.textContent = "{tr("请输入有效的高度")}";
    return;
  }}
  if (minimum > maximum) {{
    status.textContent = "{tr("最低高度必须小于或等于最高高度")}";
    return;
  }}
  const start = heightBoundary(minimum, false);
  const end = heightBoundary(maximum, true);
  const visible = end - start;
  geometry.setDrawRange(start, visible);
  document.getElementById("count").textContent = visible === pointCount
    ? pointCount.toLocaleString() + " {count_label}"
    : visible.toLocaleString() + " / " + pointCount.toLocaleString() + " {count_label}";
  status.textContent = "";
  requestRender();
}}
if (minHeightInput && maxHeightInput) {{
  minHeightInput.addEventListener("change", applyHeightFilter);
  maxHeightInput.addEventListener("change", applyHeightFilter);
  resetHeightButton.addEventListener("click", () => {{
    minHeightInput.value = String(minZ);
    maxHeightInput.value = String(maxZ);
    applyHeightFilter();
  }});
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
