"""Offline-testable, fail-closed terrain evidence for ONE Go2 and ONE live scan.

This module never starts/stops a robot. SUPPORTED is evidence at the calibrated
spatial resolution, not an authorization, a traversability proof, or confirmation
of being stopped. A controller must recheck on each cycle and stop/withhold
motion on HAZARD, UNKNOWN, timeout, session change or missed updates. This veto
never inhibits a stop or emergency stop.

The patch test cannot establish load-bearing strength, friction, glass, dynamic
obstacles or features smaller than the qualified detection resolution. A trusted
independent ground plane is mandatory; irregular/unmodelled terrain is not
certified by extrapolating across holes.

Inputs are in a gravity-aligned frame whose origin is the body center at capture:
+X forward, +Y left, +Z up, metres, positive yaw counterclockwise (rad/s).
The adapter must supply directly observed per-scan XYZ endpoints, not a PCD,
accumulated map, inferred free space or reconstructed floor. It must verify the
extrinsics, heading/tilt, self filtering, timing and independent ground reference
(e.g. verified stance/contact geometry). Neither the raw odom/map preview nor
LidarSourceClock's coarse-stamp receipt-time fallback establishes these facts.
No real-platform calibration, blind-zone exemption or sensor adapter is shipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from enum import Enum
from numbers import Real

import numpy as np


class TerrainState(str, Enum):
    SUPPORTED = "supported"
    HAZARD = "hazard"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TerrainCalibration:
    """All values required; only valid for the recorded site, gait, load and unit.

    Feet extents are maxima over the entire gait/footfall, from the body center,
    not positions of the feet in a snapshot. Position margin includes the
    worst-case spatial, pose, swing-foot, slip and tracking errors not already
    included in those extents. Stop latency is a measured upper bound after
    assessment (including controller cycle/communication/actuation). Brake
    decelerations are simultaneous guaranteed lower bounds. Validate all four
    travel directions, combined yaw, speed transitions, terrain and sensor FOV.
    Coverage cell size and height thresholds must resolve the minimum hazard
    at the worst usable range; no point-only method rules out sub-resolution holes.
    """

    calibration_id: str
    body_length_m: float
    body_width_m: float
    foot_front_m: float
    foot_back_m: float
    foot_left_m: float
    foot_right_m: float
    position_margin_m: float
    coverage_cell_m: float
    max_scan_age_s: float
    max_sync_skew_s: float
    stop_latency_s: float
    min_brake_mps2: float
    min_yaw_brake_radps2: float
    max_speed_mps: float
    max_yaw_rate_radps: float
    ground_tolerance_m: float
    max_drop_m: float
    max_rise_m: float
    max_grade: float  # max rise/run of the independent plane


@dataclass(frozen=True)
class BodyGroundFrame:
    """Fields are adapter attestations, not derivable from an XYZ array alone.

    All times are in the controller's monotonic clock. live_verified includes
    verified source time, not merely fresh receipt of an old frame; session_id
    binds the device AND connection epoch. ground_plane is (a,b,c), where
    z_ground=a*x+b*y+c in this frame. None/unverified means no ground model.
    """

    points: object
    session_id: str
    calibration_id: str
    frame_id: str
    live_verified: bool
    captured_monotonic: float | None
    received_monotonic: float | None
    transform_monotonic: float | None
    ground_monotonic: float | None
    ground_plane: tuple[float, float, float] | None
    ground_verified: bool = False


@dataclass(frozen=True)
class MotionSample:
    """(vx, vy, yaw_rate) actual and requested. A zero request is NOT zero speed.

    envelope_verified attests that each body-frame velocity component is bounded
    by the interval spanned by measured, requested and zero from acquisition to
    rest, subject to the calibrated margin. This excludes unmodelled acceleration,
    previous commands, gait changes or controller overshoot; if unknown, do not
    set this flag. A command alone is not a measurement.
    """

    session_id: str
    measured_at: float
    measured: tuple[float, float, float]
    requested: tuple[float, float, float]
    envelope_verified: bool = False


@dataclass(frozen=True)
class TerrainAssessment:
    state: TerrainState
    reason: str
    bounds_xy: tuple[float, float, float, float] | None = None  # xmin,ymin,xmax,ymax
    required_patches: int = 0
    observed_patches: int = 0  # patches with positive ground-band observations
    witness_xy: tuple[float, float] | None = None


# Processing limits, not tunable physical safety thresholds. Never sample away
# a hazardous return merely to meet a budget.
_MAX_POINTS = 250_000
_MAX_PATCHES = 100_000


def _number(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _vec3(value):
    if not isinstance(value, (tuple, list, np.ndarray)):
        return False
    try:
        return len(value) == 3 and all(_number(x) for x in value)
    except TypeError:
        return False


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def _calibrated(c):
    return (isinstance(c, TerrainCalibration) and _identifier(c.calibration_id)
            and all(_number(getattr(c, f.name)) and getattr(c, f.name) > 0
                    for f in fields(c) if f.name != 'calibration_id')
            and 2 * c.ground_tolerance_m < min(c.max_drop_m, c.max_rise_m))


def _swept_bounds(c, measured, requested, age):
    """Enclose continuous stopping sweep; no distance between sampled poses is skipped."""
    vx = (0., measured[0], requested[0])
    vy = (0., measured[1], requested[1])
    speed = math.hypot(max(map(abs, vx)), max(map(abs, vy)))
    yaw_rate = max(abs(measured[2]), abs(requested[2]))
    if speed > c.max_speed_mps or yaw_rate > c.max_yaw_rate_radps:
        return None
    delay = age + c.stop_latency_s
    travel = speed * (delay + 0.5 * speed / c.min_brake_mps2)
    yaw = yaw_rate * (delay + 0.5 * yaw_rate / c.min_yaw_brake_radps2)
    horizon = delay + speed / c.min_brake_mps2
    if not all(math.isfinite(x) for x in (travel, yaw, horizon)):
        return None

    # A vector rotated by up to yaw moves at most chord * its length. Bound
    # the velocity-direction error integrated along the path and the rotation
    # of all body/footprint corners. A rectangle over-approximates diagonal
    # and curved motion; extra unknown cells may conservatively block travel.
    chord = 2 * math.sin(0.5 * min(math.pi, yaw))
    slip = chord * travel
    front, back = (max(c.body_length_m / 2, foot) for foot in (c.foot_front_m, c.foot_back_m))
    left, right = (max(c.body_width_m / 2, foot) for foot in (c.foot_left_m, c.foot_right_m))
    radius = math.hypot(max(front, back), max(left, right))
    corner_shift = chord * radius

    def extent(reach, component):
        body = min(radius, reach + corner_shift)
        displacement = min(travel, max(0., component) * horizon + slip)
        return body + displacement + c.position_margin_m

    return (-extent(back, -min(vx)), -extent(right, -min(vy)),
            extent(front, max(vx)), extent(left, max(vy)))


def assess_terrain(frame: BodyGroundFrame, motion: MotionSample, calibration: TerrainCalibration | None,
                   *, now: float, expected_session: str) -> TerrainAssessment:
    """Assess current terrain evidence only. Unknown and hazardous results both veto travel."""
    unknown = TerrainState.UNKNOWN
    hazard = TerrainState.HAZARD
    if not _calibrated(calibration):
        return TerrainAssessment(unknown, 'uncalibrated')
    c = calibration
    if not isinstance(frame, BodyGroundFrame) or not isinstance(motion, MotionSample):
        return TerrainAssessment(unknown, 'missing_input')
    if (not _identifier(expected_session) or frame.session_id != expected_session
            or motion.session_id != expected_session or frame.calibration_id != c.calibration_id):
        return TerrainAssessment(unknown, 'session_or_calibration_mismatch')
    if frame.live_verified is not True or frame.frame_id != 'body_flu_level':
        return TerrainAssessment(unknown, 'unverified_frame')
    captured = frame.captured_monotonic
    times = (now, captured, frame.received_monotonic, frame.transform_monotonic,
             frame.ground_monotonic, motion.measured_at)
    if not all(_number(t) and t >= 0 for t in times):
        return TerrainAssessment(unknown, 'unverified_clock')
    if (not captured <= frame.received_monotonic <= now or now - captured > c.max_scan_age_s
            or any(t > now or now - t > c.max_scan_age_s or abs(t - captured) > c.max_sync_skew_s
                   for t in (frame.transform_monotonic, frame.ground_monotonic, motion.measured_at))):
        return TerrainAssessment(unknown, 'stale_or_unsynchronized')
    if not _vec3(frame.ground_plane) or frame.ground_verified is not True or frame.ground_plane[2] >= 0:
        return TerrainAssessment(unknown, 'unverified_ground')
    gx, gy, gz = frame.ground_plane
    if math.hypot(gx, gy) > c.max_grade:
        return TerrainAssessment(hazard, 'grade')
    if not _vec3(motion.measured) or not _vec3(motion.requested) or motion.envelope_verified is not True:
        return TerrainAssessment(unknown, 'unverified_motion')
    bounds = _swept_bounds(c, motion.measured, motion.requested, now - captured)
    if bounds is None or not all(math.isfinite(x) for x in bounds):
        return TerrainAssessment(unknown, 'outside_motion_model')

    # Require four subpatches per cell, even on footprint boundaries; no
    # interpolation, no credit for repeated endpoints in the same subpatch.
    scaled = [v / c.coverage_cell_m for v in bounds]
    if not all(math.isfinite(v) and abs(v) < _MAX_PATCHES for v in scaled):
        return TerrainAssessment(unknown, 'coverage_budget', bounds)
    x0, y0, x1, y1 = map(math.floor, scaled)
    x0, y0, x1, y1 = 2*x0, 2*y0, 2*(x1+1), 2*(y1+1)
    nx, ny = x1-x0, y1-y0
    required = nx*ny
    if required > _MAX_PATCHES:
        return TerrainAssessment(unknown, 'coverage_budget', bounds, required)
    try:
        p = np.asarray(frame.points)
    except (TypeError, ValueError):
        return TerrainAssessment(unknown, 'invalid_points', bounds, required)
    if (p.ndim != 2 or p.shape[1] != 3 or not 0 < len(p) <= _MAX_POINTS
            or p.dtype.kind not in 'iuf' or not np.isfinite(p).all()):
        return TerrainAssessment(unknown, 'invalid_points', bounds, required)
    step = c.coverage_cell_m/2
    area = ((p[:, 0] >= x0*step) & (p[:, 0] < x1*step) &
            (p[:, 1] >= y0*step) & (p[:, 1] < y1*step))
    patch = p[area].astype(np.float64, copy=False)
    with np.errstate(over='ignore', invalid='ignore'):
        height = patch[:, 2] - (gx*patch[:, 0] + gy*patch[:, 1] + gz)
    if not np.isfinite(height).all():
        return TerrainAssessment(unknown, 'unmodelled_surface', bounds, required)
    ij = np.floor(patch[:, :2]/step).astype(np.int64)
    ix, iy = ij[:, 0]-x0, ij[:, 1]-y0
    if np.any((ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)):
        return TerrainAssessment(unknown, 'coverage_index_error', bounds, required)
    hits = np.zeros(required, dtype=bool)
    support = np.abs(height) <= c.ground_tolerance_m
    hits[(iy*nx+ix)[support]] = True
    observed = int(np.count_nonzero(hits))
    for mask, state, reason in ((height <= -c.max_drop_m, hazard, 'drop'),
                                (height >= c.max_rise_m, hazard, 'rise'),
                                (~support, unknown, 'unmodelled_surface')):
        idx = np.flatnonzero(mask)
        if len(idx):
            return TerrainAssessment(state, reason, bounds, required, observed,
                                     tuple(map(float, patch[idx[0], :2])))
    if observed != required:
        missing = int(np.argmin(hits))
        witness = ((x0 + missing % nx + .5)*step, (y0 + missing // nx + .5)*step)
        return TerrainAssessment(unknown, 'missing_ground', bounds, required, observed, witness)
    return TerrainAssessment(TerrainState.SUPPORTED, 'observed_ground', bounds, required, observed)
