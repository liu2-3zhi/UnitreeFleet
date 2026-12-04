"""Pure conversion of a recorded single scan for offline terrain shadow evaluation.

There is no I/O, host-clock fallback, robot connection or execution interface.
The recorder, not the point array, must establish provenance: observed endpoints
of one de-skewed (or time-qualified) sensor scan, measured rigid installation,
positively identified self returns, ground/contact model, body state and source
time mappings within their qualified errors. Flags are assertions by that
adapter, not signatures or independent proof of a physical installation.
Historical timestamps are evaluated only on their explicitly supplied timeline.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

from go2_terrain_safety import (BodyGroundFrame, MotionSample, TerrainAssessment, TerrainState,
                                TerrainCalibration, _calibrated, _number, assess_terrain)

_MAX_POINTS = 250_000  # computational budget; never keep a partial scan on overflow


def _snapshot(value, shape, *, mask=False):
    """Owned, bytes-backed immutable array, or None on failed shape/type checks."""
    try:
        if not isinstance(value, (tuple, list, np.ndarray)) or len(value) > _MAX_POINTS:
            return None
        if not isinstance(value, np.ndarray) and len(shape) == 2 and any(
                not isinstance(row, (list, tuple, np.ndarray)) or len(row) != shape[1]
                for row in value):
            return None
        data = np.asarray(value)
        if (data.ndim != len(shape) or any(n is not None and n != actual
                                          for n, actual in zip(shape, data.shape))
                or not data.size or (data.dtype.kind != 'b' if mask else data.dtype.kind not in 'fiu')):
            return None
        data = np.asarray(data, dtype=np.bool_ if mask else np.float64)
        if not mask and not np.isfinite(data).all():
            return None
        # Unlike setflags(write=False) on an owning ndarray, the bytes owner cannot
        # be made writable after validating the snapshot.
        return np.frombuffer(data.tobytes(order='C'), dtype=data.dtype).reshape(data.shape)
    except (ValueError, TypeError, OverflowError):
        return None


@dataclass(frozen=True)
class CaptureBinding:
    robot_id: str
    connection_epoch: int
    odom_session: str
    calibration_id: str
    clock_id: str  # mapped monotonic domain/boot, not merely the word "monotonic"


@dataclass(frozen=True, eq=False)
class SensorMount:
    """p_body = R_sensor_to_body @ p_sensor + sensor_origin_in_body, metres."""
    binding: CaptureBinding
    sensor_frame: str
    rotation_sensor_to_body: object
    translation_sensor_in_body_m: object
    verified: bool

    def __post_init__(self):
        object.__setattr__(self, 'rotation_sensor_to_body', _snapshot(self.rotation_sensor_to_body, (3, 3)))
        object.__setattr__(self, 'translation_sensor_in_body_m', _snapshot(self.translation_sensor_in_body_m, (3,)))


@dataclass(frozen=True, eq=False)
class RecordedScan:
    binding: CaptureBinding
    sensor_frame: str
    captured_at: float | None
    received_at: float | None
    points: object
    self_mask: object  # True ONLY for positively identified self returns; one bool per raw point
    source_kind: str  # 'single_sensor_scan'; never a fused/registered cloud
    clock_verified: bool
    self_filter_verified: bool

    def __post_init__(self):
        object.__setattr__(self, 'points', _snapshot(self.points, (None, 3)))
        object.__setattr__(self, 'self_mask', _snapshot(self.self_mask, (None,), mask=True))


@dataclass(frozen=True, eq=False)
class RecordedBody:
    """Attitude maps measured body vectors (FLU) into a Z-up gravity/world basis.

    Input linear velocity is measured AT the body center, in body axes (not
    sensor-origin velocity). Angular velocity is the body gyro vector in rad/s.
    The independent ground model is z_body = a*x_body + b*y_body + c, metres.
    The logged command already uses horizontal heading-aligned FLU (vx, vy,
    d_heading/dt); it is not a substitute for measured twist.
    """
    binding: CaptureBinding
    attitude_at: float | None
    body_to_gravity: object
    ground_at: float | None
    ground_plane_body: object
    motion_at: float | None
    linear_velocity_body: object
    angular_velocity_body: object
    command_at: float | None
    requested_level: object
    clock_verified: bool
    attitude_verified: bool
    ground_verified: bool
    envelope_verified: bool

    def __post_init__(self):
        for name in ('body_to_gravity', 'ground_plane_body', 'linear_velocity_body',
                     'angular_velocity_body', 'requested_level'):
            object.__setattr__(self, name, _snapshot(getattr(self, name), (3, 3) if
                                                     name == 'body_to_gravity' else (3,)))


@dataclass(frozen=True, eq=False)
class ShadowConversion:
    ok: bool
    reason: str
    frame: BodyGroundFrame | None = None
    motion: MotionSample | None = None
    session_id: str | None = None
    _calibration: TerrainCalibration | None = field(default=None, repr=False)
    _command_at: float | None = field(default=None, repr=False)

    @property
    def motion_authorized(self):
        return False


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 256


def _valid_key(key):
    return (isinstance(key, CaptureBinding) and type(key.connection_epoch) is int
            and key.connection_epoch >= 0 and
            all(_text(v) for v in (key.robot_id, key.odom_session, key.calibration_id, key.clock_id)))


def _so3(matrix):
    return (matrix is not None and np.max(np.abs(matrix)) <= 1.000001 and
            np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6, rtol=0.) and
            abs(np.linalg.det(matrix) - 1.) <= 1e-6)


def _session(key):
    # Structured encoding avoids collisions between user-defined identifiers.
    return 'shadow:' + json.dumps([key.robot_id, key.connection_epoch, key.odom_session,
                                   key.calibration_id, key.clock_id], separators=(',', ':'))


def convert_shadow_capture(scan, body, mount, *, expected, calibration, replay_now):
    """Return a converted immutable snapshot or a rejected result with no points.

    replay_now must come from the archived experiment's mapped monotonic domain.
    The exported frame is ALWAYS live_verified=False, even on success. Only
    assess_shadow can use it here as qualified historical evidence.
    """
    def reject(reason):
        return ShadowConversion(False, reason)

    if not (isinstance(scan, RecordedScan) and isinstance(body, RecordedBody)
            and isinstance(mount, SensorMount) and _valid_key(expected)):
        return reject('invalid_input')
    for part in (scan, body, mount):
        if not _valid_key(part.binding) or part.binding != expected:
            return reject('binding_mismatch')
    if not _calibrated(calibration) or calibration.calibration_id != expected.calibration_id:
        return reject('calibration_mismatch')
    reserved = {'map', 'world', 'odom', 'odometry', 'earth', 'global', 'base_link', 'body', 'body_flu_level'}
    if (not _text(scan.sensor_frame) or not _text(mount.sensor_frame) or scan.sensor_frame != mount.sensor_frame or
            any(part in reserved for part in scan.sensor_frame.lower().split('/')) or
            not _text(scan.source_kind) or scan.source_kind != 'single_sensor_scan'):
        return reject('not_sensor_scan')
    if scan.clock_verified is not True or body.clock_verified is not True:
        return reject('clock_unverified')
    stamps = (scan.captured_at, body.attitude_at, body.ground_at, body.motion_at, body.command_at)
    if not all(_number(t) and t >= 0 for t in (*stamps, scan.received_at, replay_now)):
        return reject('missing_time')
    if (not scan.captured_at <= scan.received_at <= replay_now or
            any(not 0 <= replay_now - t <= calibration.max_scan_age_s for t in stamps) or
            max(stamps) - min(stamps) > calibration.max_sync_skew_s):
        return reject('stale_or_unsynchronized')
    if scan.points is None:
        return reject('invalid_points')
    if (scan.self_filter_verified is not True or scan.self_mask is None or
            len(scan.self_mask) != len(scan.points) or np.all(scan.self_mask)):
        return reject('self_filter_unverified')
    if (mount.verified is not True or mount.translation_sensor_in_body_m is None or
            not _so3(mount.rotation_sensor_to_body)):
        return reject('extrinsics_unverified')
    if body.attitude_verified is not True or not _so3(body.body_to_gravity):
        return reject('attitude_unverified')
    if body.ground_verified is not True or body.ground_plane_body is None:
        return reject('ground_unverified')
    if (body.envelope_verified is not True or body.requested_level is None or
            body.linear_velocity_body is None or body.angular_velocity_body is None):
        return reject('motion_unverified')

    # Project the body forward axis onto the horizontal plane, removing global
    # yaw but NOT roll/pitch. FLU-left in the new frame is up cross forward.
    rotation = body.body_to_gravity
    forward = rotation[:, 0]
    horizontal = math.hypot(forward[0], forward[1])
    if horizontal < 1e-4:
        return reject('heading_undefined')
    c, s = forward[:2] / horizontal
    level_from_gravity = np.array(((c, s, 0.), (-s, c, 0.), (0., 0., 1.)))
    level_from_body = level_from_gravity @ rotation
    with np.errstate(over='ignore', invalid='ignore'):
        body_points = scan.points[~scan.self_mask] @ mount.rotation_sensor_to_body.T + mount.translation_sensor_in_body_m
        points = _snapshot(body_points @ level_from_body.T, (None, 3))
        # n_body dot p_body = intercept; normal rotates about the same origin.
        a, b, intercept = body.ground_plane_body
        normal = level_from_body @ (-a, -b, 1.)
        if not np.isfinite(normal).all() or normal[2] <= 1e-6 or intercept >= 0:
            return reject('invalid_ground_plane')
        ground = (-normal[0]/normal[2], -normal[1]/normal[2], intercept/normal[2])
        velocity = level_from_body @ body.linear_velocity_body
        forward_derivative = np.cross(rotation @ body.angular_velocity_body, forward)
        yaw_rate = (forward[0]*forward_derivative[1] - forward[1]*forward_derivative[0]) / horizontal**2
    if points is None or not all(map(math.isfinite, (*ground, *velocity, yaw_rate))):
        return reject('unrepresentable_geometry')

    session = _session(expected)
    frame = BodyGroundFrame(points, session, expected.calibration_id, 'body_flu_level', False,
                            scan.captured_at, scan.received_at, body.attitude_at, body.ground_at,
                            tuple(map(float, ground)), True)
    motion = MotionSample(session, body.motion_at, (float(velocity[0]), float(velocity[1]), float(yaw_rate)),
                          tuple(map(float, body.requested_level)), envelope_verified=True)
    return ShadowConversion(True, 'converted_offline', frame, motion, session, calibration, body.command_at)


def assess_shadow(conversion, calibration, *, replay_now):
    """Use the real terrain evaluator in a frozen shadow session, never authorize motion."""
    if not isinstance(conversion, ShadowConversion) or not conversion.ok:
        reason = conversion.reason if isinstance(conversion, ShadowConversion) else 'invalid_conversion'
        return TerrainAssessment(TerrainState.UNKNOWN, reason)
    if not _calibrated(calibration) or conversion._calibration != calibration:
        return TerrainAssessment(TerrainState.UNKNOWN, 'calibration_mismatch')
    if (not _number(replay_now) or not _number(conversion._command_at) or
            not 0 <= replay_now - conversion._command_at <= calibration.max_scan_age_s):
        return TerrainAssessment(TerrainState.UNKNOWN, 'stale_or_unsynchronized')
    frame, motion = conversion.frame, conversion.motion
    if (not isinstance(frame, BodyGroundFrame) or not isinstance(motion, MotionSample)
            or not isinstance(conversion.session_id, str) or not conversion.session_id.startswith('shadow:')
            or frame.session_id != conversion.session_id or motion.session_id != conversion.session_id
            or frame.live_verified is not False):
        return TerrainAssessment(TerrainState.UNKNOWN, 'invalid_shadow_binding')
    # This attestation is private and valid only in the archived timeline, not
    # returned to a caller/transport. The persistent frame remains non-live.
    historical = replace(frame, live_verified=True)
    return assess_terrain(historical, motion, calibration, now=replay_now,
                          expected_session=conversion.session_id)
