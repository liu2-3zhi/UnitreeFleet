"""Ground-frame helpers for coarse multi-robot alignment and formation holding."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def ground_marker_values(marker) -> tuple[float, float, float, float]:
    """Return x, y, z and yaw in radians from a marker record or sequence."""
    if isinstance(marker, Mapping):
        x = marker.get("x_m", marker.get("x", 0.0))
        y = marker.get("y_m", marker.get("y", 0.0))
        z = marker.get("z_m", marker.get("z", 0.0))
        if "yaw_deg" in marker:
            yaw = math.radians(float(marker["yaw_deg"]))
        else:
            yaw = marker.get("yaw_rad", marker.get("yaw", 0.0))
        values = (x, y, z, yaw)
    elif isinstance(marker, Sequence) and not isinstance(marker, (str, bytes)):
        if len(marker) != 4:
            raise ValueError("ground marker must contain x, y, z and yaw")
        values = tuple(marker)
    else:
        raise ValueError("ground marker must be a mapping or four-value sequence")
    try:
        converted = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("ground marker values must be finite numbers") from exc
    if not all(math.isfinite(value) for value in converted):
        raise ValueError("ground marker values must be finite numbers")
    return converted


def ground_marker_to_map_pose(markers, robot_id: str,
                              reference_id: str) -> tuple[float, float, float, float]:
    """Return the robot marker transform relative to a shared ground reference."""
    if robot_id not in markers or reference_id not in markers:
        raise KeyError("robot and reference markers must both exist")
    robot = ground_marker_values(markers[robot_id])
    reference = ground_marker_values(markers[reference_id])
    return (
        robot[0] - reference[0],
        robot[1] - reference[1],
        robot[2] - reference[2],
        math.remainder(robot[3] - reference[3], math.tau),
    )


def estimate_ground_pose(marker, initial_pose: Sequence[float],
                         current_pose: Sequence[float]) -> tuple[float, float, float]:
    """Project one robot's odometry delta into its approximate ground marker frame."""
    x, y, _z, marker_yaw = ground_marker_values(marker)
    initial = tuple(float(value) for value in initial_pose)
    current = tuple(float(value) for value in current_pose)
    if len(initial) != 3 or len(current) != 3:
        raise ValueError("odometry pose must contain x, y and yaw")
    if not all(math.isfinite(value) for value in (*initial, *current)):
        raise ValueError("odometry pose values must be finite")
    alignment_yaw = math.remainder(marker_yaw - initial[2], math.tau)
    cosine, sine = math.cos(alignment_yaw), math.sin(alignment_yaw)
    dx, dy = current[0] - initial[0], current[1] - initial[1]
    return (
        x + cosine * dx - sine * dy,
        y + sine * dx + cosine * dy,
        marker_yaw + math.remainder(current[2] - initial[2], math.tau),
    )


def formation_target_pose(reference_pose: Sequence[float], reference_marker,
                          follower_marker) -> tuple[float, float, float]:
    """Place a follower at its marked offset, rotated with the reference robot."""
    reference = ground_marker_values(reference_marker)
    follower = ground_marker_values(follower_marker)
    pose = tuple(float(value) for value in reference_pose)
    if len(pose) != 3 or not all(math.isfinite(value) for value in pose):
        raise ValueError("reference pose must contain finite x, y and yaw")
    rotation = math.remainder(pose[2] - reference[3], math.tau)
    cosine, sine = math.cos(rotation), math.sin(rotation)
    dx, dy = follower[0] - reference[0], follower[1] - reference[1]
    return (
        pose[0] + cosine * dx - sine * dy,
        pose[1] + sine * dx + cosine * dy,
        pose[2] + math.remainder(follower[3] - reference[3], math.tau),
    )


def formation_velocity(current_pose: Sequence[float], target_pose: Sequence[float]
                       ) -> tuple[float, float, float]:
    """Return a bounded Go2 body-frame correction velocity for a ground pose error."""
    current = tuple(float(value) for value in current_pose)
    target = tuple(float(value) for value in target_pose)
    if (len(current) != 3 or len(target) != 3
            or not all(math.isfinite(value) for value in (*current, *target))):
        raise ValueError("formation poses must contain finite x, y and yaw")
    dx, dy = target[0] - current[0], target[1] - current[1]
    distance = math.hypot(dx, dy)
    yaw_error = math.remainder(target[2] - current[2], math.tau)
    if distance <= 0.08 and abs(yaw_error) <= math.radians(4):
        return 0.0, 0.0, 0.0

    speed = min(0.25, distance * 0.8)
    if distance > 0:
        world_x = speed * dx / distance
        world_y = speed * dy / distance
    else:
        world_x = world_y = 0.0
    cosine, sine = math.cos(current[2]), math.sin(current[2])
    forward = cosine * world_x + sine * world_y
    lateral = -sine * world_x + cosine * world_y
    yaw_speed = max(-0.35, min(0.35, 1.2 * yaw_error))
    return forward, lateral, yaw_speed


def formation_drive_velocity(current_pose, target_pose, reference_pose,
                             reference_velocity, max_speed):
    """Combine rigid formation feedforward with a bounded body-frame correction."""
    forward, lateral, turn = reference_velocity
    reference_yaw = reference_pose[2]
    cosine, sine = math.cos(reference_yaw), math.sin(reference_yaw)
    dx, dy = target_pose[0] - reference_pose[0], target_pose[1] - reference_pose[1]
    vx = cosine * forward - sine * lateral - turn * dy
    vy = sine * forward + cosine * lateral + turn * dx
    cosine, sine = math.cos(current_pose[2]), math.sin(current_pose[2])
    adjust_x, adjust_y, adjust_turn = formation_velocity(current_pose, target_pose)
    vx, vy = cosine * vx + sine * vy + adjust_x, -sine * vx + cosine * vy + adjust_y
    scale = max(1.0, math.hypot(vx, vy) / max_speed)
    return vx / scale, vy / scale, max(-0.6, min(0.6, turn + adjust_turn))


__all__ = [
    "estimate_ground_pose",
    "formation_target_pose",
    "formation_velocity",
    "ground_marker_to_map_pose",
    "ground_marker_values",
]
