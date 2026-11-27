"""Go2 motion controller using sport-mode odometry and IMU yaw."""

import math


PRECISION_MAX_DISTANCE_M = 100
PRECISION_MAX_ANGLE_DEG = 3600
PRECISION_MIN_SPEED_MPS = 0.23
PRECISION_MAX_SPEED_MPS = 0.35
_ANGLE_TOLERANCE = math.radians(2)
_DISTANCE_TOLERANCE = 0.03


def read_pose(message: dict) -> tuple[float, float, float]:
    data = message["data"]
    x, y = data["position"][:2]
    yaw = data["imu_state"]["rpy"][2]
    if not all(type(value) in (float, int) and math.isfinite(value) for value in (x, y, yaw)):
        raise ValueError("Invalid Go2 pose")
    return x, y, yaw


def _bounded(value: float, limit: float, minimum: float = 0) -> float:
    if value == 0:
        return 0.0
    return math.copysign(min(max(abs(value), minimum), limit), value)


class PrecisionMotion:
    def __init__(self, distance_m: float, angle_deg: float, pose: tuple[float, float, float],
                 lateral_m: float = 0, speed_mps: float = PRECISION_MAX_SPEED_MPS):
        x, y, yaw = pose
        self.distance = math.hypot(distance_m, lateral_m)
        self.speed_mps = speed_mps
        self.turn_remaining = math.radians(angle_deg)
        self.heading = yaw + self.turn_remaining
        self.path_heading = self.heading + math.atan2(lateral_m, distance_m)
        self.path_x = math.cos(self.path_heading)
        self.path_y = math.sin(self.path_heading)
        self.previous_yaw = yaw
        self.origin = (x, y) if angle_deg == 0 else None
        self.settled_samples = 0

    def update(self, pose: tuple[float, float, float]):
        """Return (velocity, phase, remaining) or None after reaching the target."""
        x, y, yaw = pose
        self.turn_remaining -= math.remainder(yaw - self.previous_yaw, math.tau)
        self.previous_yaw = yaw

        if self.origin is None:
            if abs(self.turn_remaining) > _ANGLE_TOLERANCE:
                self.settled_samples = 0
                yaw_speed = _bounded(1.5 * self.turn_remaining, 0.6, 0.12)
                return (0.0, 0.0, yaw_speed), "turn", abs(self.turn_remaining)
            self.settled_samples += 1
            if self.settled_samples < 2:
                return (0.0, 0.0, 0.0), "turn", abs(self.turn_remaining)
            self.origin = (x, y)
            self.settled_samples = 0
            if self.distance == 0:
                return None

        dx, dy = x - self.origin[0], y - self.origin[1]
        along = self.distance - (dx * self.path_x + dy * self.path_y)
        across = dx * self.path_y - dy * self.path_x
        remaining = math.hypot(along, across)
        if remaining <= _DISTANCE_TOLERANCE:
            self.settled_samples += 1
            if self.settled_samples >= 2:
                return None
            return (0.0, 0.0, 0.0), "drive", remaining
        self.settled_samples = 0
        heading_error = math.remainder(self.heading - yaw, math.tau)
        # The tested Go2 accepts lower velocities without reliably starting to walk.
        speed = _bounded(1.1 * remaining, self.speed_mps, PRECISION_MIN_SPEED_MPS)
        path_to_body = self.path_heading - yaw
        forward = speed * (along * math.cos(path_to_body) - across * math.sin(path_to_body)) / remaining
        lateral = speed * (along * math.sin(path_to_body) + across * math.cos(path_to_body)) / remaining
        yaw_speed = _bounded(1.2 * heading_error, 0.35)
        return (forward, lateral, yaw_speed), "drive", remaining
