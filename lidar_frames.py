"""Source timestamps and freshness tracking for the LiDAR stream."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


_NANOSECONDS = 1_000_000_000
_UNIX_START = 946684800  # 2000-01-01
_UNIX_END = 7258118400  # 2200-01-01


def _number(value):
    if isinstance(value, bool):
        raise ValueError("expected a numeric timestamp")
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("invalid timestamp")
    return result


def _source_time(raw):
    try:
        if isinstance(raw, Mapping):
            seconds = _number(raw.get("sec", raw.get("secs")))
            nanoseconds = _number(raw.get("nanosec", raw.get("nsec", raw.get("nsecs", 0))))
            if (not 0 <= seconds < _UNIX_END or not 0 <= nanoseconds < _NANOSECONDS
                    or seconds != seconds.to_integral_value()
                    or nanoseconds != nanoseconds.to_integral_value()):
                return None
            seconds += nanoseconds / _NANOSECONDS
        else:
            seconds = _number(raw)
            if not 0 < seconds < _UNIX_END * _NANOSECONDS:
                return None
            for divisor in (1000, 1000000, _NANOSECONDS):
                unix_seconds = seconds / divisor
                if _UNIX_START <= unix_seconds < _UNIX_END:
                    seconds = unix_seconds
                    break
        if not 0 < seconds < _UNIX_END:
            return None
    except (InvalidOperation, ValueError):
        return None
    source_ns = int(seconds * _NANOSECONDS)
    if not source_ns:
        return None
    return ("unix" if seconds >= _UNIX_START else "device"), source_ns


def _source_stamp_resolution_ns(raw):
    """Return the timestamp precision when it can be inferred from the wire value."""
    if isinstance(raw, Mapping):
        # A ROS-style nanosecond field carries nanosecond precision even when
        # its current value happens to be zero. A seconds-only mapping does not.
        if any(key in raw for key in ("nanosec", "nsec", "nsecs")):
            return 1
        return _NANOSECONDS
    try:
        value = _number(raw)
        for divisor in (1000, 1000000, _NANOSECONDS):
            seconds = value / divisor
            if _UNIX_START <= seconds < _UNIX_END:
                value = seconds
                break
        fractional = abs(value) % 1
        if not fractional:
            return _NANOSECONDS
        exponent = fractional.normalize().as_tuple().exponent
        return max(1, int((Decimal(10) ** exponent) * _NANOSECONDS))
    except (InvalidOperation, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class LidarFrameMetadata:
    frame_id: str
    stamp: object
    clock: str | None
    source_ns: int | None
    received_monotonic: float
    captured_monotonic: float | None
    pose: tuple[float, float, float, float] | None
    connection: object
    source_frame_id: str | None = None
    resolution_m: float | None = None
    robot_center: tuple[float, float, float] | None = None

    def diagnostics(self):
        return {
            "frame": self.frame_id,
            "source_frame_id": self.source_frame_id,
            "stamp": deepcopy(self.stamp),
            "clock": self.clock,
            "source_ns": self.source_ns,
            "received_monotonic": self.received_monotonic,
            "captured_monotonic": self.captured_monotonic,
            "pose": self.pose,
            "resolution_m": self.resolution_m,
            "robot_center": self.robot_center,
        }


class LidarSourceClock:
    """Retain the latest source time and observed minimum transport delay per clock."""

    def __init__(self):
        self._latest = {}

    def observe(self, *, frame_id, source_frame_id, stamp, pose, received, connection,
                resolution_m=None):
        source_time = _source_time(stamp)
        if source_time is None:
            return LidarFrameMetadata(
                frame_id, deepcopy(stamp), None, None, received, None, pose, connection,
                source_frame_id, resolution_m)
        domain, source_ns = source_time
        previous = self._latest.get(domain)
        if previous is not None and source_ns <= previous[0]:
            # Some Unitree firmware versions expose only whole-second stamps.
            # Frames received within that second are still new sensor samples,
            # so use transport time for freshness while keeping strict replay
            # filtering for timestamps with sub-second precision.
            precision_ns = _source_stamp_resolution_ns(stamp)
            if source_ns == previous[0] and precision_ns is not None and precision_ns >= 100_000_000:
                return LidarFrameMetadata(
                    frame_id, deepcopy(stamp), None, None, received, received, pose, connection,
                    source_frame_id, resolution_m)
            return None
        source_seconds = source_ns / _NANOSECONDS
        offset = received - source_seconds
        captured = received
        if previous is not None and previous[1] < offset:
            offset = previous[1]
            captured = min(received, source_seconds + offset)
        self._latest[domain] = source_ns, offset
        return LidarFrameMetadata(
            frame_id, deepcopy(stamp), domain, source_ns, received, captured, pose, connection,
            source_frame_id, resolution_m)
