"""Bounded timestamp reconstruction for an offline Go2 evidence review.

An anchor is a recorded independent constraint on a source tick, not a
packet receipt substituted for capture. The returned bounds are conditional
on the recorded boot identity, intervals, and oscillator-rate limit. They
cannot authenticate that those observations (or that rate limit) are real.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor

_MAX_NS = (1 << 63) - 1
_PPM = 1_000_000


def is_ns(value):
    return type(value) is int and 0 <= value <= _MAX_NS


def _clock_id(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 256


def _fields(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"Unexpected or missing fields in {label}")


def _project(interval, delta, drift_ppm):
    # ppm limits source ticks per reference tick. Invert the rate to
    # project into reference time. Keep exact fractions through all anchor
    # constraints: per-hop outward rounding can hide inconsistent anchors.
    if not drift_ppm:
        return interval[0] + delta, interval[1] + delta
    fast = Fraction(delta*_PPM, _PPM+drift_ppm)
    slow = Fraction(delta*_PPM, _PPM-drift_ppm)
    return interval[0] + min(fast, slow), interval[1] + max(fast, slow)


def _intersect(a, b):
    return max(a[0], b[0]), min(a[1], b[1])


def _narrow(ticks, bounds, drift_ppm):
    # Each interval has a continuous set of possible offsets. Constrain it
    # with the feasible adjacent interval, not a least-squares average over
    # inconsistent anchors. A backward pass propagates future constraints.
    for indices, advance in ((range(1, len(ticks)), -1),
                             (range(len(ticks)-2, -1, -1), 1)):
        for i in indices:
            j = i + advance
            bounds[i] = _intersect(bounds[i], _project(bounds[j], ticks[i]-ticks[j], drift_ppm))
            if bounds[i][0] > bounds[i][1]:
                raise ValueError("Inconsistent clock anchors for declared drift")


@dataclass(frozen=True)
class ClockMapping:
    source_clock_id: str
    reference_clock_id: str
    drift_ppm: int
    _ticks: tuple[int, ...]
    _intervals: tuple[tuple[int | Fraction, int | Fraction], ...]

    @classmethod
    def from_record(cls, raw, *, reference_clock_id):
        _fields(raw, ("source_clock_id", "reference_clock_id", "max_drift_ppm", "anchors"),
                "clock mapping")
        source, reference, ppm, anchors = (raw[key] for key in
            ("source_clock_id", "reference_clock_id", "max_drift_ppm", "anchors"))
        if not _clock_id(reference) or reference != reference_clock_id:
            raise ValueError("Unexpected reference clock")
        if not _clock_id(source) or type(ppm) is not int or not 0 <= ppm <= 100_000:
            raise ValueError("Expected named source boot clock and 0 to 100000 integer drift ppm")
        if not isinstance(anchors, list) or not 2 <= len(anchors) <= 256:
            raise ValueError("Expected 2 to 256 clock anchors per source")
        ticks, bounds = [], []
        for anchor in anchors:
            _fields(anchor, ("tick_ns", "reference_min_ns", "reference_max_ns"), "clock anchor")
            tick, lo, hi = (anchor[key] for key in ("tick_ns", "reference_min_ns", "reference_max_ns"))
            if (not all(is_ns(n) for n in (tick, lo, hi)) or lo > hi
                    or (ticks and tick <= ticks[-1])):
                raise ValueError("Expected increasing source ticks and ordered reference intervals")
            if source == reference and (ppm != 0 or lo != tick or hi != tick):
                raise ValueError("Identity clock requires exact equal anchors and zero drift")
            ticks.append(tick)
            bounds.append((lo, hi))
        _narrow(ticks, bounds, ppm)
        return cls(source, reference, ppm, tuple(ticks), tuple(bounds))

    def _at(self, tick):
        right = bisect_left(self._ticks, tick)
        if self._ticks[right] == tick:
            return self._intervals[right]
        left = right - 1
        # Intersect rather than choose the nearest anchor. Both constrain the
        # true time, and both projections include the declared drift bound.
        return _intersect(_project(self._intervals[left], tick-self._ticks[left], self.drift_ppm),
                          _project(self._intervals[right], tick-self._ticks[right], self.drift_ppm))

    def project_sample(self, sample):
        """Return conservative [first,last] in reference ns or a reason, no extrapolation."""
        _fields(sample, ("clock_id", "tick_ns", "uncertainty_ns"), "raw sample clock")
        if sample["clock_id"] != self.source_clock_id:
            return None, "clock_domain_mismatch"
        tick, uncertainty = sample["tick_ns"], sample["uncertainty_ns"]
        if not is_ns(tick) or not is_ns(uncertainty):
            return None, "invalid_source_time"
        lo, hi = tick-uncertainty, tick+uncertainty
        if lo < self._ticks[0] or hi > self._ticks[-1]:
            return None, "clock_unbracketed"
        first, last = self._at(lo), self._at(hi)
        if first[0] > first[1] or last[0] > last[1] or not 0 <= first[0] <= last[1] <= _MAX_NS:
            return None, "clock_unrepresentable"
        # Source advances monotonically under the declared rate (less than
        # one million ppm). Thus the raw uncertainty endpoints enclose every
        # possible capture time in the input stamp's quantization window.
        return (floor(first[0]), ceil(last[1])), None
