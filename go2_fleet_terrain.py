"""One simulated robot's frozen terrain evidence on a shared fleet replay clock.

No live recorder, clock calls, I/O, transport, or motion authorization. Each
request must name an exact recorded replay tick; there is no nearest neighbour
lookup, carry-forward, resampling, or cached terrain classification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from fractions import Fraction
import math

from go2_replay_clock import is_ns
from go2_shadow_capture import (CaptureBinding, RecordedBody, RecordedScan, SensorMount,
                                ShadowConversion, _valid_key, convert_shadow_capture)
from go2_site_replay import _clock_mappings, _construct, _keys, _map_timing, _ROLES, _TERRAIN
from go2_terrain_safety import TerrainCalibration, _calibrated


_NS = 1_000_000_000
_MAX_ROWS = 256
_MAX_TOTAL_POINTS = 1_000_000  # construction limit; never thin a scan to fit


@dataclass(frozen=True)
class TerrainAt:
    conversion: ShadowConversion | None
    intervals: dict[str, list[int]]  # closed intervals in ORIGINAL reference ns, even on timing failure
    reason: str | None


@dataclass(frozen=True)
class _Record:
    receipt_ns: int
    intervals: tuple
    timing_error: str | None
    scan: RecordedScan
    body: RecordedBody


def _binding(raw):
    return _construct(CaptureBinding, raw, name='capture binding')


class TerrainArchive:
    """Consumable, one-pass archive. Use a new instance to restart a replay.

    base_ns is fixed by the caller for the ENTIRE fleet (not by this adapter for
    each individual scan). Choose a nearby reference-clock origin no later than
    any source lower bound. .binding is a detached copy; .calibration is frozen.
    """

    def __init__(self, doc):
        _keys(doc, ('schema','version','evidence_kind','expected','calibration','sensor_mount',
                    'clock_mappings','frames'), 'fleet terrain archive')
        if (doc['schema'] != _TERRAIN or type(doc['version']) is not int or doc['version'] != 2
                or doc['evidence_kind'] != 'simulation'):
            raise ValueError('Fleet terrain requires a simulation-only v2 terrain archive')
        self._expected = _binding(doc['expected'])
        if not _valid_key(self._expected):
            raise ValueError('Invalid fleet terrain binding')
        self._calibration = _construct(TerrainCalibration, doc['calibration'], name='terrain calibration')
        if not _calibrated(self._calibration):
            raise ValueError('Invalid terrain calibration')
        nested = {'binding': _binding}
        self._mount = _construct(SensorMount, doc['sensor_mount'], name='sensor mount', nested=nested)
        clocks = _clock_mappings(doc['clock_mappings'], self._expected.clock_id)

        frames = doc['frames']
        if not isinstance(frames, list) or not 1 <= len(frames) <= _MAX_ROWS:
            raise ValueError('Expected 1–256 terrain records')
        scan_times = {'captured_at', 'received_at', 'clock_verified'}
        body_times = {*(f'{role}_at' for role in _ROLES[1:]), 'clock_verified'}
        scan_fields = {f.name for f in fields(RecordedScan)} - scan_times
        body_fields = {f.name for f in fields(RecordedBody)} - body_times
        self._records = {}
        previous = None
        points = 0
        for frame in frames:
            _keys(frame, ('scan','body','timing'), 'fleet terrain record')
            scan, body, timing = frame['scan'], frame['body'], frame['timing']
            _keys(scan, scan_fields, 'sensor scan')
            _keys(body, body_fields, 'body observation')
            bounds, reason = _map_timing(timing, clocks, self._calibration)
            when = timing['replay_ns']
            if previous is not None and when <= previous:
                raise ValueError('Fleet terrain replay times must strictly increase')
            previous = when
            try:
                points += len(scan['points'])
            except TypeError:
                pass  # RecordedScan validates this; never promote an invalid cloud
            if points > _MAX_TOTAL_POINTS:
                raise ValueError('Fleet terrain point budget exceeded')
            # Snapshot input objects. None is deliberately *not* a receipt-time
            # fallback. Actual stamps are supplied only after exact tick checks.
            raw_scan = _construct(RecordedScan, dict(scan, captured_at=None, received_at=None,
                                                      clock_verified=False), name='sensor scan', nested=nested)
            raw_body = _construct(RecordedBody, dict(body, clock_verified=False,
                                  **{f'{r}_at': None for r in _ROLES[1:]}), name='body observation', nested=nested)
            self._records[when] = _Record(timing['received_ns'], tuple(bounds.items()), reason,
                                          raw_scan, raw_body)
        self._base = self._last_requested = self._last_capture_upper = None

    @property
    def binding(self):
        return asdict(self._expected)

    @property
    def calibration(self):
        return self._calibration

    def at(self, now_ns, *, base_ns):
        if not is_ns(now_ns) or not is_ns(base_ns) or base_ns > now_ns:
            return TerrainAt(None, {}, 'invalid_replay_time')
        if self._base is not None and base_ns != self._base:
            return TerrainAt(None, {}, 'replay_base_changed')
        self._base = base_ns
        if self._last_requested is not None and now_ns <= self._last_requested:
            return TerrainAt(None, {}, 'replay_not_advanced')
        self._last_requested = now_ns
        record = self._records.get(now_ns)
        if record is None:
            return TerrainAt(None, {}, 'no_terrain_at_tick')
        intervals = {name: list(pair) for name,pair in record.intervals}
        if record.timing_error is not None:
            return TerrainAt(None, intervals, record.timing_error)

        capture_lo, capture_hi = intervals['capture']
        if self._last_capture_upper is not None and capture_lo <= self._last_capture_upper:
            return TerrainAt(None, intervals, 'capture_not_advanced')
        earliest = min(v[0] for v in intervals.values())
        if base_ns > earliest:
            return TerrainAt(None, intervals, 'replay_base_after_measurement')

        # Integer interval checks used the earliest possible acquisitions and
        # worst-case inter-role skew. Never convert a huge absolute ns epoch
        # directly to seconds, which can make distinct nanoseconds coincide.
        now = (now_ns-base_ns)/_NS
        if math.ulp(now) > 1/_NS:
            return TerrainAt(None, intervals, 'replay_base_precision')
        def seconds(ns):
            return (ns-base_ns)/_NS

        captured = seconds(capture_lo)
        age = Fraction(now_ns-capture_lo, _NS)
        # Braking code consumes a FLOAT difference. Two nearby endpoints can
        # round such that now - captured falls *below* the integer-ns age.
        # Keep the shared origin and round capture conservatively in that case.
        if Fraction.from_float(now-captured) < age:
            ceiling = float(age)
            if Fraction.from_float(ceiling) < age:
                ceiling = math.nextafter(ceiling, math.inf)
            latest = Fraction.from_float(now) - Fraction.from_float(ceiling)
            captured = float(latest)
            if Fraction.from_float(captured) > latest:
                captured = math.nextafter(captured, -math.inf)
            if captured < 0:
                return TerrainAt(None, intervals, 'replay_base_precision')
        scan = replace(record.scan, captured_at=captured,
                       received_at=seconds(record.receipt_ns), clock_verified=True)
        body = replace(record.body, clock_verified=True, **{
            f'{role}_at': seconds(intervals[role][0]) for role in _ROLES[1:]})
        conversion = convert_shadow_capture(scan, body, self._mount, expected=self._expected,
                                            calibration=self._calibration, replay_now=now)
        if not conversion.ok:
            return TerrainAt(None, intervals, conversion.reason)
        self._last_capture_upper = capture_hi
        return TerrainAt(conversion, intervals, None)
