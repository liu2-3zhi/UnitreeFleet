"""Offline stop-evidence review. No SDK, device I/O, clock calls, or motion authority.

analyze_stop_observations(config, events) accepts one robot/session/timebase per
config. Every event carries robot_id, session_id, clock_id and type. A raw replay
provides integer received_ns in the reference domain and supplies sample_clock
for observations; clock_mappings supplies independent capture-time bounds.
The legacy time_s/sample_time_s path is a diagnostic only. Neither path ever
uses a packet arrival time in place of a missing acquisition timestamp.

Pose: metric x_m, y_m, yaw_rad in the configured frame. Twist: measured vx_mps,
vy_mps, wz_radps (not commanded velocities). Stop reasons: manual, emergency,
telemetry_timeout, link_loss. A motion_command ends the current trial; stop_tx
records sent, acknowledged or failed for a request_id. Connection and watchdog
events carry bool connected and fired respectively. No tx or watchdog event can
substitute for observing motion. See examples/make_go2_site_fixture.py.

Results describe a historical observation in the supplied recording, not the
robot's current state, a continuous-path bound, braking certification or a permit.
Field provenance and measurement calibration must be checked outside this module.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
from itertools import chain

from go2_replay_clock import ClockMapping, is_ns

_EPS = 1e-9
_NS = 1_000_000_000
_IDS = ("robot_id", "session_id", "clock_id")
_REASONS = {"manual", "emergency", "telemetry_timeout", "link_loss"}
_POSE = ("x_m", "y_m", "yaw_rad")
_TWIST = ("vx_mps", "vy_mps", "wz_radps")


def _number(obj, key):
    v = obj.get(key)
    # Numeric-domain bound, not a safety or device performance limit. Reject
    # nonsensical inputs before float/int conversion or subtracting endpoints.
    # 1e12 permits Unix seconds and metre-scale surveys with a wide margin.
    if type(v) not in (int, float) or not (-1e12 <= v <= 1e12):
        raise ValueError(f"{key} must be a finite number within ±1e12")
    return float(v)


def _text(obj, key):
    v = obj.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return v


def _bool(obj, key):
    if type(obj.get(key)) is not bool:
        raise ValueError(f"{key} must be boolean")
    return obj[key]


def _ns_budget(value, *, minimum=False):
    ticks = Decimal(str(value)) * _NS
    return int(ticks.to_integral_value(rounding=ROUND_CEILING)) if minimum else int(ticks)


def _vector(obj, fields):
    if not any(key in obj for key in fields):
        return None
    return tuple(_number(obj, key) for key in fields)


@dataclass(frozen=True)
class _Sample:
    t: int | float
    received: int | float
    pose: tuple | None
    twist: tuple | None
    counter_only: bool = False
    latest: int | None = None

    @property
    def end(self):
        return self.t if self.latest is None else self.latest


@dataclass
class _Trial:
    request_id: str
    reason: str
    time: int | float
    anchors: dict
    samples: dict = field(default_factory=dict)
    transport: list = field(default_factory=list)
    watchdog: list = field(default_factory=list)
    ignored: Counter = field(default_factory=Counter)
    loss_at: int | float | None = None
    closed_at: int | None = None
    ended_by: str = "end_of_record"


def _interval(a, b, gap, linear, angular, scale=1):
    """Return (observed, moving, XY chord or None). Chords underestimate curved paths."""
    epsilon = _EPS if scale == 1 else 0
    dt = b.t - a.end
    if not (dt > 0 and b.end - a.t <= gap + epsilon):
        return False, False, None
    pose_pair = a.pose is not None and b.pose is not None
    twist_pair = a.twist is not None and b.twist is not None
    moving = any(_fast(s, linear, angular, epsilon) for s in (a, b))
    chord = None
    if pose_pair:
        chord = math.dist(a.pose[:2], b.pose[:2])
        angle = abs(math.remainder(b.pose[2] - a.pose[2], math.tau))
        moving |= chord > linear * (dt/scale) + epsilon or angle > angular * (dt/scale) + epsilon
    return pose_pair or twist_pair, moving, chord


def _fast(sample, linear, angular, epsilon=_EPS):
    return (sample.twist is not None and
            (math.hypot(*sample.twist[:2]) > linear + epsilon or abs(sample.twist[2]) > angular + epsilon))


class _MotionIndex:
    """Latest possible contradiction intersecting any episode, without re-scanning logs."""

    def __init__(self, spans):
        self.starts = []
        self.ends = []
        latest = -math.inf
        for start, end in sorted(spans):
            latest = max(end, latest)
            self.starts.append(start)
            self.ends.append(latest)

    def latest_in(self, start, end):
        idx = bisect_right(self.starts, end) - 1
        if idx >= 0 and self.ends[idx] >= start:
            return min(end, self.ends[idx])
        return -math.inf


def _may_move(a, b, dt_ns, linear, angular):
    elapsed = dt_ns / _NS
    chord = math.dist(a[:2], b[:2])
    angle = abs(math.remainder(b[2]-a[2], math.tau))
    return chord > linear*elapsed or angle > angular*elapsed


def _motion_indexes(streams, samples, gap, linear, angular):
    spans = {kind: ([], []) for kind in ("external", "onboard")}
    for (name, _generation), rows in samples.items():
        inferred, direct = spans[streams[name]["kind"]]
        # Source order is only partially known. A narrow quiet sample cannot
        # hide a wide interval that overlaps another sample with a changed pose.
        # Fold connected overlapping ranges into components before comparing
        # adjacent components; each component uses the widest possible bounds.
        groups = []
        for sample in sorted(rows, key=lambda row: (row.t, row.end)):
            if _fast(sample, linear, angular, 0):
                direct.append((sample.t, sample.end))
            if sample.pose is None:
                continue
            if not groups or sample.t > groups[-1][1]:
                groups.append([sample.t, sample.end, sample.pose, False])
            else:
                group = groups[-1]
                group[1] = max(sample.end, group[1])
                group[3] |= _may_move(sample.pose, group[2], 0, linear, angular)

        prev = None
        for lo, hi, pose, varied in groups:
            if varied:
                # Some poses may disagree at the same instant. Only a later
                # window, not a sample with overlapping capture, can confirm rest.
                direct.append((lo, hi))
            if prev is not None:
                dt_min = lo-prev[1]
                near = dt_min <= gap and (varied or prev[3] or
                                          _may_move(prev[2], pose, dt_min, linear, angular))
                # An observation gap cannot certify stillness. Even with the
                # longest possible elapsed time, sufficiently large displacement
                # across that gap can contradict a claimed stable window.
                distant = _may_move(prev[2], pose, hi-prev[0], linear, angular)
                if near or distant:
                    inferred.append((prev[0], hi))
            prev = (lo, hi, pose, varied)
    return {kind: (_MotionIndex(indirect), _MotionIndex(direct))
            for kind, (indirect, direct) in spans.items()}


def _review(trial, streams, limits, evidence_kind, *, indexes=None):
    gap, linear, angular, dwell = limits
    raw = indexes is not None
    scale, epsilon = (_NS, 0) if raw else (1, _EPS)
    # Other trusted sensors can contradict the claimed stop. After link loss
    # onboard data cannot witness either motion or standstill for this trial.
    eligible = {name: rows for name, rows in trial.samples.items()
                if trial.loss_at is None or streams[name]["kind"] == "external"}
    last_motion = last_direct_motion = -math.inf
    if raw:
        start_bound = trial.loss_at if trial.loss_at is not None else trial.time
        end_bound = trial.closed_at if trial.closed_at is not None else math.inf
        kinds = ("external",) if trial.loss_at is not None else ("external", "onboard")
        for kind in kinds:
            inferred, direct = indexes[kind]
            last_motion = max(last_motion, inferred.latest_in(start_bound, end_bound))
            last_direct_motion = max(last_direct_motion, direct.latest_in(start_bound, end_bound))
    else:
        for name, rows in eligible.items():
            # A fresh late packet or request-time anchor can contradict rest.
            # Order valid endpoints within one stream/frame by acquisition time.
            # An unrelated bad packet breaks positive continuity, but cannot
            # erase the motion between valid neighboring samples. A connection
            # loss clears the earlier samples, and _interval still bounds gaps.
            anchor = trial.anchors.get(name)
            initial = (anchor,) if anchor is not None and anchor.t >= trial.time else ()
            prev = None
            for sample in sorted((row for row in chain(initial, rows) if row is not None),
                                 key=lambda row: row.t):
                if _fast(sample, linear, angular):
                    last_direct_motion = max(last_direct_motion, sample.t)
                if prev is not None:
                    if _interval(prev, sample, gap, linear, angular)[1]:
                        last_motion = max(last_motion, sample.t)
                    elif (prev.t == sample.t and prev.pose is not None and sample.pose is not None
                          and prev.pose != sample.pose):
                        # Conflicting poses at one instant prove neither velocity
                        # nor rest; a confirming window must start strictly later.
                        last_direct_motion = max(last_direct_motion, sample.t)
                prev = sample

    qualified = []
    for name, rows in eligible.items():
        prev = trial.anchors.get(name)
        anchored = (prev is not None and prev.pose is not None
                    and abs(prev.t-trial.time) <= epsilon and abs(prev.end-trial.time) <= epsilon)
        distance, basis = (0.0, "sample_at_request") if anchored else (None, None)
        start = None
        result = None
        for s in rows:
            if s is None or s.counter_only:
                prev = start = distance = basis = result = None
                continue
            observed = moving = False
            if abs(s.t-trial.time) <= epsilon and abs(s.end-trial.time) <= epsilon and s.pose is not None:
                distance, basis = 0.0, "sample_at_request"
            if prev is not None:
                observed, moving, chord = _interval(prev, s, gap, linear, angular, scale)
                if chord is None:
                    distance = basis = None
                elif (prev.end < trial.time <= s.t and s.t > trial.time + epsilon
                      and prev.t == prev.end and s.t == s.end):
                    # Explicit interpolation, only across a fresh, same-stream bracket.
                    distance = chord * ((s.t - trial.time) / (s.t - prev.t))
                    basis = "interpolated_request_anchor"
                elif distance is not None and s.t > trial.time + epsilon:
                    distance += chord
            if (prev is not None and observed and not moving and prev.t + epsilon >= last_motion
                    and prev.t > last_direct_motion and prev.t + epsilon >= trial.time):
                if start is None:
                    start = prev.end
                if result is None and s.t - start + epsilon >= dwell:
                    result = (s.received, name, start, s.t, distance, basis, s.end)
            else:
                start = result = None
            prev = s
        if result is not None:
            qualified.append(result)

    proven = min(qualified) if qualified else None
    limitations = []
    if not proven:
        limitations.append("no_continuous_trusted_stable_window")
    if trial.loss_at is not None:
        limitations.append("post_loss_external_measurement_required")
    if evidence_kind != "field":
        limitations.append("not_field_evidence")
    if evidence_kind == "field" and not raw:
        limitations.append("raw_clock_evidence_required")
    if proven and proven[4] is None:
        limitations.append("no_continuous_position_path_from_request")
    tx = [value for _, value in trial.transport]
    # Never mistake a successful enqueue for device delivery. Preserve sequence
    # for retries/negative acknowledgements rather than assuming latest == best.
    delivery = tx[-1] if tx else "not_recorded"
    result = dict(request_id=trial.request_id, reason=trial.reason, requested_at_s=trial.time/scale,
                delivery=delivery,
                tx_events=[dict(time_s=t/scale, result=v) for t, v in trial.transport],
                watchdog_fired=(any(fired for _, fired in trial.watchdog) if trial.watchdog else None),
                watchdog_events=[dict(time_s=t/scale, fired=v) for t,v in trial.watchdog],
                measurement_result="stable_in_recording" if proven else "unconfirmed",
                physical_stop="observed" if proven and evidence_kind == "field" and raw else "unconfirmed",
                observed_at_s=proven[6]/scale if proven else None,
                confirmed_on_receipt_s=proven[0]/scale if proven else None,
                latency_s=(proven[0]-trial.time)/scale if proven else None,
                stable_from_s=proven[2]/scale if proven else None,
                stable_window_s=(proven[3]-proven[2])/scale if proven else None,
                residual_travel_m=proven[4] if proven else None,
                distance_basis=proven[5] if proven else None,
                evidence_source=proven[1] if proven else None, ended_by=trial.ended_by,
                ignored=dict(trial.ignored), limitations=limitations)
    if raw:
        result.update(requested_at_ns=trial.time, loss_at_ns=trial.loss_at,
                      stable_from_ns=proven[2] if proven else None,
                      observed_interval_ns=[proven[3], proven[6]] if proven else None,
                      confirmed_on_receipt_ns=proven[0] if proven else None,
                      stable_window_lower_ns=proven[3]-proven[2] if proven else None)
        for rows, events in ((result["tx_events"], trial.transport),
                             (result["watchdog_events"], trial.watchdog)):
            for row, (at, _) in zip(rows, events):
                row["received_ns"] = at
    return result


def _stop_mappings(rows, streams, reference):
    if not isinstance(rows, dict) or set(rows) != set(streams):
        raise ValueError("Expected one clock mapping for each declared stop stream")
    clocks, by_domain = {}, {}
    for name, record in rows.items():
        mapped = ClockMapping.from_record(record, reference_clock_id=reference)
        if mapped.source_clock_id in by_domain and by_domain[mapped.source_clock_id] != record:
            raise ValueError("Conflicting clock mappings for the same source clock")
        by_domain[mapped.source_clock_id] = record
        clocks[name] = mapped
    return clocks


_RAW_FIELDS = {
    "stop_request": {"request_id", "reason"},
    "stop_tx": {"request_id", "result"},
    "motion_command": set(_TWIST),
    "connection": {"connected"},
    "watchdog": {"fired"},
    "observation": {"source", "frame_id", "sample_clock", *_POSE, *_TWIST},
}


def analyze_stop_observations(config: dict, events: list[dict], *,
                              clock_mappings=None) -> dict:
    """Return a JSON-safe offline report. Invalid schema raises ValueError; missing proof abstains."""
    if not isinstance(config, dict) or not isinstance(events, list):
        raise ValueError("expected config object and events array")
    identity = {k: _text(config, k) for k in _IDS}
    limits = tuple(_number(config, k) for k in
                   ("max_sample_gap_s", "linear_stop_mps", "angular_stop_radps", "stable_s"))
    gap, linear, angular, dwell = limits
    if gap <= 0 or dwell <= 0 or min(linear, angular) < 0:
        raise ValueError("time limits must be positive and speed limits nonnegative")
    age = _number(config, "max_sample_age_s") if "max_sample_age_s" in config else gap
    if age <= 0:
        raise ValueError("max_sample_age_s must be positive")
    evidence_kind = config.get("evidence_kind", "unknown")
    if evidence_kind not in ("field", "simulation", "unknown"):
        raise ValueError("invalid evidence_kind")
    streams = config.get("streams")
    if not isinstance(streams, dict) or not streams:
        raise ValueError("declare permitted measurement streams")
    for name, spec in streams.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(spec, dict)
                or spec.get("kind") not in ("onboard", "external")):
            raise ValueError("invalid measurement stream")
        _text(spec, "frame_id")

    raw = clock_mappings is not None
    if raw:
        allowed_config = {*_IDS, "streams", "evidence_kind", "initial_connected",
                          "max_sample_gap_s", "max_sample_age_s", "linear_stop_mps",
                          "angular_stop_radps", "stable_s"}
        if set(config) - allowed_config or any(set(v) != {"kind", "frame_id"} for v in streams.values()):
            raise ValueError("Unexpected fields in raw stop configuration")
    clocks = _stop_mappings(clock_mappings, streams, identity["clock_id"]) if raw else {}
    review_limits = (_ns_budget(gap), linear, angular, _ns_budget(dwell, minimum=True)) if raw else limits
    age_limit = _ns_budget(age) if raw else age
    raw_samples = {}
    onboard_generation = 0
    link_started = -math.inf
    connected = _bool(config, "initial_connected") if "initial_connected" in config else None
    anchors, stamps, trials, by_id = {}, {}, [], {}
    active = None
    last_t = -math.inf
    ignored = Counter()
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("each event must be an object")
        binding = {k: _text(event, k) for k in _IDS}
        if binding != identity:
            ignored["other_device_session_or_clock"] += 1
            continue
        typ = _text(event, "type")
        if raw:
            if typ not in _RAW_FIELDS or set(event) - (set(_IDS) | {"type", "received_ns"} | _RAW_FIELDS[typ]):
                raise ValueError("Unexpected fields in raw stop event")
            at = event.get("received_ns")
            if not is_ns(at):
                raise ValueError("Expected stop receive times as integer nanoseconds")
        else:
            at = _number(event, "time_s")
        if at < last_t:
            raise ValueError("in-scope receive times must be nondecreasing")
        last_t = at
        if typ == "stop_request":
            rid, reason = _text(event, "request_id"), _text(event, "reason")
            if rid in by_id or reason not in _REASONS:
                raise ValueError("duplicate request_id or invalid stop reason")
            if active:
                active.ended_by = "next_stop_request"
                active.closed_at = at
            active = _Trial(rid, reason, at, dict(anchors))
            if reason == "link_loss" or connected is False:
                active.loss_at = at
            trials.append(active)
            by_id[rid] = active
        elif typ == "stop_tx":
            rid, result = _text(event, "request_id"), _text(event, "result")
            if result not in ("sent","acknowledged","failed"):
                raise ValueError("invalid stop_tx result")
            if rid in by_id:
                by_id[rid].transport.append((at, result))
            else:
                ignored["unknown_request_id"] += 1
        elif typ == "motion_command":
            # A nonzero command starts a new episode; it says nothing about
            # actual speed. Explicit all-zero commands do not synthesize samples.
            axes = _vector(event, _TWIST)
            if axes is None or any(axes):
                if active:
                    active.ended_by = "new_motion_command"
                    active.closed_at = at
                active = None
                anchors.clear()
        elif typ == "connection":
            now = _bool(event, "connected")
            if not now and connected is not False:
                anchors.clear()
                if active:
                    active.loss_at = at
                    active.anchors.clear()
                    active.samples.clear()
            if raw and now and connected is not True:
                onboard_generation += 1
                link_started = at
                for key, spec in streams.items():
                    if spec["kind"] == "onboard":
                        stamps.pop(key, None)
                        anchors.pop(key, None)
            connected = now
        elif typ == "watchdog":
            fired = _bool(event, "fired")
            if active:
                active.watchdog.append((at, fired))
        elif typ == "observation":
            name, frame = _text(event,"source"), _text(event,"frame_id")
            pose, twist = _vector(event,_POSE), _vector(event,_TWIST)
            if pose is None and twist is None:
                raise ValueError("observation must include a complete measured pose or twist")
            cause = None
            st = end = _number(event, "sample_time_s") if not raw else None
            if name not in streams:
                cause = "unlisted_stream"
            elif frame != streams[name]["frame_id"]:
                cause = "frame_mismatch"
            elif raw:
                raw_sample = event.get("sample_clock")
                if raw_sample is None:
                    cause = "raw_sample_clock_missing"
                else:
                    bounds, cause = clocks[name].project_sample(raw_sample)
                    if bounds is not None:
                        st, end = bounds
            epsilon = 0 if raw else _EPS
            onboard = name in streams and streams[name]["kind"] == "onboard"
            if not cause and (end > at + epsilon or at-st > age_limit + epsilon):
                cause = "stale_or_future_sample"
            if not cause and onboard and (connected is not True or (raw and st < link_started)):
                cause = "onboard_without_intact_connection"
            if not cause and raw:
                # Even after starting another episode, a delayed trusted
                # observation must be available as evidence against the old one.
                gen = onboard_generation if onboard else 0
                raw_samples.setdefault((name, gen), []).append(_Sample(st, at, pose, twist, latest=end))
            if not cause and onboard and active and active.loss_at is not None:
                cause = "onboard_without_intact_connection"
            elif not cause and active and active.loss_at is not None and st < active.loss_at:
                cause = "pre_loss_sample"
            elif not cause and active and st < active.time:
                cause = "pre_request_sample"
            elif not cause and st <= stamps.get(name, -math.inf):
                cause = "duplicate_or_reordered_sample"
            if cause:
                ignored[cause] += 1
                anchors.pop(name, None)
                if active:
                    active.ignored[cause] += 1
                    if name in streams:
                        # A duplicate or reorder breaks the positive chain,
                        # but its still-trustworthy motion must veto other sources.
                        row = (_Sample(st, at, pose, twist, counter_only=True, latest=end if raw else None)
                               if cause == "duplicate_or_reordered_sample" else None)
                        active.samples.setdefault(name, []).append(row)
                continue
            sample = _Sample(st, at, pose, twist, latest=end if raw else None)
            stamps[name] = end
            anchors[name] = sample
            if active:
                active.samples.setdefault(name, []).append(sample)
        else:
            raise ValueError(f"unsupported stop observation event type: {typ}")
    indexes = _motion_indexes(streams, raw_samples, *review_limits[:3]) if raw else None
    reports = [_review(trial, streams, review_limits, evidence_kind, indexes=indexes)
               for trial in trials]
    observed = [r for r in reports if r["physical_stop"] == "observed"]
    def worst(key):
        return max((r[key] for r in observed if r[key] is not None), default=None)
    result = dict(identity=identity, evidence_kind=evidence_kind,
                limits=dict(max_sample_gap_s=gap, max_sample_age_s=age, stable_s=dwell,
                            linear_stop_mps=linear, angular_stop_radps=angular),
                trials=reports, ignored=dict(ignored),
                motion_authorized=False, summary=dict(
                    requested=len(reports), observed=len(observed), unconfirmed=len(reports)-len(observed),
                    all_stops_observed=bool(reports) and len(observed)==len(reports),
                    worst_observed_latency_s=worst("latency_s"),
                    worst_observed_residual_travel_m=worst("residual_travel_m"),
                    measured_travel_count=sum(r["residual_travel_m"] is not None for r in observed)))
    if raw:
        result["timing_mode"] = "bounded_raw_clocks"
    return result
