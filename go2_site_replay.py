"""Review Go2 terrain and stop evidence from local JSON files. No robot or network interface."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
from dataclasses import asdict, fields
from itertools import combinations
from pathlib import Path


_MAX_DOCUMENT = 16 * 1024 * 1024
_STOP = "unitree.go2-stop-observations"
_COMMISSIONING = "unitree.go2-commissioning"
_FLEET = "unitree.go2-fleet-shadow"
_TERRAIN = "unitree.go2-terrain-shadow"
_ROLES = ("capture", "attitude", "ground", "motion", "command")
_NS = 1_000_000_000


def _pairs(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return out


def _float(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON value")
    return number


def _int(text):
    # Prevent unreasonable integer values from being accepted in time, geometry
    # or connection epochs and subsequently overflowing a float conversion.
    if len(text.lstrip("-")) > 19:
        raise ValueError("JSON integer is outside the supported range")
    return int(text)


def _bad_constant(_text):
    raise ValueError("Non-finite JSON value")


def _object(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {where}")
    return value


def _keys(obj, expected, where):
    if set(_object(obj, where)) != set(expected):
        raise ValueError(f"Unexpected or missing fields in {where}")


def _construct(cls, raw, *, name, nested=None):
    parts = dict(_object(raw, name))
    for field, parser in (nested or {}).items():
        if field not in parts:
            raise ValueError(f"Missing {name}.{field}")
        parts[field] = parser(parts[field])
    try:
        return cls(**parts)
    except TypeError as exc:
        raise ValueError(f"Unexpected or missing fields in {name}") from exc


def _stop_review(doc):
    from go2_stop_observation import analyze_stop_observations

    raw_clocks = doc["version"] == 2
    names = ("schema", "version", "config", "events")
    _keys(doc, (*names, "clock_mappings") if raw_clocks else names, "stop document")
    config = _object(doc["config"], "stop config")
    if not isinstance(doc["events"], list):
        raise ValueError("Expected an array of stop events")
    if raw_clocks:
        mappings = _object(doc["clock_mappings"], "stop clock mappings")
        review = dict(analyze_stop_observations(config, doc["events"], clock_mappings=mappings))
    else:
        review = dict(analyze_stop_observations(config, doc["events"]))
    # Only the outer, hard-coded authority field can describe this interface.
    review.pop("motion_authorized", None)
    return review, config.get("evidence_kind", "unknown")


def _clock_mappings(raw, reference_clock_id):
    from go2_replay_clock import ClockMapping

    _keys(raw, _ROLES, "clock mappings")
    domains = {}
    mappings = {}
    for role in _ROLES:
        mapping = ClockMapping.from_record(raw[role], reference_clock_id=reference_clock_id)
        if mapping.source_clock_id in domains and domains[mapping.source_clock_id] != raw[role]:
            raise ValueError("Conflicting clock mappings for the same source clock")
        domains[mapping.source_clock_id] = raw[role]
        mappings[role] = mapping
    return mappings


def _budget_ns(seconds):
    # Exact comparison against the decimal calibration, without intermediate
    # float multiplication rounding a nominal bound upwards by a nanosecond.
    from decimal import Decimal
    return int(Decimal(str(seconds)) * _NS)


def _map_timing(timing, clocks, calibration):
    from go2_replay_clock import is_ns

    _keys(timing, ("received_ns", "replay_ns", *_ROLES), "raw terrain timing")
    now, receipt = timing["replay_ns"], timing["received_ns"]
    if not is_ns(now) or not is_ns(receipt):
        raise ValueError("Expected reference replay and receipt times as integer nanoseconds")
    intervals = {}
    for role in _ROLES:
        bounds, reason = clocks[role].project_sample(timing[role])
        if reason:
            return intervals, reason
        intervals[role] = bounds
    if receipt > now:
        return intervals, "receipt_after_replay"
    if intervals["capture"][1] > receipt:
        return intervals, "capture_after_receipt_possible"
    age_ns = _budget_ns(calibration.max_scan_age_s)
    skew_ns = _budget_ns(calibration.max_sync_skew_s)
    if (any(upper > now or now-lower > age_ns for lower, upper in intervals.values())
            or any(max(a[1]-b[0], b[1]-a[0]) > skew_ns
                   for a, b in combinations(intervals.values(), 2))):
        return intervals, "stale_or_unsynchronized"
    return intervals, None


def _terrain_review(doc):
    from go2_shadow_capture import (
        CaptureBinding, RecordedBody, RecordedScan, SensorMount,
        assess_shadow, convert_shadow_capture,
    )
    from go2_terrain_safety import TerrainCalibration, _calibrated

    raw_clocks = doc["version"] == 2
    names = ("schema", "version", "evidence_kind", "expected", "calibration",
             "sensor_mount", "frames")
    _keys(doc, (*names, "clock_mappings") if raw_clocks else names, "terrain document")
    origin = doc["evidence_kind"]
    if origin not in ("simulation", "field", "unknown"):
        raise ValueError("Unknown terrain evidence kind")

    def binding(raw):
        return _construct(CaptureBinding, raw, name="capture binding")

    nested = {"binding": binding}
    expected = binding(doc["expected"])
    calibration = _construct(TerrainCalibration, doc["calibration"], name="terrain calibration")
    mount = _construct(SensorMount, doc["sensor_mount"], name="sensor mount", nested=nested)
    if raw_clocks:
        if not _calibrated(calibration):
            raise ValueError("Invalid terrain calibration")
        clocks = _clock_mappings(doc["clock_mappings"], expected.clock_id)
    frames = doc["frames"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 256:
        raise ValueError("Expected 1 to 256 terrain records")
    scan_times = ("captured_at", "received_at", "clock_verified")
    body_times = (*(f"{key}_at" for key in _ROLES[1:]), "clock_verified")
    scan_names = {f.name for f in fields(RecordedScan)}
    body_names = {f.name for f in fields(RecordedBody)}
    records = []
    previous = last_scan = None
    for frame in frames:
        _keys(frame, ("scan", "body", "timing" if raw_clocks else "replay_now"), "terrain record")
        scan_data, body_data = frame["scan"], frame["body"]
        if raw_clocks:
            _keys(scan_data, scan_names.difference(scan_times), "sensor scan")
            _keys(body_data, body_names.difference(body_times), "body observation")
            timing = frame["timing"]
            mapped, reason = _map_timing(timing, clocks, calibration)
            recorded_now = timing["replay_ns"]
            output = {"replay_ns": recorded_now, "received_ns": timing["received_ns"],
                      "mapped_times_ns": mapped}
        else:
            recorded_now = frame["replay_now"]
            if type(recorded_now) not in (int, float) or not 0. <= recorded_now <= 1.e12:
                raise ValueError("Expected nonnegative replay times")
            _keys(scan_data, scan_names, "sensor scan")
            _keys(body_data, body_names, "body observation")
            output = {"replay_now": recorded_now}
            reason = None if origin == "simulation" else "raw_clock_evidence_required"
        if previous is not None and recorded_now <= previous:
            raise ValueError("Expected increasing replay times")
        previous = recorded_now
        if reason:
            records.append(dict(output, conversion=reason, terrain={"state": "unknown", "reason": reason}))
            continue
        if raw_clocks:
            # Rebase to keep ordinary floating point terrain math invariant to
            # long-running reference clocks. Use earliest capture for the
            # braking envelope, never a midpoint that understates scan age.
            base = min(lo for lo, _ in mapped.values())
            seconds = lambda ns: (ns-base)/_NS
            now = seconds(recorded_now)
            scan_data = dict(scan_data, captured_at=seconds(mapped["capture"][0]),
                             received_at=seconds(timing["received_ns"]), clock_verified=True)
            body_data = dict(body_data, clock_verified=True, **{
                f"{role}_at": seconds(mapped[role][0]) for role in _ROLES[1:]})
            lower, upper = mapped["capture"]
        else:
            now = recorded_now
            lower = upper = scan_data["captured_at"]
        scan = _construct(RecordedScan, scan_data, name="sensor scan", nested=nested)
        body = _construct(RecordedBody, body_data, name="body observation", nested=nested)
        converted = convert_shadow_capture(scan, body, mount, expected=expected,
                                           calibration=calibration, replay_now=now)
        result = assess_shadow(converted, calibration, replay_now=now)
        row, reason = asdict(result), converted.reason
        if converted.ok:
            if last_scan is not None and lower <= last_scan:
                # An overlap is also ambiguous: it cannot prove this frame
                # was captured after the previous accepted observation.
                reason = "capture_not_advanced"
                row = {"state": "unknown", "reason": reason}
            else:
                last_scan = upper
        records.append(dict(output, conversion=reason, terrain=row))
    totals = {s: 0 for s in ("supported", "hazard", "unknown")}
    for r in records:
        totals[r["terrain"]["state"]] += 1
    review = {"robot_id": expected.robot_id, "records": records, "totals": totals}
    if raw_clocks:
        review["timing_mode"] = "bounded_raw_clocks"
    return review, origin


def _decode_json(raw):
    try:
        return _object(json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                                parse_float=_float, parse_int=_int,
                                parse_constant=_bad_constant), "document")
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Evidence must be bounded UTF-8 JSON") from exc


def review_file(path):
    """Review an immutable copy of the input bytes; never rewrites it."""
    report, _ = _load_review(path, fleet_only=False)
    return report


def load_fleet_archive(path):
    """Return (CLI-format report, NavMap) from one fleet review.

    The grid is the same verified object used by the planner; a viewer need
    not reopen the manifest's map path or trust a second read of its contents.
    """
    return _load_review(path, fleet_only=True)


def review_dispatch_lab(path):
    """Rehearse navigation dispatch on a private in-memory sink; no hardware path."""
    report, _ = _load_review(path, fleet_only=True, dispatch_lab=True)
    return report


def _load_review(path, *, fleet_only, dispatch_lab=False):
    # Permit a symlink to a regular manifest; its artifacts live beside the
    # resolved target. Do not block a UI worker opening an unwritten pipe or
    # device. The fstat is authoritative if a file is replaced after stat.
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a regular evidence file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular evidence file")
        if info.st_size > _MAX_DOCUMENT:
            raise ValueError("Evidence file exceeds 16 MiB")
        with os.fdopen(fd, "rb", closefd=False) as file:
            raw = file.read(_MAX_DOCUMENT + 1)
    finally:
        os.close(fd)
    if len(raw) > _MAX_DOCUMENT:
        raise ValueError("Evidence file exceeds 16 MiB")
    doc = _decode_json(raw)
    schema = doc.get("schema")
    if fleet_only and schema != _FLEET:
        raise ValueError("Expected a fleet shadow manifest")
    if schema not in (_STOP, _TERRAIN, _FLEET, _COMMISSIONING):
        raise ValueError("Unsupported observation schema")
    if type(doc.get("version")) is not int or doc["version"] not in ((1,) if schema in (_FLEET, _COMMISSIONING) else (1, 2)):
        raise ValueError("Unsupported observation version")
    nav = None
    if schema == _STOP:
        review, kind = _stop_review(doc)
    elif schema == _COMMISSIONING:
        from go2_commissioning import review_commissioning
        review = review_commissioning(doc,path.parent)
        kind = doc["evidence_level"]
    elif schema == _FLEET:
        from go2_fleet_shadow import review_fleet_with_map
        if dispatch_lab:
            review, nav = review_fleet_with_map(doc, path.parent, dispatch_lab=True)
        else:
            review, nav = review_fleet_with_map(doc, path.parent)
        kind = doc["evidence_kind"]
    else:
        review, kind = _terrain_review(doc)
    return {
        "schema": "unitree.go2-site-evidence-review", "version": 1,
        "mode": ("offline_dispatch_lab" if dispatch_lab else "offline_commissioning_audit"
                 if schema == _COMMISSIONING else "offline_site_evidence"),
        "input_schema": schema,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "evidence_kind": kind, "motion_authorized": False,
        "source_authenticity_verified": False,
        "review": review,
    }, nav


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dispatch-lab", action="store_true",
                        help="rehearse fleet motion authority in memory; hardware is unavailable")
    mode.add_argument("--verify-handoff", action="store_true",
                      help="check a local Go2 handoff ZIP without extracting or executing it")
    parser.add_argument("--expected-sha256", help="external ZIP fingerprint for --verify-handoff")
    parser.add_argument("input", type=Path, help="Local evidence document or handoff ZIP")
    args = parser.parse_args(argv)
    if args.expected_sha256 is not None and not args.verify_handoff:
        parser.error("--expected-sha256 requires --verify-handoff")
    try:
        if args.verify_handoff:
            from go2_handoff_integrity import verify_archive
            reviewed = verify_archive(args.input,expected_sha256=args.expected_sha256)
        else:
            review = review_dispatch_lab if args.dispatch_lab else review_file
            reviewed = review(args.input)
        result = json.dumps(reviewed, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
