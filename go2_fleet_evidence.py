"""Decode one synchronized *recorded* Go2 feedback set for the offline fleet replay.

This codec does not contact devices or authenticate field records. A named
measurement, GET response and explicit channel trial are evidence types, not
permissions. All four streams are evaluated against their original acquisition
intervals on every call. Replaying an ID never renews its timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass

from go2_avoidance import AvoidanceState
from go2_replay_clock import ClockMapping, is_ns


_ROLES = ("feedback", "avoidance", "obstacle", "channel")
_BIND = {"robot_id", "connection_epoch", "odom_session", "clock_id"}
_COMMON = {"id", "received_ns", "sample_clock"}
_EXTRA = {
    "feedback": {"odom_pose"},
    "avoidance": {"operation", "status_code", "requested", "actual"},
    "obstacle": {"zone", "result"},
    "channel": {"channel_id", "trial_id", "watchdog", "drive", "speed_envelope"},
}
_NS = 1_000_000_000


def _named(value):
    return isinstance(value, str) and 1 <= len(value) <= 256 and bool(value.strip())


def _binding(raw):
    if (not isinstance(raw, dict) or set(raw) != _BIND
            or not is_ns(raw["connection_epoch"])
            or not all(_named(raw[key]) for key in _BIND - {"connection_epoch"})):
        raise ValueError("invalid fleet observation binding")
    return dict(raw)


@dataclass(frozen=True)
class FleetObservation:
    reason: str | None
    pose: tuple[float, float, float, float] | None
    stamp_bounds: tuple[int, int] | None
    avoidance: AvoidanceState
    obstacle_clear: bool | None
    watchdog_verified: bool
    drive_channel_verified: bool
    speed_envelope_verified: bool
    records: dict


class FeedbackEvidence:
    """One manifest binding/drive channel; no mutable record cache or last-good fallback."""

    def __init__(self, binding, clocks, channel_id):
        self._binding = _binding(binding)
        if not _named(channel_id):
            raise ValueError("expected a named fleet drive channel")
        if not isinstance(clocks, dict) or set(clocks) != set(_ROLES):
            raise ValueError("expected one named clock mapping per fleet evidence role")
        self._channel = channel_id
        self._clocks = {}
        by_boot = {}
        for role in _ROLES:
            raw = clocks[role]
            clock = ClockMapping.from_record(raw, reference_clock_id=self._binding["clock_id"])
            if clock.source_clock_id in by_boot and by_boot[clock.source_clock_id] != raw:
                raise ValueError("conflicting mappings for shared source boot")
            by_boot[clock.source_clock_id] = raw
            self._clocks[role] = clock

    @staticmethod
    def _audit(row):
        # Keep only protocol-defined, JSON-safe primitives. A report is detached
        # from its input; malformed nested data isn't copied into audit fields.
        row = row if isinstance(row, dict) else {}
        stamp = row.get("sample_clock")
        raw = None
        if isinstance(stamp, dict):
            raw = {k: (v if (_named(v) if k == "clock_id" else is_ns(v)) else None)
                   for k in ("clock_id", "tick_ns", "uncertainty_ns")
                   if (v := stamp.get(k)) is not None}
        return dict(id=row.get("id") if _named(row.get("id")) else None,
                    received_ns=row.get("received_ns") if is_ns(row.get("received_ns")) else None,
                    sample_clock=raw, bounds_ns=None, reason=None)

    def _clock(self, role, row, audit, now, max_age, base):
        if row is None:
            return "missing_record"
        if not isinstance(row, dict) or set(row) != _COMMON | _EXTRA[role]:
            return "record_fields"
        if not _named(row["id"]) or not is_ns(row["received_ns"]):
            return "record_identity_or_receipt"
        if row["sample_clock"] is None:
            return "missing_sample_clock"
        try:
            bounds, cause = self._clocks[role].project_sample(row["sample_clock"])
        except ValueError:
            return "invalid_sample_clock"
        if cause is not None:
            return cause
        audit["bounds_ns"] = bounds
        lo, hi = bounds
        if lo < base:
            return "sample_before_base"
        if hi > row["received_ns"] or row["received_ns"] > now:
            return "capture_or_receipt_in_future"
        if now - lo > max_age:
            return "stale_capture"
        return None

    def _payload(self, role, row):
        if role == "feedback":
            v = row["odom_pose"]
            # Bound before float conversion, including arbitrarily large JSON ints.
            if (not isinstance(v, (list,tuple)) or len(v) != 4
                    or not all(type(x) in (float, int) and -1e12 <= x <= 1e12 for x in v)):
                return "invalid_odom_pose"
        elif role == "avoidance":
            if row["operation"] != "GET":
                return "not_device_get"
            if (type(row["status_code"]) is not int or not -(1 << 31) <= row["status_code"] < (1 << 31)
                    or type(row["requested"]) is not bool or type(row["actual"]) is not bool):
                return "invalid_device_get"
        elif role == "obstacle":
            if row["zone"] != "braking_sweep" or row["result"] not in ("clear", "blocked", "unknown"):
                return "invalid_obstacle_zone_or_result"
        else:
            if row["channel_id"] != self._channel or not _named(row["trial_id"]):
                return "wrong_channel_or_missing_trial"
            if not all(_named(row[key]) for key in ("watchdog", "drive", "speed_envelope")):
                return "invalid_trial_observations"
        return None

    def at(self, raw, now_ns, *, max_age_ns, base_ns):
        """Decode a tick. Failure suppresses all positive gates; report the first failing role.

        now_ns and base_ns are reference clock ticks; choose base_ns at/before
        the first admissible capture. stamp_bounds stays absolute integer ns;
        avoidance.read_at is seconds since base_ns *after* integer subtraction.
        """
        data = raw if isinstance(raw, dict) else {}
        audit = {role: self._audit(data.get(role)) for role in _ROLES}
        cause = None
        if not all(is_ns(v) for v in (now_ns,max_age_ns,base_ns)) or max_age_ns == 0 or base_ns > now_ns:
            cause = "invalid_tick_budget_or_base"
        elif set(data) - (set(_ROLES) | {"binding"}):
            cause = "unexpected_evidence_fields"
        else:
            try:
                actual = _binding(data.get("binding"))
            except ValueError:
                actual = None
            if actual != self._binding:
                cause = "binding_mismatch"

        if cause is not None:
            for record in audit.values():
                record["reason"] = cause
        else:
            for role, record in audit.items():
                row = data.get(role)
                bad = self._clock(role, row, record, now_ns, max_age_ns, base_ns)
                if bad is None:
                    bad = self._payload(role, row)
                record["reason"] = bad
                if bad and cause is None:
                    cause = role + ":" + bad
        epoch = self._binding["connection_epoch"]
        if cause:
            return FleetObservation(cause, None, None,
                                    AvoidanceState(status="unknown", detail=cause, connection_epoch=epoch),
                                    None, False, False, False, audit)

        av = data["avoidance"]
        if av["status_code"] == 0:
            switch = AvoidanceState(av["requested"], av["actual"],
                                    "verified" if av["requested"] == av["actual"] else "mismatch", "",
                                    (audit["avoidance"]["bounds_ns"][0] - base_ns) / _NS, epoch)
        else:
            switch = AvoidanceState(av["requested"], None, "error", f"GET status {av['status_code']}",
                                    None, epoch)
        channel = data["channel"]
        audit["channel"]["trial_id"] = channel["trial_id"]
        audit["channel"]["channel_id"] = self._channel
        return FleetObservation(None, tuple(map(float, data["feedback"]["odom_pose"])),
                                audit["feedback"]["bounds_ns"], switch,
                                {"clear":True, "blocked":False, "unknown":None}[data["obstacle"]["result"]],
                                channel["watchdog"] == "observed", channel["drive"] == "obstacle_intervened",
                                channel["speed_envelope"] == "measured", audit)
