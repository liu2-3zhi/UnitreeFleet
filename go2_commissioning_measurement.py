"""Numerical comparisons for offline review of a preregistered commissioning trial.

Each row is scoped to a case/participant/channel/direction by the caller. Counts
cover the *whole* reviewed row and extrema include its worst repetition, not its
mean. Values are supplied from the referenced records; this module verifies
neither their provenance nor physical stop, watchdog operation or motion authority.
"""
from __future__ import annotations

from math import isfinite


# (canonical unit, inclusive comparison, fixed policy boundary or None).
# A maximum violation count of zero and minimum positive coverage cannot be
# relaxed by changing a criteria document. Physical thresholds come from the
# site, not from firmware defaults, body dimensions or point-cloud resolution.
_ZERO = ("count", "max", 0)
_COVER = ("count", "min", 1)
_MATCH = ("0/1", "min", 1)
_ERR_M = ("m", "max", None)
_ERR_RAD = ("rad", "max", None)
_DELAY = ("s", "max", None)
_CLEARANCE = ("m", "min", None)
_DWELL = ("s", "min", None)

STOP_CASES = frozenset({"M1-2", "M2-2", "M4-1", "M4-3", "M5-2"})

METRICS = {
    "SITE-1": {
        "uncontrolled_zone_entries": _ZERO,
        "missing_safety_roles": _ZERO,
        "emergency_stop_checks": _COVER,
        "min_exclusion_clearance_m": _CLEARANCE,
        "registered_map_digest_equal": _MATCH,
    },
    "SITE-2": {
        "device_binding_mismatches": _ZERO,
        "unverified_watchdog_configurations": _ZERO,
        "observed_watchdog_timeout_s": _DELAY,
        "max_clock_pairing_error_s": _DELAY,
        "registered_calibration_digest_equal": _MATCH,
    },
    "M1-1": {
        "unexpected_motion_commands": _ZERO,
        "go2_commands_to_g1": _ZERO,
        "incorrect_readback_displays": _ZERO,
        "verified_reconnect_readbacks": _COVER,
        "max_readback_age_s": _DELAY,
    },
    "M1-2": {
        "old_owner_motion_commands": _ZERO,
        "unobserved_stops_displayed_stable": _ZERO,
        "external_post_disconnect_stops": _COVER,
        "max_disconnect_to_stop_s": _DELAY,
        "max_stop_distance_m": _ERR_M,
    },
    "M2-1": {
        "archive_digest_equal": _MATCH,             # bytewise digest comparison
        "map_geometry_mismatches": _ZERO,          # axes, scale, origin, forbidden cells
        "ambiguous_positions_accepted": _ZERO,
        "independent_holdout_points": _COVER,      # excluded from fitting
        "max_holdout_error_m": _ERR_M,
    },
    "M2-2": {
        "independent_new_structures": _COVER,      # not repeated static frames
        "unsupported_confirmations": _ZERO,
        "max_reference_displacement_m": _ERR_M,
        "max_relative_position_error_m": _ERR_M,
        "max_relative_yaw_error_rad": _ERR_RAD,
        "max_cancel_to_stop_s": _DELAY,
    },
    "M2-3": {
        "stale_bindings_accepted": _ZERO,
        "unaffected_member_recalibrations": _ZERO,
        "max_relative_position_error_m": _ERR_M,
        "max_relative_yaw_error_rad": _ERR_RAD,
        "max_inverse_closure_error_m": _ERR_M,
    },
    "M3-1": {
        "unexpected_motion_commands": _ZERO,       # any device motion call is unexpected
        "invalid_targets_accepted": _ZERO,
        "stale_routes_after_rejection": _ZERO,
        "independent_ground_targets": _COVER,
        "max_pick_error_m": _ERR_M,
    },
    "M4-1": {
        "preconfirmation_motion_commands": _ZERO,
        "premature_arrivals": _ZERO,
        "max_arrival_error_m": _ERR_M,
        "max_arrival_yaw_error_rad": _ERR_RAD,
        "min_observed_settled_s": _DWELL,
        "max_stop_distance_m": _ERR_M,
    },
    "M4-2": {
        "unsafe_or_unobserved_foothold_entries": _ZERO,
        "forbidden_zone_entries": _ZERO,
        "stale_ground_motion_commands": _ZERO,
        "min_braking_sweep_clearance_m": _CLEARANCE,
        "max_perception_to_brake_s": _DELAY,
    },
    "M4-3": {
        "unverified_channel_commands": _ZERO,
        "automatic_restarts": _ZERO,
        "obstacle_interventions": _COVER,          # physical, for THIS channel
        "min_intervention_clearance_m": _CLEARANCE,
        "max_intervention_to_stop_s": _DELAY,
    },
    "M5-1": {
        "unsafe_formation_entries": _ZERO,
        "uncommanded_formation_splits": _ZERO,
        "max_formation_offset_error_m": _ERR_M,
        "min_swept_clearance_m": _CLEARANCE,
        "min_interbody_clearance_m": _CLEARANCE,   # body to body, not center distance
    },
    "M5-2": {
        "post_fault_advances": _ZERO,
        "automatic_restarts": _ZERO,
        "unobserved_members_displayed_stable": _ZERO,
        "max_fault_to_stop_s": _DELAY,
        "max_stop_distance_m": _ERR_M,
    },
}


def _shape(obj, keys, path):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError(f"{path}: expected exactly {', '.join(sorted(keys))}")


def _number(value, unit, path):
    if unit == "count":
        ok = type(value) is int and 0 <= value < (1 << 63)
    elif unit == "0/1":
        ok = type(value) is int and value in (0, 1)
    else:
        # bool, strings, NaN, infinities and non-representable JSON integers do
        # not denote measurements. In particular math.isfinite(10**500) raises.
        try:
            ok = type(value) in (int, float) and value >= 0 and isfinite(value)
        except OverflowError:
            ok = False
    if not ok:
        raise ValueError(f"{path}: invalid nonnegative finite {unit} quantity")


def validate_criteria(criteria):
    """Validate the entire preregistration. There are no optional/default limits."""
    _shape(criteria, METRICS.keys(), "criteria")
    for case, specs in METRICS.items():
        limits = criteria[case]
        _shape(limits, specs.keys(), case)
        for metric, (unit, op, bound) in specs.items():
            row, path = limits[metric], f"{case}.{metric}"
            _shape(row, {"unit", "limit"}, path)
            if row["unit"] != unit:
                raise ValueError(f"{path}: expected unit {unit}")
            limit = row["limit"]
            _number(limit, unit, path + ".limit")
            if bound is not None:
                if (op == "min" and limit < bound) or (op == "max" and limit > bound):
                    raise ValueError(f"{path}: cannot relax fixed {op}imum {bound} {unit}")
            elif op == "min" and limit <= 0:
                raise ValueError(f"{path}: a positive preregistered margin or duration is required")
    return criteria


def assess_measurements(case, criteria, measures):
    """Return numerical comparisons only. Missing/malformed data are not a pass."""
    validate_criteria(criteria)
    if type(case) is not str or case not in METRICS:
        raise ValueError("unknown commissioning measurement case")
    specs = METRICS[case]
    _shape(measures, specs.keys(), f"{case}.measurements")
    out = []
    for metric, (unit, op, _) in specs.items():
        row = measures[metric]
        path = f"{case}.{metric}"
        _shape(row, {"unit", "value"}, path)
        if row["unit"] != unit:
            raise ValueError(f"{path}: expected unit {unit}")
        value = row["value"]
        _number(value, unit, path + ".value")
        limit = criteria[case][metric]["limit"]
        out.append({"metric": metric, "value": value, "unit": unit, "limit": limit,
                    "passed": value >= limit if op == "min" else value <= limit})
    return out


def synthetic_criteria():
    """Arbitrary demo numbers for simulated fixtures only; never field defaults."""
    return {case: {name: {"unit": unit, "limit": bound if bound is not None else .125}
                   for name, (unit, _, bound) in specs.items()} for case, specs in METRICS.items()}
