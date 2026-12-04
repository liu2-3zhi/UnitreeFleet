"""Generate three offline Go2 commissioning examples in a *new* directory.

    python -m examples.make_go2_commissioning_fixture /tmp/commissioning-demo

Add --synthetic-only to generate the map without reading any site PCD.
All trials, channel names, external-camera samples, thresholds, and outcomes
are invented test data. Even complete coverage is not a field qualification.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.make_go2_fleet_shadow_fixture import make_fixture as make_fleet_fixture
from go2_commissioning import scope_digest
from go2_commissioning_measurement import STOP_CASES, synthetic_criteria
from go2_commissioning_scope import binding, key, requirements
from go2_map_localization import load_map_bundle
from go2_navigation_run import map_key
from go2_stop_observation import analyze_stop_observations


def _bytes(directory, name, body):
    with (directory / name).open("xb") as f:
        f.write(body)
    return {"path": name, "sha256": sha256(body).hexdigest()}


def _json(directory, name, doc):
    body = json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return _bytes(directory, name, (body + "\n").encode("utf-8"))


def _scope(directory, *, synthetic_only):
    # Reuse the fleet demo's map bundle; synthetic-only never opens a site PCD.
    with TemporaryDirectory(prefix="go2-commissioning-fixture-") as tmp:
        fleet = Path(tmp) / "fleet"
        make_fleet_fixture(fleet, synthetic_only=synthetic_only)
        ref = _bytes(directory, "map.go2map", (fleet / "map.go2map").read_bytes())
    nav = load_map_bundle(directory / ref["path"]).nav
    roles = ("manual", "precision", "calibration", "navigation", "formation")
    return {
        "site_id": "simulated-room", "trial_id": "simulated-commissioning-1",
        "sdk_version": "simulated-sdk-1", "app_sha256": sha256(b"simulated-app").hexdigest(),
        "config_sha256": sha256(b"simulated-config").hexdigest(),
        "map_key": list(map_key(nav)), "map": ref,
        "members": {rid: {"model": "Go2", "firmware": "simulated-firmware-1",
                          "calibration_id": f"simulated-cal-{rid}", "connection_epoch": epoch,
                          "odom_session": f"simulated-odom-{rid}", "clock_id": "simulated-commissioning-reference",
                          "channels": {role: f"simulated-{role}" for role in roles}}
                    for epoch, rid in enumerate(("A", "B"), start=1)},
    }


def _stop(member, req, sample_id, index):
    # The external instrument is simulated too. Invent one repetition in
    # which the trigger, a sample at request, and an independent clock anchor
    # coincide. All other samples have uncertainty and arrive 2 ms later.
    ms = 1_000_000
    at, tick = index * 4_000 * ms, 1_000 * ms
    request_id, camera = sample_id + "-request", sample_id + "-camera-boot"
    if req["case"]=="M5-2":
        # Match one coordinator event across both independent external captures.
        at, request_id = 400_000*ms, "simulated-fleet-fault-request"
    ident = dict(robot_id=req["robot_id"], session_id=f'{member["connection_epoch"]}:{member["odom_session"]}',
                 clock_id=member["clock_id"])
    arrival = req["case"] == "M4-1"
    loss = req["case"] == "M1-2"
    config = dict(ident, evidence_kind="simulation", linear_stop_mps=.025, angular_stop_radps=.05,
                  stable_s=.15 if arrival else .04, max_sample_gap_s=.02,
                  streams={"external": {"kind": "external", "frame_id": "sim-camera-frame"}})
    clocks = {"external": {"source_clock_id": camera, "reference_clock_id": member["clock_id"],
                           "max_drift_ppm": 100, "anchors": [
                               {"tick_ns": tick + dt * ms, "reference_min_ns": at + dt * ms - uncertainty,
                                "reference_max_ns": at + dt * ms + uncertainty}
                               for dt, uncertainty in ((-50, 100_000), (0, 0), (300, 100_000))]}}
    def event(kind, dt, **fields):
        return dict(ident, type=kind, received_ns=at + dt * ms, **fields)

    events = [event("connection", -40, connected=True)]
    if loss:
        # This is a loss of link, not a successful manual transaction. The
        # watchdog event itself does not establish the eventual measured rest.
        events.append(event("connection", 0, connected=False))
    events += [event("stop_request", 0, request_id=request_id, reason="link_loss" if loss else "manual"),
               event("stop_tx", 1, request_id=request_id, result="failed" if loss else "acknowledged")]
    if loss:
        events.append(event("watchdog", 3, fired=True))
    for dt in range(0, 251 if arrival else 101, 10):
        x, vx = {0: (0., .10), 10: (.0008, .06), 20: (.0012, .02)}.get(dt, (.0013, 0.))
        events.append(event("observation", dt + 2, source="external", frame_id="sim-camera-frame",
                            x_m=x, y_m=0., yaw_rad=0., vx_mps=vx, vy_mps=0., wz_radps=0.,
                            sample_clock={"clock_id": camera, "tick_ns": tick + dt * ms,
                                          "uncertainty_ns": 100_000 if dt else 0}))
    events.sort(key=lambda e: e["received_ns"])
    raw = {"schema": "unitree.go2-stop-observations", "version": 2,
           "config": config, "events": events, "clock_mappings": clocks}
    trial, = analyze_stop_observations(config, events, clock_mappings=clocks)["trials"]
    return raw, {"id": request_id, "at_ns": at}, trial


def make_fixture(directory, *, synthetic_only=False):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    scope = _scope(directory, synthetic_only=synthetic_only)
    criteria = synthetic_criteria()
    digest = scope_digest(scope)
    stop_rules = {case: {"linear_stop_mps":.025,"angular_stop_radps":.05,"max_sample_gap_s":.02,
                         "max_sample_age_s":.02,"stable_s":.15 if case=="M4-1" else .04}
                  for case in sorted(STOP_CASES)}
    protocol = _json(directory, "protocol.simulated.json",
                     {"schema": "unitree.go2-commissioning-protocol", "version": 1,
                      "scope_sha256": digest, "criteria": criteria, "stop_rules":stop_rules})
    complete = {"schema": "unitree.go2-commissioning", "version": 1, "evidence_level": "simulation",
                "scope": scope, "protocol": protocol, "submissions": []}
    incomplete, wrong_scope = deepcopy(complete), deepcopy(complete)
    other = deepcopy(scope)
    other["members"]["B"]["firmware"] = "simulated-other-firmware"
    mismatched = ("M4-3", "B", "precision", None)
    missing = {mismatched, ("M4-2", "B", "navigation", "forward")}
    for i, req in enumerate(requirements(scope), start=1):
        ident = key(req)
        sample_id = f"sim-trial-{i:03d}"
        # Values *at* each locked threshold exercise inclusive comparisons and
        # preserve integer units. They are not derived from real measurements.
        measures = {name: {"unit": c["unit"], "value": c["limit"]}
                    for name, c in criteria[req["case"]].items()}
        if req["case"] in STOP_CASES:
            raw, request, trial = _stop(scope["members"][req["robot_id"]], req, sample_id, i)
            # These measurements come from the recorded trajectory, not the limit.
            for metric, result in (("max_disconnect_to_stop_s", "latency_s"),
                                   ("max_cancel_to_stop_s", "latency_s"),
                                   ("max_intervention_to_stop_s", "latency_s"),
                                   ("max_fault_to_stop_s", "latency_s"),
                                   ("max_stop_distance_m", "residual_travel_m"),
                                   ("min_observed_settled_s", "stable_window_s")):
                if metric in measures:
                    measures[metric]["value"] = trial[result]
        else:
            raw = {"schema": "unitree.go2-synthetic-case-record", "version": 1,
                   "evidence_kind": "simulation", "sample_id": sample_id, "requirement": req,
                   "synthetic_readings": measures}
            request = None
        source = _json(directory, f"{sample_id}.raw.json", raw)
        doc = {"schema": "unitree.go2-commissioning-observation", "version": 1,
               "evidence_level": "simulation", "scope_sha256": digest, "protocol_sha256": protocol["sha256"],
               **req, "binding": binding(scope, req), "sample_id": sample_id,
               "source": {"kind": "simulation", "artifact": source},
               "measurements": measures, "stop_request": request}
        row = {**req, "artifact": _json(directory, f"{sample_id}.observation.json", doc)}
        complete["submissions"].append(row)
        if ident not in missing:
            incomplete["submissions"].append(row)
        if ident == mismatched:
            # Hashes in the manifest still match the actual bytes; it is the
            # trial scope inside this one observation, not its file, that is wrong.
            altered = dict(doc, scope_sha256=scope_digest(other))
            row = {**req, "artifact": _json(directory, f"{sample_id}.wrong-scope.json", altered)}
        wrong_scope["submissions"].append(row)
    for label, manifest in (("complete", complete), ("incomplete", incomplete), ("wrong-scope", wrong_scope)):
        _json(directory, f"commissioning.{label}.simulated.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("--synthetic-only", action="store_true", help="generate all geometry without a site PCD")
    args = parser.parse_args()
    make_fixture(args.new_directory, synthetic_only=args.synthetic_only)


if __name__ == "__main__":
    main()
