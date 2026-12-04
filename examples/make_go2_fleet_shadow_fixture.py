"""Generate two OFFLINE SIMULATIONS for the Go2 fleet shadow evidence join.

A short, stationary measurement sequence is intentional: predicted twists are
not integrated into odometry or attributed to a robot. Map/scans use disjoint
returns from one archive by default. Use --synthetic-only for procedural
geometry without any site scans. The walkable grid, external landmarks, clocks,
channel trials, watchdog, terrain and stop feedback are synthetic. Nothing
here describes a surveyed venue, proves physical stopping, or sends a command.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from examples.make_go2_site_fixture import terrain_raw_clock_document
from go2_map_localization import save_map_bundle
from go2_navigation_lab import _SIM_LIMITS
from lidar_mapping import PointCloudMap, transform_points
from offline_nav_map import NavMap, PcdSource

_NS = 1_000_000_000
_CLOCK = "simulated-fleet-host-boot-1"
_CHANNEL = "simulated-only/virtual-command-sink"
_MEMBERS = ("A", "B")
_ROLES = ("feedback", "avoidance", "obstacle", "channel")
_TICKS = tuple(10 * _NS + i * 100_000_000 for i in range(1, 6))
_FAULT_NS = _TICKS[1]
_FIXTURE = (Path(__file__).resolve().parents[1] / "tests/testdata/pointcloud" /
            "live-20261129-181805-side-by-side" / "02-cloud.pcd")


def _write(directory, name, doc):
    path = directory / name
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(doc, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    return _artifact(path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifact(path):
    return {"path": path.name, "sha256": _sha(path)}


def _binding(rid):
    return {"robot_id": rid, "connection_epoch": 1, "odom_session": f"sim-odom-{rid}", "clock_id": _CLOCK}


def _clock(role, rid):
    # Each input has its own raw counter and boot identity. All spans are
    # bracketed by two independent simulated host-domain anchor intervals.
    offset = (3 + ord(rid) + sum(map(ord, role))) * _NS
    return {"source_clock_id": f"sim-{rid}-{role}-boot-1", "reference_clock_id": _CLOCK,
            "max_drift_ppm": 100, "anchors": [
                {"tick_ns": t + offset, "reference_min_ns": t - 300_000, "reference_max_ns": t + 300_000}
                for t in (9 * _NS, 12 * _NS)]}


def _stamp(mapping, sample_ns):
    offset = mapping["anchors"][0]["tick_ns"] - 9 * _NS
    return {"clock_id": mapping["source_clock_id"], "tick_ns": sample_ns + offset, "uncertainty_ns": 100_000}


def _clocked_record(mapping, rid, role, i, now, **data):
    return {"id": f"{rid}-{role}-{i}", "received_ns": now - 2_000_000,
            "sample_clock": _stamp(mapping, now - 14_000_000), **data}


def _inverse_pose(p):
    c, s = math.cos(p[3]), math.sin(p[3])
    return (-c*p[0] - s*p[1], s*p[0] - c*p[1], -p[2], -p[3])


def _procedural_returns(seed):
    """Independently sample a made-up floor, two walls and a short end panel."""
    rng = np.random.default_rng(seed)
    patches = [
        (1400, (-1.5, -1., 0.), (3.5, 3., 0.)),
        (850, (-1.75, -1., .30), (-1.75, 2.5, 1.80)),
        (900, (-1.20, 3.4, .30), (3., 3.4, 1.40)),
        (500, (3.7, -.7, .40), (3.7, 1.1, .95)),
    ]
    return np.vstack([rng.uniform(lo, hi, (n, 3)) for n, lo, hi in patches])


def _archived_returns():
    raw = PointCloudMap.from_pcd(_FIXTURE).snapshot()
    # Synthetic survey positions are near *observed returns* in disjoint
    # point samples. They are not inferred cross-robot pose truth.
    indices = np.random.default_rng(1368).permutation(len(raw))
    target, source = raw[indices[:2400]], raw[indices[2400:4800]]
    chosen = []
    for anchor in ((-.2, -.2), (2.25, .8), (.9, 2.1), (-1.5, 1.)):
        for i in np.argsort(np.linalg.norm(source[:, :2] - anchor, axis=1)):
            pt = source[i]
            if np.min(np.linalg.norm(target - pt, axis=1)) < .09:
                chosen.append(pt)
                break
        else:
            raise ValueError("No shared surveyed control near the requested anchor")
    return target, {rid: source for rid in _MEMBERS}, np.asarray(chosen)


def _map_inputs(directory, *, synthetic_only):
    if synthetic_only:
        # Known features of the model, not picked to fit a sample or guessed
        # transform. Last point is held out; A/B/map have separate RNG streams.
        marks = np.array([[-1.75, -.6, .7], [.75, 3.4, .9], [3.7, .5, .62], [1.25, -.55, 0.]])
        target = _procedural_returns(2361)
        sources = {"A": _procedural_returns(2362), "B": _procedural_returns(2363)}
    else:
        target, sources, marks = _archived_returns()
    map_pcd = directory / "map.pcd"
    PointCloudMap(points=target).export_pcd(map_pcd)
    floor = float(np.quantile(target[:, 2], .1))
    # Deliberately invented wide flat floor, not free space inferred from the PCD.
    grid = NavMap("procedural-test-room" if synthetic_only else "simulated-room", 1, .5, (-2.25, -2.25),
                  tuple(["#"*16] + ["#"+"."*14+"#"]*12 + ["#"*16]),
                  source_pcd=PcdSource(map_pcd.name, _sha(map_pcd), floor))
    out = directory / "map.go2map"
    save_map_bundle(grid, map_pcd, out)
    # ZIP entry timestamps normally use wall-clock time. Normalize them in
    # these synthetic artifacts only, so repeated manifests match bytewise.
    with ZipFile(out) as archive:
        members = [(name, archive.read(name)) for name in archive.namelist()]
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in members:
            info = ZipInfo(name, date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)

    jobs, scans = [], {}
    # In this synthetic survey A defines the map axes (exactly east); B has
    # an independent, rotated odom origin. Both still pass localization and
    # held-out checks. Transform body poses back, don't subtract raw odoms.
    for rid, tf, body_map in [("A", (0., 0., 0., 0.), (0., 0., 0., 0.)),
                              ("B", (-1.3, .4, -.05, -.52), (0., 2., 0., 0.))]:
        inv = _inverse_pose(tf)
        file = directory / f"odom-{rid}.pcd"
        PointCloudMap(points=transform_points(sources[rid], inv)).export_pcd(file)
        scans[file.name] = _sha(file)
        observed = transform_points(marks, inv)
        xyz = transform_points([body_map[:3]], inv)[0]
        odom = [*xyz, body_map[3] + inv[3]]
        bind = _binding(rid)
        jobs.append({"id": rid, "connection_epoch": bind["connection_epoch"], "odom_session": bind["odom_session"],
                     "scan": file.name, "frame": "odom", "odom_pose": odom,
                     "landmark_pairs": {"odom": observed[:3].tolist(), "map": marks[:3].tolist()},
                     "check_pairs": {"odom": observed[3:].tolist(), "map": marks[3:].tolist()}})
    meta = _write(directory, "observations.json", {"schema":"unitree.go2-map-observations", "version":1,
                  "map_id":grid.map_id, "revision":grid.revision, "robots":jobs})
    return _artifact(out), {"observations": meta, "scans": scans,
                            "at_ns": 10*_NS, "valid_until_ns": 11*_NS}, {r["id"]:r["odom_pose"] for r in jobs}


def _terrain(rid):
    doc = terrain_raw_clock_document()
    bind = {**_binding(rid), "calibration_id": f"SIMULATED-NOT-CALIBRATED-{rid}"}
    doc["expected"] = bind
    doc["calibration"]["calibration_id"] = bind["calibration_id"]
    doc["sensor_mount"]["binding"] = bind
    sample = doc["frames"][0]
    clocks = {role:_clock(f"terrain-{role}",rid) for role in doc["clock_mappings"]}
    doc["clock_mappings"] = clocks
    frames = []
    for now in _TICKS:
        frame = deepcopy(sample)
        for key in ("scan","body"):
            frame[key]["binding"] = bind
        frame["body"]["linear_velocity_body"] = [0.,0.,0.]
        frame["body"]["angular_velocity_body"] = [0.,0.,0.]
        frame["body"]["requested_level"] = [.35,0.,0.]
        frame["timing"] = {"received_ns": now - 2_000_000, "replay_ns": now,
                           **{role: _stamp(mapping,now-14_000_000) for role,mapping in clocks.items()}}
        frames.append(frame)
    doc["frames"] = frames
    return doc


def _stop(rid):
    bind = _binding(rid)
    identity = {"robot_id":rid,"session_id":f"{bind['connection_epoch']}:{bind['odom_session']}","clock_id":_CLOCK}
    stream = "external"
    req = f"sim-stop-{rid}-1"
    clock = _clock("stop-camera",rid)
    def event(kind, receipt_ns, **extra):
        return {**identity, "type":kind, "received_ns":receipt_ns, **extra}
    def sample(sample_ns):
        return event("observation",sample_ns+5_000_000,source=stream,frame_id="sim-camera-frame",
                     sample_clock=_stamp(clock,sample_ns),x_m=0.0,y_m=(0. if rid=="A" else 2.),
                     yaw_rad=0.,vx_mps=0.,vy_mps=0.,wz_radps=0.)
    events = [event("connection", _FAULT_NS-150_000_000, connected=True),
              sample(_FAULT_NS-90_000_000),
              event("stop_request",_FAULT_NS,request_id=req,reason="telemetry_timeout"),
              event("stop_tx",_FAULT_NS+4_000_000,request_id=req,result="acknowledged")]
    events.extend(sample(_FAULT_NS + delta) for delta in (10_000_000,100_000_000,190_000_000,280_000_000))
    doc = {"schema":"unitree.go2-stop-observations","version":2,
           "config":{**identity,"evidence_kind":"simulation","linear_stop_mps":.025,"angular_stop_radps":.05,
                     "stable_s":.24,"max_sample_gap_s":.12,"streams":{stream:{"kind":"external","frame_id":"sim-camera-frame"}}},
           "events":events,"clock_mappings":{stream:clock}}
    return doc,req


def make_fixture(directory, *, synthetic_only=False):
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    map_ref, localization, odom = _map_inputs(directory, synthetic_only=synthetic_only)
    good = {"schema":"unitree.go2-fleet-shadow","version":1,"evidence_kind":"simulation","clock_id":_CLOCK,
            "map":map_ref,"localization":localization,"leader":"A","goal":[1.,0.],"channel_id":_CHANNEL,
            "limits":asdict(_SIM_LIMITS),"max_team_skew_ns":25_000_000,"members":{},"ticks":[]}
    stops = {}
    for rid in _MEMBERS:
        clocks = {role:_clock(role,rid) for role in _ROLES}
        terrain = _write(directory,f"terrain-{rid}.json",_terrain(rid))
        stop,request_id=_stop(rid)
        stops[rid]=(_write(directory,f"stop-{rid}.json",stop),request_id)
        good["members"][rid]={"binding":_binding(rid),"clocks":clocks,"terrain":terrain,
                              "stop":None,"stop_request_id":None}
    for i,now in enumerate(_TICKS):
        states={}
        for rid in _MEMBERS:
            clocks=good["members"][rid]["clocks"]
            data={"feedback":{"odom_pose":odom[rid]},
                  "avoidance":{"operation":"GET","status_code":0,"requested":True,"actual":True},
                  "obstacle":{"zone":"braking_sweep","result":"clear"},
                  "channel":{"channel_id":_CHANNEL,"trial_id":f"SIMULATED-TRIAL-{rid}",
                             "watchdog":"observed","drive":"obstacle_intervened","speed_envelope":"measured"}}
            states[rid]={"binding":_binding(rid), **{role:_clocked_record(clocks[role],rid,role,i,now,**v)
                                                      for role,v in data.items()}}
        good["ticks"].append({"now_ns":now,"members":states})
    bad=deepcopy(good)
    for rid,(stop,request_id) in stops.items():
        bad["members"][rid].update(stop=stop,stop_request_id=request_id)
    bad["ticks"][1]["members"]["B"]["feedback"]["sample_clock"]["clock_id"] += "-wrong-boot"
    _write(directory,"fleet.good.simulated.json",good)
    _write(directory,"fleet.wrong-boot.simulated.json",bad)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory",type=Path)
    parser.add_argument("--synthetic-only", action="store_true", help="generate all geometry without a site PCD")
    args = parser.parse_args()
    make_fixture(args.new_directory, synthetic_only=args.synthetic_only)


if __name__=="__main__":
    main()
