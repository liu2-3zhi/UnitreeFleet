"""Join two or more archived Go2 evidence streams; produce shadow intents only.

No SDK, network, transport callback, robot discovery, or command sink is imported.
Clock and channel evidence is assumed synthetic in the joint replay, not authentic
hardware attestation. The per-tick supervisor is the same NavigationRun exercised
by the virtual lab, but all sensor samples here are hydrated from immutable inputs.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory

from go2_fleet_evidence import FeedbackEvidence
from go2_fleet_terrain import TerrainArchive
from go2_formation_route import plan_oriented_formation
from go2_map_localization import load_map_bundle, replay_observations
from go2_navigation_run import NavigationRun, NavigationSample, RunLimits, map_key
from go2_replay_clock import is_ns
from go2_site_replay import _budget_ns, _decode_json, _keys, _object, _stop_review

_NS = 1_000_000_000
_MIB = 1024 * 1024
_ZERO = (0., 0., 0.)
_BIND = ("robot_id", "connection_epoch", "odom_session", "clock_id")
_TOP = ("schema", "version", "evidence_kind", "clock_id", "map", "localization", "leader",
        "goal", "channel_id", "limits", "max_team_skew_ns", "members", "ticks")
_FILENAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,159}")
_SHA = re.compile(r"[a-f0-9]{64}")


def _name(x):
    return isinstance(x, str) and bool(x.strip()) and len(x) <= 160 and x.isprintable()


def _ns(x, label):
    if not is_ns(x):
        raise ValueError(f"Expected integer nanoseconds for {label}")
    return x


def _vector(x, size, label):
    if not isinstance(x, (list, tuple)) or len(x) != size or not all(
            type(n) in (float, int) and -1e7 <= n <= 1e7 for n in x):
        raise ValueError(f"Expected {size} finite bounded numbers for {label}")
    return tuple(x)


class _Artifacts:
    """Read records only from one directory FD; hash and parse the same exact bytes."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_dir():
            raise ValueError("Expected an archive directory")
        flags = getattr(os,"O_DIRECTORY",0)
        self.root = os.open(self.path,os.O_RDONLY|flags) if os.open in os.supports_dir_fd and flags else None
        self.checked = {}
        self.total = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.root is not None:
            os.close(self.root)

    def _open(self, name):
        if self.root is not None:
            descriptor = os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.root)
            return os.fdopen(descriptor,"rb")
        # Windows does not provide openat/dir_fd. Still require a regular
        # non-link basename and verify the bytes read against the stated SHA.
        child = self.path/name
        if child.is_symlink() or not child.is_file() or child.resolve(strict=True).parent != self.path:
            raise ValueError("Expected an adjacent regular archive file")
        return child.open("rb")

    def read(self, ref, *, cap, suffix):
        _keys(ref, ("path", "sha256"), "artifact reference")
        name, digest = ref["path"], ref["sha256"]
        if not isinstance(name, str) or not _FILENAME.fullmatch(name) or not name.endswith(suffix):
            raise ValueError(f"Expected a local artifact basename ending in {suffix}")
        if not isinstance(digest, str) or not _SHA.fullmatch(digest):
            raise ValueError("Expected artifact SHA-256")
        with self._open(name) as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > cap:
                raise ValueError("Invalid size or type for archived file")
            data = file.read(min(cap, 96 * _MIB-self.total)+1)
        self.total += len(data)
        if len(data) > cap or self.total > 96 * _MIB:
            raise ValueError("Archive read budget exceeded")
        if (actual := hashlib.sha256(data).hexdigest()) != digest or self.checked.get(name, digest) != digest:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
        self.checked[name] = actual
        return data


def _map_setup(doc, archive, workspace, first_ns):
    mapping = doc["localization"]
    _keys(mapping, ("observations", "scans", "at_ns", "valid_until_ns"), "localization snapshot")
    at = _ns(mapping["at_ns"], "localization capture")
    until = _ns(mapping["valid_until_ns"], "localization expiry")
    if not at <= first_ns <= until or not 0 < until-at <= 60*_NS:
        raise ValueError("Initial localization is outside its fixed replay validity window")
    map_path = workspace/"frozen.go2map"
    map_path.write_bytes(archive.read(doc["map"], cap=19*_MIB, suffix=".go2map"))
    bundle = load_map_bundle(map_path)
    obs_path = workspace/"observations.json"
    obs_raw = archive.read(mapping["observations"], cap=2*_MIB, suffix=".json")
    job = _decode_json(obs_raw)
    scan_hashes = _object(mapping["scans"], "localization scan digests")
    rows = job.get("robots")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 16 or not all(
            isinstance(row, dict) and isinstance(row.get("scan"), str) for row in rows):
        raise ValueError("Expected a localization row and scan for each robot")
    if set(scan_hashes) != {row["scan"] for row in rows}:
        raise ValueError("Every localization scan needs a matching digest")
    scan_dir = workspace/"scans"
    scan_dir.mkdir()
    for filename, digest in scan_hashes.items():
        data = archive.read({"path":filename,"sha256":digest}, cap=12*_MIB, suffix=".pcd")
        (scan_dir/filename).write_bytes(data)
    obs_path.write_bytes(obs_raw)
    fix = replay_observations(bundle, obs_path, scan_root=scan_dir)
    return bundle.nav, fix, until


def _map_pose(transform, pose):
    tx, ty, _, angle = transform
    x, y, _, yaw = pose
    c, s = math.cos(angle), math.sin(angle)
    return tx+c*x-s*y, ty+s*x+c*y, math.remainder(yaw+angle, math.tau)


def _separation_ns(a, b):
    return max(a[1]-b[0], b[1]-a[0])


def _moving_during_record(rows, first_ns, last_ns, limits):
    linear, angular = limits["linear_stop_mps"], limits["angular_stop_radps"]
    conflicts = set()
    previous = None
    for row in rows:
        lo, hi = row["motion_bounds"]
        vx, vy, wz = row["measured"]
        if lo <= last_ns and hi >= first_ns and (math.hypot(vx,vy)>linear or abs(wz)>angular):
            conflicts.add(row["id"])
        if previous:
            a, b = previous["pose_bounds"], row["pose_bounds"]
            if a[0] <= last_ns and b[1] >= first_ns:
                first, last = previous["pose"], row["pose"]
                elapsed = (b[1]-a[0])/_NS  # largest possible duration; enough to contradict even then
                if (math.dist(first[:2],last[:2]) > linear*elapsed or
                        abs(math.remainder(last[2]-first[2],math.tau)) > angular*elapsed):
                    conflicts.update((previous["id"],row["id"]))
        previous = row
    return sorted(conflicts)


def _stop_summary(stop, request_id, halted_at, last_tick, feedback):
    result = {"physical_stop": "unconfirmed", "measurement_result": "unconfirmed",
              "request_id": request_id, "reason": "no_matching_stop_record"}
    if halted_at is None:
        result["reason"] = "run_did_not_request_stop"
        return result
    if stop is None:
        return result
    for row in stop["trials"]:
        if row["request_id"] == request_id and row["requested_at_ns"] == halted_at:
            result["reason"] = "stop_measurement_not_confirmed"
            if (row["measurement_result"] == "stable_in_recording"
                    and halted_at <= row["confirmed_on_receipt_ns"] <= last_tick):
                conflicts = _moving_during_record(feedback,row["stable_from_ns"],
                                                  row["observed_interval_ns"][1],stop["limits"])
                if conflicts:
                    result.update(reason="contradicted_by_fleet_feedback",
                                  conflicting_feedback_ids=conflicts)
                else:
                    result.update(measurement_result="stable_in_recording",
                                  confirmed_on_receipt_ns=row["confirmed_on_receipt_ns"],
                                  reason="simulated_record_only")
            return result
    return result


def _load_members(doc, archive, fix_rows):
    members = _object(doc["members"], "fleet members")
    if not 2 <= len(members) <= 16 or set(fix_rows) != set(members):
        raise ValueError("The planned fleet must match the localization snapshot")
    built, clock_registry = {}, {}

    def register(mappings):
        # A boot name identifies one clock mapping across the ENTIRE bundle,
        # including independent files and other members. Do not let an alias
        # with shifted anchors restamp a genuinely stale observation.
        for clock in mappings.values():
            source = clock["source_clock_id"]
            if clock_registry.setdefault(source,clock) != clock:
                raise ValueError(f"Conflicting clock mappings across evidence for {source}")

    for name in sorted(members):
        member = members[name]
        _keys(member, ("binding", "clocks", "terrain", "stop", "stop_request_id"), "fleet member")
        binding = member["binding"]
        _keys(binding, _BIND, "fleet binding")
        if (not _name(name) or binding["robot_id"] != name or binding["clock_id"] != doc["clock_id"]
                or type(binding["connection_epoch"]) is not int or binding["connection_epoch"] < 0
                or not _name(binding["odom_session"])):
            raise ValueError("Invalid fleet identity, epoch or reference clock")
        row = fix_rows[name]
        if (type(row["connection_epoch"]) is not int or row["connection_epoch"] != binding["connection_epoch"]
                or row["odom_session"] != binding["odom_session"] or row["status"] != "confirmed"
                or row["pose_status"] != "available"):
            raise ValueError(f"No confirmed map fix for the bound fleet member: {name}")
        terrain_doc = _decode_json(archive.read(member["terrain"],cap=16*_MIB,suffix=".json"))
        terrain = TerrainArchive(terrain_doc)
        register(terrain_doc["clock_mappings"])
        if (any(terrain.binding.get(k) != v for k,v in binding.items())
                or type(terrain.binding.get("connection_epoch")) is not int):
            raise ValueError(f"Terrain binding mismatch for {name}")
        codec = FeedbackEvidence(binding, member["clocks"], doc["channel_id"])
        register(member["clocks"])

        stop, request = None, member["stop_request_id"]
        if member["stop"] is not None:
            if not _name(request):
                raise ValueError("A stop artifact requires a trace request ID")
            stop_doc = _decode_json(archive.read(member["stop"],cap=4*_MIB,suffix=".json"))
            if (stop_doc.get("schema") != "unitree.go2-stop-observations"
                    or type(stop_doc.get("version")) is not int or stop_doc["version"] != 2):
                raise ValueError("Fleet stop evidence must be raw-clock v2")
            stop, kind = _stop_review(stop_doc)
            register(stop_doc["clock_mappings"])
            if (kind != "simulation" or stop["identity"] != {
                "robot_id": name, "clock_id": binding["clock_id"],
                "session_id": f'{binding["connection_epoch"]}:{binding["odom_session"]}',
            }):
                raise ValueError(f"Stop evidence binding mismatch for {name}")
        elif request is not None:
            raise ValueError("A stop request ID requires an archived stop record")
        built[name] = (binding, row, terrain, codec, stop, request)
    return built


def _tick_inputs(raw_tick, members, base, limit, expires, key, sessions,
                 feedback_stamps, seen_records, history):
    now = raw_tick["now_ns"]
    inputs, findings, bounds = {}, {}, {}
    for name, (binding, fix, terrain, codec, _, _) in members.items():
        raw = raw_tick["members"][name]
        fb = codec.at(raw, now, max_age_ns=_budget_ns(limit.max_age), base_ns=base)
        soil = terrain.at(now, base_ns=base)
        report = findings[name] = {"session": sessions[name], "records": fb.records,
                                  "ground_bounds_ns": soil.intervals, "reason": None,
                                  "map_pose": None}
        reason = fb.reason
        if reason is None:
            for role, ref in fb.records.items():
                key_id = name, role, ref["id"]
                previous = seen_records.setdefault(key_id,raw[role])
                if previous != raw[role]:
                    reason = "evidence_id_reused_for_different_record"
                    break
        if reason is None and now > expires:
            reason = "map_fix_expired"
        if reason is None:
            if fb.stamp_bounds[0] <= feedback_stamps.get(name, -1):
                reason = "feedback_not_advanced"
            else:
                feedback_stamps[name] = fb.stamp_bounds[1]
        if reason is None:
            reason = soil.reason
        if reason is None:
            combined_time = (fb.stamp_bounds, *soil.intervals.values())
            if max(i[1] for i in combined_time)-min(i[0] for i in combined_time) > _budget_ns(
                    terrain.calibration.max_sync_skew_s):
                reason = "pose_and_ground_unsynchronized"
        if reason:
            report["reason"] = reason
            continue

        conversion = soil.conversion
        # This ephemeral private copy is seen only by the same supervisor that
        # evaluates synthetic samples in NavigationLab. It cannot escape this
        # replay as a transport sample; the raw source remains non-live.
        frame = replace(conversion.frame, session_id=sessions[name], live_verified=True)
        motion_bounds = soil.intervals["motion"]
        earliest = min(fb.stamp_bounds[0], motion_bounds[0])
        latest = max(fb.stamp_bounds[1], motion_bounds[1])
        if now-earliest > _budget_ns(limit.max_age):
            report["reason"] = "stale_pose_or_twist"
            continue
        if fb.obstacle_clear is True and fb.records.get("obstacle"):
            obstacle_time = fb.records["obstacle"].get("bounds_ns")
            if obstacle_time is None or _separation_ns((earliest,latest), obstacle_time) > _budget_ns(
                    terrain.calibration.max_sync_skew_s):
                report["reason"] = "obstacle_and_pose_unsynchronized"
                continue
        bounds[name] = (earliest, latest)
        report["pose_twist_bounds_ns"] = bounds[name]
        pose = _map_pose(fix["map_from_odom"], fb.pose)
        # This is measured telemetry in map coordinates, not planned XY or an
        # integrated intent. After a stop it can be present while intents are zero.
        report["map_pose"] = pose
        history[name].append({"id":fb.records["feedback"]["id"],"pose_bounds":fb.stamp_bounds,
                              "motion_bounds":motion_bounds,"pose":pose,
                              "measured":conversion.motion.measured})
        inputs[name] = NavigationSample(
            sessions[name], key, (earliest-base)/_NS, pose,
            conversion.motion.measured, True, True, fb.avoidance, fb.obstacle_clear,
            frame, terrain.calibration, fb.speed_envelope_verified, fb.drive_channel_verified,
            fb.watchdog_verified, binding["connection_epoch"], stamp_bounds_ns=(earliest,latest),
        )
    return inputs, findings, bounds


def review_fleet(doc, base_path):
    """Review a fleet manifest, preserving the original dict-only API."""
    report, _ = review_fleet_with_map(doc, base_path)
    return report


def review_fleet_with_map(doc, base_path, *, dispatch_lab=False):
    """Return (review, immutable navigation grid) from one verified input read."""
    _keys(doc, _TOP, "fleet shadow document")
    if doc["evidence_kind"] != "simulation" or not _name(doc["clock_id"]) or not _name(doc["channel_id"]):
        raise ValueError("Fleet shadow requires explicitly simulated records and named clock/channel")
    try:
        limit = RunLimits(**_object(doc["limits"], "run limits"))
    except TypeError as exc:
        raise ValueError("Invalid run limit fields") from exc
    if not all(type(v) in (int, float) and 0 < v <= 10 for v in vars(limit).values()):
        raise ValueError("Invalid replay run limits")
    skew = _ns(doc["max_team_skew_ns"], "maximum team skew")
    if not 0 < skew <= _budget_ns(limit.max_age):
        raise ValueError("Team skew must be positive and no greater than feedback age")
    raw_members = _object(doc["members"], "fleet members")
    ticks = doc["ticks"]
    if not isinstance(ticks, list) or not 2 <= len(ticks) <= 512:
        raise ValueError("Expected 2 to 512 fleet replay ticks")
    prev = -1
    for t in ticks:
        _keys(t, ("now_ns", "members"), "replay tick")
        now = _ns(t["now_ns"], "replay tick")
        if now <= prev:
            raise ValueError("Expected strictly increasing fleet replay ticks")
        _keys(t["members"], raw_members, "fleet tick members")
        prev = now

    with _Artifacts(base_path) as archive, TemporaryDirectory(prefix="go2-fleet-shadow-") as workspace:
        nav, fix, expires = _map_setup(doc, archive, Path(workspace), ticks[0]["now_ns"])
        members = _load_members(doc, archive, {r["id"]:r for r in fix["robots"]})
        artifacts = dict(archive.checked)
    leader = doc["leader"]
    if not isinstance(leader,str) or leader not in members:
        raise ValueError("Unknown fleet leader")
    poses = {}
    for name, (_, row, *_rest) in members.items():
        x,y,_,yaw = _vector(row["map_pose"],4,"starting map pose")
        poses[name] = x,y,yaw
    route = plan_oriented_formation(nav, poses, leader, _vector(doc["goal"],2,"leader goal"))
    if not route.ok:
        raise ValueError(f"Offline route rejected: {route.reason}")
    sessions = {name:f'{name}/{b["connection_epoch"]}/{b["odom_session"]}'
                for name,(b,*_rest) in members.items()}
    key = map_key(nav)
    run = NavigationRun(nav,route,leader,sessions,initial_yaws={n:p[2] for n,p in poses.items()},limits=limit)
    lab = None
    if dispatch_lab:
        # This opt-in rehearsal never shares an authority or transport with
        # the app. Desktop loading and the ordinary CLI never enter this branch.
        from go2_navigation_dispatch_lab import NavigationDispatchLab, RecordedMotionTransport
        simulated = RecordedMotionTransport({name:(sessions[name], binding["connection_epoch"])
                                             for name,(binding,*_rest) in members.items()})
        lab = NavigationDispatchLab(run, simulated)

    # Private rebased times preserve nanosecond ordering even for a long-running
    # recorder. The 10 s guard permits age checks on pre-start observations.
    base = max(0, ticks[0]["now_ns"]-10*_NS)
    log, halted_at, owner, last_stamps, seen_records = [], None, None, {}, {}
    history = {n:[] for n in members}
    try:
        for idx,t in enumerate(ticks):
            now = t["now_ns"]
            feedback, findings, bounds = _tick_inputs(t,members,base,limit,expires,key,sessions,last_stamps,
                                                      seen_records,history)
            elapsed = (now-base)/_NS
            fault = next(((name,r["reason"]) for name,r in findings.items() if r["reason"]), None)
            team_span = max((b[1] for b in bounds.values()),default=now)-min(
                (b[0] for b in bounds.values()),default=now)
            if not fault and team_span > skew:
                fault = (None, "team_observations_unsynchronized")
                # An incoherent group cannot be used to accumulate virtual settle.
                feedback = {}
            if halted_at is not None:
                # A frame already possibly acquired before the stop request cannot
                # mark the start of the post-request stationary window.
                feedback = {name:sample for name,sample in feedback.items()
                            if bounds[name][0] >= halted_at}
            if fault and run.phase in ("planned","running"):
                owner, reason = fault
                step = lab.cancel(reason,at_ns=now) if lab else run.stop(run.token,reason)
            elif idx == 0:
                step = (lab.confirm(elapsed,feedback,key,at_ns=now) if lab else
                        run.confirm(run.token,elapsed,feedback,key))
            else:
                step = (lab.tick(elapsed,feedback,key,at_ns=now) if lab else
                        run.tick(run.token,elapsed,feedback,key))
            if step.phase=="stop_requested" and halted_at is None:
                halted_at = now
                if owner is None:
                    owner = step.robot
            log.append({"now_ns":now,"phase":step.phase,"reason":step.reason,"robot":owner or step.robot,
                        "waypoint":step.waypoint,"team_capture_span_ns":team_span,
                        "shadow_intents":{name:step.twists.get(name,_ZERO) for name in members},
                        "observations":findings})
    finally:
        if lab:
            lab.close(at_ns=ticks[-1]["now_ns"])
    report = {"map_key":key,"map_source_sha256":fix["source_sha256"],"leader":leader,
            "start_poses":poses,"targets":route.targets,"paths":route.paths,"headings":route.headings,
            "ticks":log,"halted_at_ns":halted_at,
            "physical_stop":"unconfirmed","transport_calls":0,"artifact_sha256":artifacts,
            "stop_evidence":{n:_stop_summary(stop, request, halted_at, ticks[-1]["now_ns"],history[n])
                             for n,(*_rest,stop,request) in members.items()}}
    if lab:
        report["dispatch_lab"] = lab.report()
    return report, nav
