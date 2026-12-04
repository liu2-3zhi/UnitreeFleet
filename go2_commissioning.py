"""Audit local, scope-bound Go2 commissioning packets without signing or commanding.

SHA-256 and machine checks test relationships and the contents of records supplied
for review. They never authenticate a robot, measurement tool, operator, scene,
or approval. The only field outcome this tool can offer is awaiting human review.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
from math import isfinite
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from go2_commissioning_measurement import STOP_CASES, assess_measurements, validate_criteria
from go2_commissioning_scope import binding, key, requirements, validate_scope
from go2_fleet_shadow import _Artifacts
from go2_map_localization import load_map_bundle
from go2_navigation_run import map_key
from go2_replay_clock import ClockMapping, is_ns
from go2_site_replay import _decode_json, _keys, _stop_review

_SCHEMA = "unitree.go2-commissioning"
_PROTOCOL = "unitree.go2-commissioning-protocol"
_OBSERVATION = "unitree.go2-commissioning-observation"
_SCOPE = ("case", "robot_id", "channel", "direction")
_STAGES = ("SITE","M1","M2","M3","M4","M5")
_MIB = 1024*1024
_RAW_EXTENSIONS = {".json",".csv",".txt",".pcd",".png",".mp4",".mkv",".bin"}
_FIELD_KINDS = {
    "SITE-1": {"site_record"},
    "SITE-2": {"external_measurement"},
    "M1-1": {"device_log"},
    "M2-1": {"survey","external_measurement"},
    "M2-3": {"survey","external_measurement"},
    "M3-1": {"survey","external_measurement"},
    "M4-2": {"external_measurement"},
    "M5-1": {"external_measurement"},
}

_STOP_LIMITS = ("linear_stop_mps","angular_stop_radps","max_sample_gap_s","max_sample_age_s","stable_s")
_STOP_DELAY_METRIC = {"M1-2":"max_disconnect_to_stop_s","M2-2":"max_cancel_to_stop_s",
                      "M4-3":"max_intervention_to_stop_s","M5-2":"max_fault_to_stop_s"}


class _Rejected(ValueError):
    def __init__(self, reason, detail=None):
        self.reason = reason
        super().__init__(detail or reason)


def _assert(condition, reason):
    if not condition:
        raise _Rejected(reason)


def _label(value):
    return isinstance(value,str) and bool(value.strip()) and value.isprintable() and len(value)<=160


def scope_digest(scope):
    raw = json.dumps(scope,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _version(document, schema):
    _assert(document.get("schema")==schema and type(document.get("version")) is int
            and document["version"]==1, "unsupported_record_schema")


def _load_protocol(archive, ref, digest):
    raw = archive.read(ref,cap=_MIB,suffix=".json")
    file = _decode_json(raw)
    _keys(file,("schema","version","scope_sha256","criteria","stop_rules"),"commissioning protocol")
    _version(file,_PROTOCOL)
    _assert(file["scope_sha256"]==digest,"protocol_scope_mismatch")
    stop_rules = file["stop_rules"]
    _keys(stop_rules,STOP_CASES,"locked stop rules")
    for case, rule in stop_rules.items():
        _keys(rule,_STOP_LIMITS,f"locked stop rules for {case}")
        _assert(all(type(v) in (float,int) and isfinite(v)
                    and (v>=0 if name in ("linear_stop_mps","angular_stop_radps") else v>0)
                    for name,v in rule.items()),"invalid_locked_stop_rule")
    return validate_criteria(file["criteria"]),stop_rules


def _verify_map(archive, scope):
    raw = archive.read(scope["map"],cap=19*_MIB,suffix=".go2map")
    # The existing bundle parser verifies the PCD digest and map metadata
    # inside this already fingerprinted copy. It never sees a new original.
    with TemporaryDirectory(prefix="go2-commission-map-") as tmp:
        target = Path(tmp)/"replay.go2map"
        target.write_bytes(raw)
        map_ = load_map_bundle(target).nav
    _assert(list(map_key(map_))==scope["map_key"],"map_identity_mismatch")
    return map_.source_pcd.sha256


def _stop_evidence(raw, request, scope, requirement, level, criteria=None, rules=None):
    _keys(request,("id","at_ns"),"stop trial reference")
    _assert(_label(request["id"]) and is_ns(request["at_ns"]),"invalid_stop_reference")
    robot = scope["members"][requirement["robot_id"]]
    doc = _decode_json(raw)
    _assert(doc.get("schema")=="unitree.go2-stop-observations"
            and type(doc.get("version")) is int and doc["version"]==2,"raw_stop_v2_required")
    result, origin = _stop_review(doc)
    _assert(origin==("simulation" if level=="simulation" else "field"),"raw_stop_level_mismatch")
    identity = {"robot_id":requirement["robot_id"],"clock_id":robot["clock_id"],
                "session_id":f'{robot["connection_epoch"]}:{robot["odom_session"]}'}
    _assert(result["identity"]==identity,"raw_stop_binding_mismatch")
    trial = next((x for x in result["trials"] if x["request_id"]==request["id"]
                  and x["requested_at_ns"]==request["at_ns"]),None)
    _assert(trial is not None,"raw_stop_trial_mismatch")
    source = trial["evidence_source"]
    streams = doc["config"]["streams"]
    _assert(trial["measurement_result"]=="stable_in_recording" and source in streams
            and streams[source]["kind"]=="external","independent_stop_not_observed")
    case = requirement["case"]
    if rules is not None:
        cfg = doc["config"]
        values = {name:cfg.get(name,cfg["max_sample_gap_s"]) for name in _STOP_LIMITS}
        _assert(all(values[n]>=rules[n] if n=="stable_s" else values[n]<=rules[n]
                    for n in _STOP_LIMITS),"raw_stop_rules_not_met")
    start_ns = request["at_ns"]
    if case=="M1-2":
        loss = trial["loss_at_ns"]
        connection = [ev for ev in doc["events"] if ev.get("type")=="connection"
                      and all(ev.get(k)==v for k,v in identity.items())
                      and loss is not None and ev["received_ns"]<=loss]
        down_since, previous = None, None
        for ev in connection:
            if ev["connected"]:
                down_since = None
            elif previous is True:
                down_since = ev["received_ns"]
            previous = ev["connected"]
        _assert(down_since is not None and previous is False,"disconnect_event_not_observed")
        _assert(any(ev["fired"] is True and down_since<=ev["received_ns"]<=trial["confirmed_on_receipt_ns"]
                    for ev in trial["watchdog_events"]),
                "device_protection_event_missing")
        start_ns = down_since
    raw_checks = []

    def numeric(metric, value, op, unit):
        limit = criteria[case][metric]["limit"]
        raw_checks.append({"metric":metric,"value":float(value),"limit":limit,"unit":unit,
                           "comparison":op,"passed":value<=Decimal(str(limit)) if op=="max"
                                                     else value>=Decimal(str(limit))})

    if criteria is not None:
        if case in _STOP_DELAY_METRIC:
            # For obstacle/member events the exact observed trigger can
            # precede this request. This check cannot certify physical delay;
            # it can, however, detect the reviewed interval exceeding its limit.
            elapsed = Decimal(trial["confirmed_on_receipt_ns"]-start_ns)/1_000_000_000
            numeric(_STOP_DELAY_METRIC[case],elapsed,"max","s")
        if "max_stop_distance_m" in criteria[case]:
            # The chord sum from a measured request pose is only a lower
            # bound. An interpolated or absent anchor cannot verify it.
            dist = trial["residual_travel_m"]
            _assert(dist is not None and trial["distance_basis"]=="sample_at_request",
                    "raw_stop_distance_anchor_missing")
            numeric("max_stop_distance_m",Decimal(str(dist)),"max","m")
            if case=="M1-2" and start_ns!=request["at_ns"] and all(m["passed"] for m in raw_checks):
                # A shorter travel after a late request cannot certify travel
                # during the unobserved interval from the original link loss.
                raise _Rejected("raw_stop_distance_not_anchored_to_disconnect")
        if case=="M4-1":
            numeric("min_observed_settled_s",Decimal(trial["stable_window_lower_ns"])/1_000_000_000,
                    "min","s")
    row = {"request_id":request["id"],"requested_at_ns":request["at_ns"],
           "measurement_result":"stable_in_recording","stable_window_lower_ns":trial["stable_window_lower_ns"],
           "source":source,"reference_clock_id":identity["clock_id"],
           "physical_stop_verified":False,"link_loss_ns":start_ns if case=="M1-2" else trial["loss_at_ns"],
           "derived_checks":raw_checks}
    # Request labels and reference timestamps are editable metadata. Retain
    # acquisitions of the qualifying external window, indexed by native boot
    # and tick; relabeling the same raw sampling cannot prove a second trial.
    mapped = ClockMapping.from_record(doc["clock_mappings"][source],
                                      reference_clock_id=robot["clock_id"])
    native = set()
    for event in doc["events"]:
        if (event.get("type")!="observation" or event.get("source")!=source
                or any(event.get(k)!=v for k,v in identity.items())
                or event["received_ns"]>trial["confirmed_on_receipt_ns"]
                or event.get("frame_id")!=streams[source]["frame_id"]
                or event.get("sample_clock") is None):
            continue
        interval, error = mapped.project_sample(event["sample_clock"])
        if (not error and interval[1]>=trial["stable_from_ns"]
                and interval[0]<=trial["observed_interval_ns"][1]):
            stamp = event["sample_clock"]
            native.add((identity["robot_id"],stamp["clock_id"],stamp["tick_ns"]))
    _assert(bool(native),"independent_stop_capture_identity_missing")
    occurrence = (identity["robot_id"],identity["session_id"],identity["clock_id"],request["at_ns"])
    return row,occurrence,native


def _audit_single(archive, ref, req, scope, digest, protocol_digest, criteria, stop_rules, level):
    raw = archive.read(ref,cap=_MIB,suffix=".json")
    doc = _decode_json(raw)
    _keys(doc,("schema","version","evidence_level","scope_sha256","protocol_sha256",
               *_SCOPE,"binding","sample_id","source","measurements","stop_request"),
          "commissioning observation")
    _version(doc,_OBSERVATION)
    _assert(doc["evidence_level"]==level,"evidence_level_mismatch")
    _assert(doc["scope_sha256"]==digest,"observation_scope_mismatch")
    _assert(doc["protocol_sha256"]==protocol_digest,"observation_protocol_mismatch")
    _assert(key(doc)==key(req),"observation_requirement_mismatch")
    _assert(scope_digest(doc["binding"])==scope_digest(binding(scope,req)),"scope_binding_mismatch")
    _assert(_label(doc["sample_id"]),"invalid_sample_id")
    source = doc["source"]
    _keys(source,("kind","artifact"),"source capture")
    choices = ({"simulation"} if level=="simulation" else
               {"external_measurement"} if req["case"] in STOP_CASES else _FIELD_KINDS[req["case"]])
    _assert(isinstance(source["kind"],str) and source["kind"] in choices,"source_kind_mismatch")
    raw_ref = source["artifact"]
    _keys(raw_ref,("path","sha256"),"source file reference")
    ext = Path(raw_ref["path"]).suffix if isinstance(raw_ref["path"],str) else ""
    _assert(ext in _RAW_EXTENSIONS,"unsupported_raw_capture_format")
    capture = archive.read(raw_ref,cap=8*_MIB,suffix=ext)
    _assert(bool(capture.strip()),"empty_raw_capture")
    stop, stop_key, stop_samples = None, None, ()
    if req["case"] in STOP_CASES:
        stop, stop_key, stop_samples = _stop_evidence(
            capture,doc["stop_request"],scope,req,level,criteria,stop_rules[req["case"]])
    else:
        _assert(doc["stop_request"] is None,"unexpected_stop_reference")
        source_doc = None
        if ext==".json":
            source_doc = _decode_json(capture)
        else:
            # Known synthetic JSON remains synthetic even if its filename is
            # changed. An unrelated text/binary record need not be valid JSON.
            candidate = capture.removeprefix(b"\xef\xbb\xbf").lstrip()
            if candidate.startswith(b"{"):
                try:
                    source_doc = _decode_json(candidate)
                except ValueError:
                    pass
        if source_doc is not None:
            _assert(source_doc.get("schema") not in (_SCHEMA,_OBSERVATION,_PROTOCOL,
                    "unitree.go2-site-evidence-review","unitree.go2-fleet-shadow"),
                    "derived_report_not_raw_capture")
            if source_doc.get("schema")=="unitree.go2-synthetic-case-record":
                _assert(level=="simulation","synthetic_raw_used_as_field")
                _keys(source_doc,("schema","version","evidence_kind","sample_id","requirement",
                                  "synthetic_readings"),"synthetic source capture")
                _version(source_doc,"unitree.go2-synthetic-case-record")
                _assert(source_doc["evidence_kind"]=="simulation"
                        and source_doc["sample_id"]==doc["sample_id"]
                        and key(source_doc["requirement"])==key(req)
                        and scope_digest(source_doc["synthetic_readings"])==scope_digest(doc["measurements"]),
                        "synthetic_raw_measurement_mismatch")
            if level=="field_declared":
                _assert(source_doc.get("evidence_kind") not in ("simulation","mock")
                        and source_doc.get("evidence_level") not in ("simulation","mock"),
                        "synthetic_raw_used_as_field")

    measures = assess_measurements(req["case"],criteria,doc["measurements"])
    measured_pass = all(m["passed"] for m in measures)
    raw_pass = stop is None or all(m["passed"] for m in stop["derived_checks"])
    passed = measured_pass and raw_pass
    status = ("simulated_covered" if level=="simulation" else "awaiting_human_review") if passed else "recorded_failure"
    reason = None if passed else ("locked_limit_not_met" if raw_pass else "raw_stop_outside_locked_limit")
    return ({"status":status,"reason":reason,
             "sample_id":doc["sample_id"],"artifact":ref,"raw_artifact":raw_ref,
             "measurements":measures,"stop":stop},
            (doc["sample_id"],stop_key,stop_samples))


def _submissions(document, expected):
    rows = document["submissions"]
    if not isinstance(rows,list) or len(rows)>512:
        raise ValueError("Expected up to 512 commissioning submissions")
    groups = defaultdict(list)
    unmatched = []
    for index, row in enumerate(rows):
        _keys(row,(*_SCOPE,"artifact"),"commissioning submission")
        if not all(row[k] is None or _label(row[k]) for k in _SCOPE):
            raise ValueError("Invalid commissioning submission key")
        ident = key(row)
        if ident not in expected:
            unmatched.append({"index":index,**{k:row[k] for k in _SCOPE},"reason":"outside_declared_scope"})
        else:
            groups[ident].append(row["artifact"])
    return groups,unmatched


def _rollup(checks):
    states = {}
    for name in _STAGES:
        rows = [row for row in checks if row["case"].startswith(name+"-")]
        states[name] = {"required":len(rows),"counts":dict(Counter(row["status"] for row in rows)),
                        "not_applicable":not rows,"signed":False}
    return states


def _fleet_stop_group(checks):
    rows = [r for r in checks if r["case"]=="M5-2"]
    if not rows:
        return {"status":"not_applicable","members":[]}
    members = sorted(r["robot_id"] for r in rows)
    if any(r["status"] not in ("simulated_covered","awaiting_human_review") for r in rows):
        return {"status":"individual_records_incomplete","members":members}
    episodes = {(r["stop"]["reference_clock_id"],r["stop"]["request_id"],
                 r["stop"]["requested_at_ns"]) for r in rows}
    if len(episodes)!=1:
        for r in rows:
            r.update(status="rejected",reason="fleet_stop_episode_mismatch")
        return {"status":"different_declared_episodes","members":members}
    clock, request, at_ns = next(iter(episodes))
    return {"status":"shared_request_bound","members":members,"reference_clock_id":clock,
            "request_id":request,"requested_at_ns":at_ns,"physical_stop_verified":False}


def review_commissioning(doc, directory):
    """Inspect files and margins only; never turn packet flags into approval."""
    _keys(doc,("schema","version","evidence_level","scope","protocol","submissions"),"commissioning packet")
    _version(doc,_SCHEMA)
    level = doc["evidence_level"]
    _assert(level in ("simulation","field_declared"),"invalid_evidence_level")
    scope = validate_scope(doc["scope"])
    digest = scope_digest(scope)
    required = requirements(scope)
    groups,unmatched = _submissions(doc,{key(r) for r in required})
    samples,stops,raw_captures,native = (defaultdict(list) for _ in range(4))
    checks = []
    with _Artifacts(directory) as archive:
        pcd = _verify_map(archive,scope)
        criteria,stop_rules = _load_protocol(archive,doc["protocol"],digest)
        protocol_digest = doc["protocol"]["sha256"]
        for req in required:
            ident = key(req)
            options = groups.get(ident,())
            row = dict(req, service=(scope["members"][req["robot_id"]]["channels"][req["channel"]]
                                    if req["channel"] is not None else None))
            if not options:
                row.update(status="missing",reason="no_submission")
            elif len(options)!=1:
                row.update(status="rejected",reason="multiple_submissions_for_one_requirement")
            else:
                try:
                    verdict,(sample,stop_key,stop_samples) = _audit_single(
                        archive,options[0],req,scope,digest,protocol_digest,criteria,stop_rules,level)
                    row.update(verdict)
                    samples[sample].append(row)
                    raw_captures[verdict["raw_artifact"]["sha256"]].append(row)
                    if stop_key is not None:
                        stops[stop_key].append(row)
                        for capture in stop_samples:
                            native[capture].append(row)
                except (OSError,ValueError) as exc:
                    row.update(status="rejected",reason=getattr(exc,"reason","invalid_or_unreadable_artifact"),
                               detail=str(exc))
            checks.append(row)
        digests = dict(archive.checked)
    for groups, reason in ((raw_captures,"raw_capture_reused"),(samples,"sample_id_reused"),
                           (native,"stop_native_samples_reused"),(stops,"stop_trial_reused")):
        for rows in groups.values():
            if len(rows)>1:
                for row in rows:
                    row.update(status="rejected",reason=reason)
    fleet_stop = _fleet_stop_group(checks)
    counts = dict(Counter(row["status"] for row in checks))
    cleared = {"simulated_covered","awaiting_human_review"}
    return {"mode":"offline_commissioning_audit","scope_sha256":digest,"evidence_level":level,
            "scope":scope,"map_key":scope["map_key"],"map_source_sha256":pcd,
            "protocol_sha256":protocol_digest,"checks":checks,"stages":_rollup(checks),
            "artifact_sha256":digests,"out_of_scope_submissions":unmatched,"counts":counts,
            "fleet_stop_group":fleet_stop,
            "coverage_complete":not unmatched and all(row["status"] in cleared for row in checks),
            "field_result":"not_verified","protocol_pre_registration_verified":False,
            "human_signoff_verified":False,"motion_authorized":False}
