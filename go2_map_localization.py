"""Portable Go2 map evidence and session-scoped map←odom fixes. No transport or motion."""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from lidar_mapping import PointCloudMap, estimate_planar_candidates, refine_planar_alignment, transform_points
from offline_nav_map import NavMap, load_map, save_map

_MIB = 1024 * 1024
_LIMITS = {"manifest.json": 4096, "map.json": 2 * _MIB, "source.pcd": 16 * _MIB}
_SCHEMA = "unitree.go2-map-bundle"
_MAX_POINTS = 250_000


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _manifest(map_json, pcd):
    return {"schema": _SCHEMA, "version": 1, "map_sha256": _sha(map_json), "pcd_sha256": _sha(pcd)}


def _xyz(raw):
    if (not isinstance(raw, bytes) or len(raw) > _LIMITS["source.pcd"] or b'\n' not in raw
            or raw.count(b'\n') > _MAX_POINTS + 128):
        raise ValueError("Invalid ASCII PCD size or encoding")
    points = PointCloudMap.from_pcd(raw.decode("ascii")).snapshot()
    if not 1 <= len(points) <= _MAX_POINTS:
        raise ValueError("Expected 1 to 250000 PCD points")
    return points


@dataclass(frozen=True, eq=False)
class MapBundle:
    nav: NavMap
    pcd_bytes: bytes
    points: np.ndarray = field(init=False, repr=False)
    geometry: str = field(init=False)

    def __post_init__(self):
        nav, raw = self.nav, self.pcd_bytes
        if not isinstance(nav, NavMap) or nav.source_pcd is None:
            raise ValueError("Map must have source_pcd provenance from the PCD import")
        if not isinstance(raw,bytes) or len(raw)>_LIMITS["source.pcd"] or _sha(raw)!=nav.source_pcd.sha256:
            raise ValueError("Invalid PCD size or source SHA-256")
        points = _xyz(raw)
        # Back storage by immutable bytes (setflags(write=True) must not undo this).
        object.__setattr__(self, "points", np.frombuffer(points.tobytes(), points.dtype).reshape(points.shape))
        # Restrictions and virtual test devices do not change the map coordinate system.
        # Include geometry even if an external editor forgot to bump its revision.
        desc = [nav.map_id, nav.revision, nav.resolution, nav.origin, nav.source_pcd.sha256,
                nav.source_pcd.floor_z, [row.replace("X", ".") for row in nav.rows], sorted(nav.landmarks)]
        object.__setattr__(self, "geometry", _sha(json.dumps(desc, allow_nan=False).encode()))


def save_map_bundle(nav: NavMap, pcd_path_or_bytes, output_path, *, overwrite=True):
    """Save the original PCD bytes and existing metric NavMap atomically as a .go2map ZIP."""
    target = Path(output_path)
    if target.suffix.lower() == ".pcd":
        raise ValueError("Cannot replace a PCD with a map bundle")
    if isinstance(pcd_path_or_bytes,bytes):
        raw = pcd_path_or_bytes
    else:
        source = Path(pcd_path_or_bytes)
        if source.resolve() == target.resolve():
            raise ValueError("Cannot replace the original PCD")
        with source.open("rb") as stream:
            raw = stream.read(_LIMITS["source.pcd"] + 1)
    MapBundle(nav, raw)  # Verify SHA, finite XYZ, and import bounds before writing anything.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "map.json"
        save_map(nav, path)
        load_map(path)  # Reject invalid hand-constructed NavMaps at the write boundary, too.
        data = path.read_bytes()
    manifest = json.dumps(_manifest(data, raw), separators=(",", ":")).encode()
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in (("manifest.json", manifest), ("map.json", data), ("source.pcd", raw)):
                archive.writestr(name, payload)
        if overwrite:
            os.replace(tmp,target)
        else:
            os.link(tmp,target)  # Exclusively create final name; never clobber a racing writer.
    finally:
        tmp.unlink(missing_ok=True)
    return target


def load_map_bundle(path) -> MapBundle:
    """Only three fixed files; no extraction, network fetch, pickle, or member-specified paths."""
    with Path(path).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > 19 * _MIB:
            raise ValueError("Map bundle exceeds 19 MiB")
        try:
            with zipfile.ZipFile(stream) as archive:
                members = archive.infolist()
                if len(members) != 3 or {m.filename for m in members} != set(_LIMITS):
                    raise ValueError("Missing, duplicate, or unexpected map bundle members")
                files = {}
                for m in members:
                    mode = stat.S_IFMT(m.external_attr >> 16)
                    if (mode not in (0, stat.S_IFREG) or m.flag_bits & 1
                            or m.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                            or m.file_size > _LIMITS[m.filename]):
                        raise ValueError("Unsupported or oversized map bundle member")
                    with archive.open(m) as part:
                        files[m.filename] = part.read(_LIMITS[m.filename]+1)
                    if len(files[m.filename]) != m.file_size:
                        raise ValueError("Invalid map bundle member length")
        except (zipfile.BadZipFile, EOFError) as exc:
            raise ValueError("Invalid map bundle ZIP") from exc
    def unique_object(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate manifest field")
        return values

    try:
        manifest = json.loads(files["manifest.json"].decode("utf-8"), object_pairs_hook=unique_object)
    except RecursionError as exc:
        raise ValueError("Map bundle manifest nesting too deep") from exc
    if (not isinstance(manifest, dict) or type(manifest.get("version")) is not int
            or manifest != _manifest(files["map.json"], files["source.pcd"])):
        raise ValueError("Invalid map bundle version or checksum")
    with TemporaryDirectory() as directory:
        data = Path(directory)/"map.json"
        data.write_bytes(files["map.json"])
        nav = load_map(data)
    return MapBundle(nav, files["source.pcd"])


@dataclass(frozen=True, eq=False)
class LocalizationKey:
    robot_id: str
    connection_epoch: str | int
    odom_session: str
    map_id: str
    revision: int
    geometry: str


@dataclass(frozen=True)
class LocalizationResult:
    status: str
    reason: str
    candidates: tuple = ()
    transform: tuple | None = None
    observed_at: float | None = None


@dataclass(frozen=True)
class RelativePoseResult:
    """Member pose in the reference dog's current body axes, not map axes."""
    reference_id: str
    robot_id: str
    pose: tuple | None
    reason: str
    frame: str = "reference_body"
    linear_unit: str = "m"
    yaw_unit: str = "rad"


def _finite_pose(values):
    p = np.asarray(values, dtype=np.float64)
    if p.shape != (4,) or not np.isfinite(p).all():
        raise ValueError("Expected finite (x,y,z,yaw)")
    return tuple(map(float,p))


def _points_array(points):
    a = np.asarray(points, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not 0 < len(a) <= _MAX_POINTS or not np.isfinite(a).all():
        raise ValueError("Expected 1 to 250000 finite XYZ points")
    return a


def _supports_landmarks(marks, cloud):
    return bool(len(cloud)) and all(
        np.any(np.einsum("ij,ij->i", cloud-p, cloud-p) <= .15**2) for p in marks)


def _landmarks(pairs, source, target):
    if pairs is None:
        return None
    a,b = map(_points_array, pairs)
    if not (len(a) == len(b) and 1 <= len(a) <= 32):
        raise ValueError("Expected up to 32 equally sized pairs of landmarks")
    # Coordinates must be observed/measured on these clouds, not arbitrary coordinates
    # manufactured by transforming points through a candidate pose.
    for marks, cloud in ((a,source),(b,target)):
        if not _supports_landmarks(marks,cloud):
            raise ValueError("Landmark is not supported by a return on its cloud")
    return a,b


def _independent(fit, check):
    if check is None:
        return False
    for i in (0,1):
        xy = check[i][:,:2]
        if fit is not None:
            used = fit[i][:,:2]
            if np.min(np.linalg.norm(xy[:,None,:]-used[None,:,:],axis=2)) < .25:
                return False
            xy = np.vstack((used,xy))
        if len(xy) < 3:
            return False
        spread = np.linalg.eigvalsh(np.cov(xy.T, bias=True))
        if spread[0] < .01 or spread[1] < .0625:
            return False
    return True


def _seed(a,b):
    if len(a) < 2 or any(np.max(np.linalg.norm(x[:,:2] - x[0,:2],axis=1)) < .25 for x in (a,b)):
        raise ValueError("Need at least two separated fit landmarks")
    sa,tb = a[:,:2].mean(axis=0), b[:,:2].mean(axis=0)
    x,y = a[:,:2]-sa, b[:,:2]-tb
    angle = math.atan2(np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0]), np.sum(x*y))
    c,s = math.cos(angle), math.sin(angle)
    dx,dy = tb - sa @ np.array([[c,s],[-s,c]])
    return (dx,dy,np.median(b[:,2]-a[:,2]),angle)


def _spread_in_plane(points):
    if len(points) < 3:
        return False
    values = np.linalg.eigvalsh(np.cov(points[:,:2].T, bias=True))
    return values[0] >= .01 and values[1] >= .0625


def _agrees(pose, pairs):
    return np.max(np.linalg.norm(transform_points(pairs[0], pose) - pairs[1], axis=1)) <= .12


class MapLocalizer:
    """Keep per-robot map←odom fixes in memory. Never treat a displayed guess as a fix.

    Scans and the body pose must already be expressed in the device's *registered*
    odom frame; epoch/session identifiers and monotonic observation times come
    from the caller's actual observation lifecycle, not a saved map file.
    """
    def __init__(self, bundle, *, max_age_s=.75, max_fix_age_s=60., max_pair_skew_s=.20,
                 clock=time.monotonic):
        if not isinstance(bundle, MapBundle):
            raise ValueError("Expected a verified map bundle")
        if not all(math.isfinite(v) and v>0 for v in (max_age_s,max_fix_age_s,max_pair_skew_s)):
            raise ValueError("Freshness limits must be positive")
        self._lock = threading.RLock()
        self._bundle, self._clock = bundle,clock
        self._max_age, self._max_fix_age = max_age_s,max_fix_age_s
        self._max_pair_skew = max_pair_skew_s
        self._keys, self._records, self._requests = {},{}, {}
        self._accepted_scans = {}  # robot -> (acquisition time, optional same-scan retry digest)

    def bind(self, robot_id, connection_epoch, odom_session):
        fields = (robot_id, odom_session)
        if (not all(isinstance(s,str) and s.strip() and len(s)<=128 for s in fields)
                or type(connection_epoch) not in (int,str) or (type(connection_epoch) is int and connection_epoch<0)
                or (isinstance(connection_epoch,str) and not connection_epoch.strip())):
            raise ValueError("Invalid robot, connection epoch or odometry session")
        with self._lock:
            old = self._keys.get(robot_id)
            if old is not None and (old.connection_epoch,old.odom_session) == (connection_epoch,odom_session):
                return old
            self.disconnect(robot_id)
            nav = self._bundle.nav
            key = LocalizationKey(robot_id,connection_epoch,odom_session,nav.map_id,nav.revision,self._bundle.geometry)
            self._keys[robot_id] = key
            return key

    def disconnect(self, robot_id):
        with self._lock:
            self._keys.pop(robot_id,None)
            self._records.pop(robot_id,None)
            self._requests.pop(robot_id,None)
            self._accepted_scans.pop(robot_id,None)

    def replace_map(self, bundle):
        if not isinstance(bundle, MapBundle):
            raise ValueError("Expected a verified map bundle")
        with self._lock:
            if bundle.geometry != self._bundle.geometry:
                self._keys.clear()
                self._records.clear()
                self._requests.clear()
                self._accepted_scans.clear()
            self._bundle = bundle

    def _fresh(self, stamp, limit):
        return type(stamp) in (int,float) and math.isfinite(stamp) and 0 <= self._clock() - stamp <= limit

    def status(self, key):
        with self._lock:
            if self._keys.get(key.robot_id) is not key:
                return LocalizationResult("invalid","session_or_map_changed")
            result = self._records.get(key.robot_id,LocalizationResult("unlocalized","no_fix"))
            if result.transform is not None and not self._fresh(result.observed_at,self._max_fix_age):
                return LocalizationResult("stale","fix_expired")
            return result

    def localize(self, key, scan, *, observed_at, landmark_pairs=None, check_pairs=None, prior=None):
        """Propose by strict matching or marker-based refinement; check held-out observations.

        Two separated fitting pairs can seed refinement; a third independent,
        non-collinear check is then required. An automatic candidate/old prior
        needs >=3 spread-out check pairs. Without those it stays review-only.
        Only a completed, unresolved observation may be retried at the same
        acquisition time with annotations on the identical XYZ snapshot.
        """
        source = None
        with self._lock:
            if self._keys.get(key.robot_id) is not key:
                return LocalizationResult("invalid","session_or_map_changed")
            if not self._fresh(observed_at, self._max_age):
                stale = LocalizationResult("stale", "scan_expired")
                # A late scan cannot revoke a confirmed fix or overwrite an
                # in-flight newer solve. Preserve its diagnostic if it is all we have.
                self._records.setdefault(key.robot_id, stale)
                return stale
            accepted = self._accepted_scans.get(key.robot_id)
            if accepted is not None:
                stamp, retry_digest = accepted
                if observed_at < stamp:
                    return LocalizationResult("stale", "out_of_order_scan")
                if observed_at == stamp:
                    if retry_digest is None or (landmark_pairs is None and check_pairs is None):
                        return LocalizationResult("stale", "duplicate_scan")
                    source = _points_array(scan).copy(order="C")
                    if _sha(source) != retry_digest:
                        return LocalizationResult("stale", "duplicate_scan")
            # Reserve immediately, before releasing the lock for geometry:
            # a delayed call must not cancel a newer acquisition in progress.
            self._accepted_scans[key.robot_id] = (observed_at, None)
            token = object()
            self._requests[key.robot_id] = token
            self._records[key.robot_id] = LocalizationResult("unlocalized","no_current_fix")
            bundle = self._bundle
        if source is None:
            source = _points_array(scan).copy(order="C")
        digest = _sha(source)
        try:
            result = self._fit_snapshot(source, bundle.points, observed_at, landmark_pairs, check_pairs, prior)
        except Exception:
            # Invalid annotations can be corrected on the same snapshot, but
            # never restore an older fix or reopen a superseded request.
            with self._lock:
                if self._requests.get(key.robot_id) is token:
                    self._accepted_scans[key.robot_id] = (observed_at, digest)
            raise
        with self._lock:
            if self._keys.get(key.robot_id) is not key or self._requests.get(key.robot_id) is not token:
                return LocalizationResult("invalid","session_or_map_changed")
            if not self._fresh(observed_at,self._max_fix_age):
                result = LocalizationResult("stale","fix_expired")
            self._records[key.robot_id] = result
            if result.status in ("unlocalized", "review"):
                self._accepted_scans[key.robot_id] = (observed_at, digest)
            return result

    @staticmethod
    def _fit_snapshot(source, target, observed_at, landmark_pairs, check_pairs, prior):
        fit, check = _landmarks(landmark_pairs,source,target), _landmarks(check_pairs,source,target)
        independent = _independent(fit,check)
        if independent:
            # Withhold both the labelled pairs AND surrounding surface returns from fitting.
            def without_checks(points, checks):
                keep = np.ones(len(points),dtype=bool)
                for pt in checks:
                    keep &= np.einsum("ij,ij->i", points-pt, points-pt) > .17**2
                return points[keep]
            fitting_source = without_checks(source, check[0])
            fitting_target = without_checks(target, check[1])
            # Separation of label coordinates alone is insufficient: two
            # labels can each be supported by the SAME raw return. Recheck
            # fit support with the held-out raw neighborhoods removed.
            if fit is not None and not (_supports_landmarks(fit[0],fitting_source)
                                         and _supports_landmarks(fit[1],fitting_target)):
                independent = False
            else:
                source, target = fitting_source, fitting_target
        method = "held_out_landmarks"
        if fit is not None:
            seed = _finite_pose(_seed(*fit))
            p = refine_planar_alignment(source,target,seed,landmark_pairs=fit)
            # A surveyed landmark solution is a separate constraint system:
            # do not depend on normals along a featureless floor/wall. Demand
            # at least three non-collinear fitting pairs, matching observed
            # returns on each side, and a separate held-out point. Never do
            # this for a prior, a cloud-only singleton or two unverified clicks.
            if (p is None and independent and all(_spread_in_plane(x) for x in fit)
                    and _agrees(seed, fit) and _agrees(seed, check)):
                p, method = seed, "surveyed_and_held_out_landmarks"
            guesses = [] if p is None else [_finite_pose(p)]
        else:
            guesses = [_finite_pose(p) for p in estimate_planar_candidates(source,target)]
            if prior is not None:
                p = refine_planar_alignment(source,target,_finite_pose(prior))
                if p is not None and not any(np.linalg.norm(np.asarray(p[:3])-q[:3]) <= .02
                                           and abs(math.remainder(p[3]-q[3],math.tau)) <= math.radians(1)
                                           for q in guesses):
                    guesses.append(_finite_pose(p))
        verified = []
        if independent:
            verified = [p for p in guesses if _agrees(p,check) and (fit is None or _agrees(p,fit))]
        if not guesses:
            result = LocalizationResult("unlocalized","no_geometric_match")
        elif len(verified)==1:
            result = LocalizationResult("confirmed",method,tuple(guesses),verified[0],observed_at)
        else:
            reason = "no_independent_check" if not independent else "ambiguous_or_inconsistent"
            result = LocalizationResult("review",reason,tuple(guesses))
        return result

    def pose_in_map(self, key, odom_pose_xyz_yaw, *, observed_at):
        with self._lock:
            return self._map_pose(key, odom_pose_xyz_yaw, observed_at)[0]

    def _map_pose(self, key, odom_pose, stamp):
        result = self.status(key)
        if result.transform is None:
            return None, result.reason
        if odom_pose is None:
            return None, "no_odometry"
        if not self._fresh(stamp,self._max_age):
            return None, "odometry_expired"
        xyz = _finite_pose(odom_pose)
        p = result.transform
        x,y,z = transform_points([xyz[:3]],p)[0]
        return (float(x),float(y),float(z),math.remainder(xyz[3]+p[3],math.tau)), "available"

    def relative_pose(self, reference_key, reference_odom_xyz_yaw, key, odom_xyz_yaw,
                      *, reference_observed_at, observed_at):
        """Return T_reference_body⁻¹ · T_member_body from aligned, fresh odometry.

        The parent map layer and both connection/session bindings are checked
        under one lock. Lack of evidence produces a reason, never a zero pose.
        """
        ids = reference_key.robot_id, key.robot_id
        with self._lock:
            ref, why = self._map_pose(reference_key, reference_odom_xyz_yaw, reference_observed_at)
            if ref is None:
                return RelativePoseResult(*ids, None, "reference:"+why)
            cur, why = self._map_pose(key, odom_xyz_yaw, observed_at)
            if cur is None:
                return RelativePoseResult(*ids, None, "member:"+why)
            if abs(reference_observed_at-observed_at) > self._max_pair_skew:
                return RelativePoseResult(*ids, None, "odometry_time_skew")
            dx, dy = cur[0]-ref[0], cur[1]-ref[1]
            c, s = math.cos(ref[3]), math.sin(ref[3])
            pose = (c*dx+s*dy, -s*dx+c*dy, cur[2]-ref[2], math.remainder(cur[3]-ref[3], math.tau))
            return RelativePoseResult(*ids, pose, "available")


def _job(path):
    """Explicitly opened job file lives OUTSIDE the portable map bundle."""
    with Path(path).open("rb") as stream:
        raw = stream.read(512*1024+1)
    if len(raw)>512*1024:
        raise ValueError("Observation file exceeds 512 KiB")

    def no_duplicates(pairs):
        obj = dict(pairs)
        if len(obj)!=len(pairs):
            raise ValueError("Duplicate observation field")
        return obj

    try:
        doc = json.loads(raw.decode("utf-8"),object_pairs_hook=no_duplicates)
    except RecursionError as exc:
        raise ValueError("Observation file nesting too deep") from exc
    if (not isinstance(doc,dict) or doc.get("schema") != "unitree.go2-map-observations"
            or type(doc.get("version")) is not int or doc["version"]!=1
            or type(doc.get("revision")) is not int or not isinstance(doc.get("robots"),list)
            or not 1<=len(doc["robots"])<=32
            or set(doc)!={"schema","version","map_id","revision","robots"}):
        raise ValueError("Expected unitree.go2-map-observations v1 and 1–32 robot records")
    return doc


def replay_observations(bundle, observation_file, *, scan_root=None, reference=None):
    """Process a frozen, simulated instant. The results never authorize a live robot."""
    doc = _job(observation_file)
    nav = bundle.nav
    if (doc.get("map_id"),doc["revision"])!=(nav.map_id,nav.revision):
        raise ValueError("Map ID or geometry revision mismatch")
    scope = Path(scan_root or Path(observation_file).resolve().parent).resolve(strict=True)
    if not scope.is_dir():
        raise ValueError("Expected a directory for --scan-root")
    loc = MapLocalizer(bundle,clock=lambda:0.)
    samples,report = {},[]
    for item in doc["robots"]:
        if not isinstance(item,dict) or item.get("frame")!="odom":
            raise ValueError("Every scan must already be registered in its robot's odom frame")
        allowed = {"id","connection_epoch","odom_session","scan","frame","odom_pose",
                   "landmark_pairs","check_pairs","prior","scan_age_s","odom_age_s"}
        if set(item)-allowed:
            raise ValueError("Unknown robot observation field")
        key = loc.bind(item.get("id"),item.get("connection_epoch"),item.get("odom_session"))
        if key.robot_id in samples:
            raise ValueError("Duplicate robot id in observation snapshot")
        rel = item.get("scan")
        if (not isinstance(rel,str) or not rel or "\\" in rel or ":" in rel
                or Path(rel).is_absolute() or ".." in Path(rel).parts):
            raise ValueError("Scan must be a relative PCD path below --scan-root")
        file = (scope/rel).resolve(strict=True)
        if not file.is_relative_to(scope) or file.suffix.lower()!=".pcd" or not file.is_file():
            raise ValueError("Scan must be a PCD file below --scan-root")
        with file.open("rb") as stream:
            points = _xyz(stream.read(_LIMITS["source.pcd"]+1))

        def pairs(field):
            pair = item.get(field)
            if pair is None:
                return None
            if not isinstance(pair,dict) or set(pair)!={"odom","map"}:
                raise ValueError(f"Expected {{odom:[XYZ...], map:[XYZ...]}} for {field}")
            return pair['odom'],pair['map']

        def age(field):
            value = item.get(field,0.)
            if type(value) not in (float,int) or not math.isfinite(value) or value<0:
                raise ValueError(f"Invalid non-negative {field}")
            return float(value)

        odom_age = age('odom_age_s')
        prior = None if item.get('prior') is None else _finite_pose(item['prior'])
        fix = loc.localize(key,points,observed_at=-age('scan_age_s'),landmark_pairs=pairs('landmark_pairs'),
                           check_pairs=pairs('check_pairs'),prior=prior)
        odom = None if item.get('odom_pose') is None else _finite_pose(item["odom_pose"])
        samples[key.robot_id] = (key, odom, -odom_age)
        pose = loc.pose_in_map(key,odom,observed_at=-odom_age)
        pose_status = ("available" if pose is not None else "no_odometry" if item.get("odom_pose") is None
                       else "unconfirmed_alignment" if fix.transform is None else "odometry_expired")
        report.append({'id':key.robot_id,'connection_epoch':key.connection_epoch,'odom_session':key.odom_session,
                       'status':fix.status,'reason':fix.reason,'candidates':fix.candidates,
                       'map_from_odom':fix.transform,'map_pose':pose,'pose_status':pose_status})
    result = {'schema':'unitree.go2-map-localization-report','version':1,'mode':'offline_replay',
            'motion_authorized':False,'map_id':nav.map_id,'revision':nav.revision,
            'source_sha256':nav.source_pcd.sha256,'robots':report}
    if reference is not None:
        if reference not in samples:
            raise ValueError("Reference robot is not in the observation snapshot")
        ref, ref_odom, ref_time = samples[reference]
        relative_rows = []
        for rid,(member,odom,stamp) in samples.items():
            pair = loc.relative_pose(ref, ref_odom, member, odom,
                                     reference_observed_at=ref_time, observed_at=stamp)
            relative_rows.append({'id':rid, 'relative_pose':pair.pose, 'reason':pair.reason})
        result['relative'] = {'reference_id':reference, 'frame':'reference_body', 'linear_unit':'m',
                              'yaw_unit':'rad', 'axes':['forward','left','up','counterclockwise'],
                              'robots':relative_rows}
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    pack = commands.add_parser('pack',help='pack a versioned navigation JSON and its original PCD')
    pack.add_argument('map_json',type=Path)
    pack.add_argument('source_pcd',type=Path)
    pack.add_argument('output',type=Path)
    replay = commands.add_parser('localize',help='map-localize a frozen observation snapshot; no motion')
    replay.add_argument('bundle',type=Path)
    replay.add_argument('observations',type=Path)
    replay.add_argument('--scan-root',type=Path,help='base for relative PCD names (default: job directory)')
    replay.add_argument('--reference',help='also report each member in this robot’s body axes')
    args=parser.parse_args(argv)
    try:
        if args.mode=='pack':
            if args.output.resolve()==args.map_json.resolve() or args.output.suffix.lower()!='.go2map':
                raise ValueError("Choose a .go2map output distinct from both inputs")
            nav=load_map(args.map_json)
            save_map_bundle(nav,args.source_pcd,args.output,overwrite=False)
            print(json.dumps({'bundle':str(args.output),'map_id':nav.map_id,'revision':nav.revision,
                              'source_sha256':nav.source_pcd.sha256}))
        else:
            print(json.dumps(replay_observations(load_map_bundle(args.bundle),args.observations,
                                                 scan_root=args.scan_root,reference=args.reference),
                             ensure_ascii=False,allow_nan=False))
    except (ValueError,TypeError,OSError) as exc:
        parser.exit(2,f'{parser.prog}: {exc}\n')


if __name__=='__main__':
    main()
