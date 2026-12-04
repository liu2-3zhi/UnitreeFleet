"""Versioned metric grids and landmark localization for the offline navigation preview.

No robot connection, clock, motion command, or live pose cache is used here.
Landmark observations and odometry in a package describe simulated, frozen inputs.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

_MAX_PACKAGE_BYTES = 2 * 1024 * 1024
_MAX_SIDE = 256
_CELL_TYPES = frozenset(".#?!X")
_SCHEMA = "unitree.offline-navigation"


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > 96:
        raise ValueError(f"Invalid {field}")
    return value


def _integer(value, field, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"Invalid {field}")
    return value


def _number(value, field):
    if type(value) not in (int, float) or not -1_000_000 <= value <= 1_000_000:
        raise ValueError(f"Invalid {field}")
    return float(value)


def _vector(value, n, field):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"Expected {n} numbers in {field}")
    return tuple(_number(v, field) for v in value)


def _points(value, field):
    if not isinstance(value, dict) or len(value) > 128:
        raise ValueError(f"Expected up to 128 named points in {field}")
    return tuple((_text(name, field), _vector(pt, 2, field)) for name, pt in value.items())


def _dict(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"Expected object in {field}")
    return value


@dataclass(frozen=True)
class PcdSource:
    """Informational scan fingerprint + assumed horizontal floor; never open name as a path."""
    name: str
    sha256: str
    floor_z: float

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 255
                or self.name in (".", "..") or any(c in self.name for c in "/\\:")
                or not self.name.isprintable()):
            raise ValueError("source_pcd.name must be a basename")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Invalid source_pcd.sha256")
        object.__setattr__(self, "floor_z", _number(self.floor_z, "source_pcd.floor_z"))

    @classmethod
    def parse(cls, raw):
        raw = _dict(raw, "source_pcd")
        return cls(raw.get("name"), raw.get("sha256"), raw.get("floor_z"))


@dataclass(frozen=True)
class _Alignment:
    map_id: str
    revision: int
    odom_session: str
    observations: tuple

    @classmethod
    def parse(cls, raw):
        raw = _dict(raw, "alignment")
        return cls(_text(raw.get("map_id"), "alignment.map_id"),
                   _integer(raw.get("revision"), "alignment.revision", 1),
                   _text(raw.get("odom_session"), "alignment.odom_session"),
                   _points(raw.get("observations"), "alignment.observations"))


@dataclass(frozen=True)
class _VirtualRobot:
    id: str
    odom_session: str
    odom_pose: tuple | None
    alignment: _Alignment | None

    @classmethod
    def parse(cls, raw):
        raw = _dict(raw, "virtual_robots[]")
        pose, alignment = raw.get("odom_pose"), raw.get("alignment")
        return cls(_text(raw.get("id"), "robot.id"), _text(raw.get("odom_session"), "odom_session"),
                   None if pose is None else _vector(pose, 3, "odom_pose"),
                   None if alignment is None else _Alignment.parse(alignment))


def _center(points):
    n = len(points)
    x0 = sum(x for x, _ in points) / n
    y0 = sum(y for _, y in points) / n
    offsets = [(x - x0, y - y0) for x, y in points]
    xx = sum(x*x for x, _ in offsets)/n
    yy = sum(y*y for _, y in offsets)/n
    xy = sum(x*y for x, y in offsets)/n
    # Several clicks on one wall edge or on the same small object are weak
    # evidence. Demand spread in two axes, including a >= 50cm overall span.
    gap = math.hypot(xx - yy, 2 * xy)
    minor = .5 * (xx + yy - gap)
    major = .5 * (xx + yy + gap)
    return x0, y0, offsets, minor >= .05**2 and major >= .25**2


def _localize(robot, nav, landmarks):
    obs = robot.alignment
    if robot.odom_pose is None:
        return None, "no_odometry"
    if obs is None:
        return None, "no_alignment"
    if (obs.map_id, obs.revision) != (nav.map_id, nav.revision):
        return None, "map_mismatch"
    if obs.odom_session != robot.odom_session:
        return None, "session_mismatch"
    if len(obs.observations) < 3:
        return None, "too_few_landmarks"
    if any(name not in landmarks for name, _ in obs.observations):
        return None, "unknown_landmark"
    sx, sy, src, src_ok = _center([pt for _, pt in obs.observations])
    tx, ty, dst, dst_ok = _center([landmarks[name] for name, _ in obs.observations])
    if not src_ok or not dst_ok:
        return None, "degenerate_landmarks"
    # Least-squares SE(2) with a proper rotation (never allow reflection/scale).
    cross = sum(x*v-y*u for (x,y),(u,v) in zip(src,dst))
    dot = sum(x*u+y*v for (x,y),(u,v) in zip(src,dst))
    theta = math.atan2(cross, dot)
    c, s = math.cos(theta), math.sin(theta)
    if any(math.hypot(c*x - s*y - u, s*x + c*y - v) > .12 for (x,y),(u,v) in zip(src,dst)):
        return None, "inconsistent_landmarks"
    x, y, heading = robot.odom_pose
    x, y = x-sx, y-sy
    return (tx + c*x - s*y, ty + s*x + c*y, math.remainder(heading+theta, math.tau)), None


@dataclass(frozen=True)
class NavMap:
    """Grid origin is the lower-left corner, not the centre of cell (0, 0)."""
    map_id: str
    revision: int
    resolution: float
    origin: tuple
    rows: tuple
    landmarks: tuple = ()
    robots: tuple = ()
    restrictions_revision: int = 0
    source_pcd: PcdSource | None = None

    def __post_init__(self):
        _text(self.map_id, "map_id")
        _integer(self.revision, "revision", 1)
        _integer(self.restrictions_revision, "restrictions_revision")
        if self.source_pcd is not None and not isinstance(self.source_pcd, PcdSource):
            raise ValueError("source_pcd must be a PcdSource or None")
        resolution = _number(self.resolution, "resolution")
        if not .02 <= resolution <= 5.:
            raise ValueError("Resolution must be in [0.02, 5] metres")
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "origin", _vector(self.origin, 2, "origin"))
        if not isinstance(self.rows, (tuple, list)) or not 1 <= len(self.rows) <= _MAX_SIDE:
            raise ValueError("Grid height must be 1 to 256")
        if not isinstance(self.rows[0], str) or not 1 <= len(self.rows[0]) <= _MAX_SIDE:
            raise ValueError("Grid width must be 1 to 256")
        if any(not isinstance(row, str) or len(row) != len(self.rows[0]) or set(row) - _CELL_TYPES
               for row in self.rows):
            raise ValueError("Grid must be rectangular and use only .#?!X")
        object.__setattr__(self, "rows", tuple(self.rows))
        if len(set(self.robot_ids)) != len(self.robots):
            raise ValueError("Duplicate virtual robot IDs")

    @property
    def robot_ids(self):
        return tuple(robot.id for robot in self.robots)

    def poses(self):
        """Fresh calculation from this immutable map and its own odometry snapshot."""
        ref = dict(self.landmarks)
        return {r.id: p for r in self.robots if (p := _localize(r, self, ref)[0]) is not None}

    def positions(self):
        return {name: pose[:2] for name, pose in self.poses().items()}

    def localization_issues(self):
        ref = dict(self.landmarks)
        return {r.id: reason for r in self.robots if (reason := _localize(r, self, ref)[1]) is not None}

    def world_to_cell(self, x, y):
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        ox, oy = self.origin
        if not (ox <= x < ox + len(self.rows[0])*self.resolution and
                oy <= y < oy + len(self.rows)*self.resolution):
            return None
        col, row = math.floor((x-ox)/self.resolution), math.floor((y-oy)/self.resolution)
        return (col, row) if col < len(self.rows[0]) and row < len(self.rows) else None

    def cell_center(self, col, row):
        if type(col) is not int or type(row) is not int or not (
                0 <= col < len(self.rows[0]) and 0 <= row < len(self.rows)):
            raise IndexError("Cell outside map")
        return (self.origin[0] + (col+.5)*self.resolution,
                self.origin[1] + (row+.5)*self.resolution)

    def with_forbidden(self, col, row):
        self.cell_center(col, row)
        if self.rows[row][col] == "X":
            return self
        if self.rows[row][col] != ".":
            raise ValueError("Only walkable floor may receive a new exclusion")
        changed = list(self.rows)
        changed[row] = changed[row][:col] + "X" + changed[row][col+1:]
        return replace(self, rows=tuple(changed), restrictions_revision=self.restrictions_revision+1)


def _parse_map(raw):
    raw = _dict(raw, "map")
    if (raw.get("schema") != _SCHEMA or type(raw.get("version")) is not int
            or raw["version"] != 1 or raw.get("frame") != "map" or raw.get("units") != "m"):
        raise ValueError("Expected offline-navigation map v1, metric map frame")
    grid = _dict(raw.get("grid"), "grid")
    if grid.get("row_order") != "increasing_y":
        raise ValueError("Grid row 0 must have lowest map Y")
    robots = raw.get("virtual_robots", [])
    if not isinstance(robots, list) or len(robots)>32:
        raise ValueError("Expected up to 32 virtual robots")
    source = raw.get("source_pcd")
    return NavMap(raw.get("map_id"), raw.get("revision"), grid.get("resolution"), grid.get("origin"),
                  grid.get("rows"), _points(raw.get("landmarks", {}), "landmarks"),
                  tuple(_VirtualRobot.parse(r) for r in robots), raw.get("restrictions_revision", 0),
                  None if source is None else PcdSource.parse(source))


def load_map(path):
    """Read a bounded JSON file; never interpret bare PCD coordinates as walkability."""
    with Path(path).open("rb") as stream:
        data = stream.read(_MAX_PACKAGE_BYTES + 1)
    if len(data)>_MAX_PACKAGE_BYTES:
        raise ValueError("Map package exceeds 2 MiB")

    def object_pairs(pairs):
        unique = dict(pairs)
        if len(unique) != len(pairs):
            raise ValueError("Duplicate map field")
        return unique

    try:
        return _parse_map(json.loads(data.decode("utf-8"), object_pairs_hook=object_pairs))
    except RecursionError as exc:
        raise ValueError("Map nesting too deep") from exc


def demo_map():
    """The same package that can be opened by the operator or shipped by PyInstaller."""
    return load_map(Path(__file__).resolve().parent / "examples" / "offline_navigation_demo.json")


def save_map(nav, path):
    raw = {"schema": _SCHEMA, "version": 1, "frame": "map", "units": "m", "map_id": nav.map_id,
           "revision": nav.revision, "restrictions_revision": nav.restrictions_revision,
           "grid": {"origin": nav.origin, "resolution": nav.resolution, "row_order": "increasing_y",
                    "rows": nav.rows}, "landmarks": dict(nav.landmarks), "virtual_robots": []}
    if nav.source_pcd is not None:
        source = nav.source_pcd
        raw["source_pcd"] = {"name": source.name, "sha256": source.sha256, "floor_z": source.floor_z}
    for robot in nav.robots:
        obs = robot.alignment
        raw["virtual_robots"].append({
            "id": robot.id, "odom_session": robot.odom_session, "odom_pose": robot.odom_pose,
            "alignment": None if obs is None else {"map_id": obs.map_id, "revision": obs.revision,
                      "odom_session": obs.odom_session, "observations": dict(obs.observations)}})
    payload = json.dumps(raw, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    path = Path(path)
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
