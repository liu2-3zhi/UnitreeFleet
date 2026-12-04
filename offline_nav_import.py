"""Convert an ASCII XYZ PCD to a conservative single-level *offline* draft map."""
from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import replace
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lidar_mapping import PointCloudMap
from offline_nav_map import NavMap, PcdSource, save_map


def draft_from_points(points, *, map_id, floor_z, resolution=.25):
    """Classify only near-horizontal ground in the input frame (metres).

    Multiple samples of the same patch are not independent support. Require a
    floor observation in each quadrant of a cell; any contrary height takes
    priority. This draft is neither a live fall detector nor proof of clearance.
    """
    if not isinstance(resolution, Real) or isinstance(resolution, bool) or not .02 <= resolution <= 5.:
        raise ValueError("resolution must be within [0.02, 5] metres")
    if not isinstance(floor_z, Real) or isinstance(floor_z, bool) or not math.isfinite(floor_z):
        raise ValueError("floor_z must be a finite horizontal floor height in the PCD frame")
    xyz = np.asarray(points, dtype=np.float64)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not 0 < len(xyz) <= 250_000 or
            not np.isfinite(xyz).all() or np.max(np.abs(xyz)) > 1_000_000):
        raise ValueError("expected 1 to 250000 finite XYZ points within the supported map extent")

    resolution = float(resolution)
    origin = np.floor(xyz[:, :2].min(axis=0)/resolution) * resolution
    cells = (xyz[:, :2]-origin)/resolution
    indices = np.floor(cells).astype(np.int64)
    w, h = indices.max(axis=0) + 1
    if indices.min() < 0 or max(w, h) > 256:
        raise ValueError("draft grid exceeds 256 cells/side; crop the cloud or specify a larger resolution")
    ids = indices[:, 1]*w + indices[:, 0]
    dz = xyz[:, 2] - floor_z
    floor = np.abs(dz) <= .06
    subcell = cells[floor] - indices[floor]
    quadrant = (subcell[:, 0] >= .5).astype(np.uint8) + 2*(subcell[:, 1] >= .5).astype(np.uint8)
    votes = np.zeros(w*h, dtype=np.uint8)
    np.bitwise_or.at(votes, ids[floor], np.uint8(1) << quadrant)
    data = np.full(w*h, ord('?'), dtype=np.uint8)
    data[votes == 15] = ord('.')
    data[ids[dz > .06]] = ord('#')  # Includes overhangs; no attempt to infer clearance under them.
    data[ids[dz < -.06]] = ord('!')  # Possible drop; missing returns alone remain unknown.
    rows = tuple(row.tobytes().decode('ascii') for row in data.reshape(h, w))
    return NavMap(map_id, 1, resolution, tuple(float(v) for v in origin), rows)


def convert_pcd(source, output, *, map_id, floor_z, resolution=.25):
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.json':
        raise ValueError("choose a new .json file for the offline draft")
    if output.exists():
        raise FileExistsError(output)
    with source.open('rb') as stream:
        raw = stream.read(16*1024*1024+1)
    if len(raw) > 16*1024*1024 or raw.count(b'\n') > 250_128 or b'\n' not in raw:
        raise ValueError("expected an ASCII PCD up to 16 MiB / 250000 points")
    points = PointCloudMap.from_pcd(raw.decode('ascii')).snapshot()
    nav = draft_from_points(points, map_id=map_id, floor_z=floor_z, resolution=resolution)
    nav = replace(nav, source_pcd=PcdSource(source.name, hashlib.sha256(raw).hexdigest(), float(floor_z)))
    # The UI saver supports explicit overwrites; this batch converter must not
    # clobber an existing file, even if another process created it after the read.
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/'draft.json'
        save_map(nav, stage)
        payload = stage.read_bytes()
        with output.open('xb') as stream:
            stream.write(payload)
    return nav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--floor-z", required=True, type=float, help="surveyed/assumed level floor Z (m)")
    parser.add_argument("--map-id", required=True, help="identity for this map frame")
    parser.add_argument("--resolution", type=float, default=.25, help="metres/cell (default: 0.25)")
    args = parser.parse_args()
    try:
        nav = convert_pcd(args.source, args.output, map_id=args.map_id, floor_z=args.floor_z,
                          resolution=args.resolution)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"offline draft: {args.output} | {len(nav.rows[0])}x{len(nav.rows)} | "
          f"floor_z={args.floor_z:g} m | virtual_robots=0 | source_sha256={nav.source_pcd.sha256}")


if __name__ == "__main__":
    main()
