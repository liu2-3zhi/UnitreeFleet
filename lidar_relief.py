"""Additional planar registration hypotheses from co-observed LiDAR height structure.

This is a bounded proposal stage, not a pose oracle or a uniqueness test. The
input clouds and the legacy pose list are never mutated. Coordinates are metres;
poses transform source into target as (x, y, z, yaw in radians).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np


_LOG = logging.getLogger("unitree.mapping.solver")
_POINT_LIMIT = 24_000
_COARSE_CELL = 0.15
_COARSE_HALF_LIMIT = 72
_FINE_HALF = 90
_FINE_CELLS = (0.13, 0.095)
_QUERY_LIMIT = 3_500


def _rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


def _inverse(pose):
    xy = -np.asarray(pose[:2]) @ _rotation(pose[3])
    return (*xy, -pose[2], -pose[3])


def _bounded_cloud(points):
    cloud = np.asarray(points)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 40:
        return None
    if len(cloud) > _POINT_LIMIT:
        cloud = cloud[np.linspace(0, len(cloud) - 1, _POINT_LIMIT, dtype=np.intp)]
    cloud = np.asarray(cloud, dtype=np.float64)
    if not np.isfinite(cloud).all():
        return None
    # A tilted floor has a large absolute Z range but no shared relief.
    # Only discard when the vast majority AND the tails agree with one plane.
    xy = cloud[:, :2] - np.median(cloud[:, :2], axis=0)
    z = cloud[:, 2] - np.median(cloud[:, 2])
    plane = np.column_stack((xy, np.ones(len(xy))))
    coeff, _, _, _ = np.linalg.lstsq(plane, z, rcond=None)
    if np.max(np.abs(z - plane @ coeff)) < 0.035:
        return None
    return cloud


def _moments(cv2, grid_xy, z, half, fine_sigma, background_sigma, bounds):
    """Bin observations, then smooth sums / counts, never empty-cell heights."""
    side = 2 * half + 1
    # Check finite grid bounds *before* conversion to integer indices.
    limit = half if bounds == "fine" else half + 0.5
    inside = np.all(np.abs(grid_xy) < limit, axis=1)
    u, v = (np.rint(grid_xy[inside]).astype(np.intp) + half).T
    ids = side * v + u
    z = z[inside]

    def accumulate(values):
        return np.bincount(ids, weights=values, minlength=side * side).reshape(side, side).astype('f')

    def smooth(image, sigma):
        return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)

    count = accumulate(None)
    total = accumulate(z)
    weight = smooth(count, fine_sigma)
    inv = 1.0 / np.maximum(weight, 0.08)
    mean = smooth(total, fine_sigma) * inv
    background = smooth(total, background_sigma) / np.maximum(smooth(count, background_sigma), 0.08)
    spread = np.sqrt(np.maximum(0, smooth(accumulate(z * z), fine_sigma) * inv - mean**2))
    return weight, mean, mean - background, spread


def _masked_channels(cv2, cloud, rotation, half):
    xy = cloud[:, :2] @ rotation.T / _COARSE_CELL
    z = np.clip(cloud[:, 2], -0.5, 1.8)
    weight, _, relief, spread = _moments(cv2, xy, z, half, 0.9, 2.9, "coarse")
    mask = (weight > 0.60).astype('f')
    return (mask, mask * relief, mask * relief**2, mask * spread, mask * spread**2)


def _coarse_seeds(cv2, source, target):
    centers = [np.median(p[:, :2], axis=0) for p in (source, target)]
    local = [p - np.r_[center, np.quantile(p[:, 2], 0.1)]
             for p, center in zip((source, target), centers)]
    radius = max(np.quantile(np.hypot(p[:, 0], p[:, 1]), 0.98) for p in local)
    half = min(math.ceil(radius / _COARSE_CELL) + 3, _COARSE_HALF_LIMIT)
    reference = [np.pad(ch, half) for ch in _masked_channels(cv2, local[1], np.eye(2), half)]
    raw = []
    for degrees in range(-180, 180, 5):
        yaw = math.radians(degrees)
        rotation = _rotation(yaw)
        query = _masked_channels(cv2, local[0], rotation, half)

        def cross(i, j):
            return cv2.matchTemplate(reference[i], query[j], cv2.TM_CCORR)

        # Every sum/variance is over the *intersection* of valid masks at
        # this shift. A boundary between observed and unobserved space is
        # not a landmark and empty/empty agreement contributes nothing.
        overlap = np.maximum(cross(0, 0), 0)
        inv = 1.0 / np.maximum(overlap, 1)
        valid = overlap > max(32, 0.12 * min(query[0].sum(), reference[0].sum()))
        correlations = []
        for i in (1, 3):
            sx, sy = cross(0, i), cross(i, 0)
            vx = np.maximum(cross(0, i + 1) - sx * sx * inv, 0)
            vy = np.maximum(cross(i + 1, 0) - sy * sy * inv, 0)
            valid &= (vx * inv > 0.014**2) & (vy * inv > 0.014**2)
            correlations.append((cross(i, i) - sx * sy * inv) /
                                np.maximum(np.sqrt(vx * vy), 1e-5))
        support = np.sqrt(overlap / (overlap + 100))
        score = np.where(valid, (0.65 * correlations[0] + 0.35 * correlations[1]) * support, -1.0)
        rad = max(1, round(0.40 / _COARSE_CELL))
        for _ in range(3):  # <=216 raw peaks across all headings
            iy, ix = np.unravel_index(score.argmax(), score.shape)
            value = float(score[iy, ix])
            if value < 0.20:
                break
            shift = (np.array([ix, iy]) - half) * _COARSE_CELL
            xy = centers[1] + shift - rotation @ centers[0]
            raw.append((value, shift, (float(xy[0]), float(xy[1]), 0.0, yaw)))
            score[max(0, iy - rad):iy + rad + 1, max(0, ix - rad):ix + rad + 1] = -1.0

    modes = []
    for value, shift, pose in sorted(raw, key=lambda item: -item[0]):
        if any(np.linalg.norm(shift - other_shift) < 0.5
               and abs(math.remainder(pose[3] - other[3], math.tau)) <= math.radians(12)
               for _, other_shift, other in modes):
            continue
        modes.append((value, shift, pose))
        if len(modes) == 4:
            break
    return [(value, pose) for value, _, pose in modes if value >= 0.52]


@dataclass
class _Surface:
    center: np.ndarray
    cell: float
    weight: np.ndarray
    image: np.ndarray
    xy: np.ndarray
    values: np.ndarray


def _surface(cv2, cloud, cell):
    center = np.median(cloud, axis=0)
    grid = (cloud[:, :2] - center[:2]) / cell
    z = np.clip(cloud[:, 2] - center[2], -0.75, 1.75)
    weight, mean, relief, spread = _moments(cv2, grid, z, _FINE_HALF, 0.95, 3.3, "fine")
    image = np.stack((mean, relief, spread), axis=-1).astype('f')
    iy, ix = np.nonzero(weight > 0.7)
    if len(ix) > _QUERY_LIMIT:
        ids = np.linspace(0, len(ix) - 1, _QUERY_LIMIT, dtype=np.intp)
        ix, iy = ix[ids], iy[ids]
    xy = np.column_stack((ix - _FINE_HALF, iy - _FINE_HALF)) * cell + center[:2]
    return _Surface(center, cell, weight, image, xy, image[iy, ix])


def _spatial_support(xy, center):
    # Count distinct ~30 cm patches, not smoothed neighbouring pixels or
    # repeated returns. Min-axis spread rejects a single narrow line.
    patches = np.unique(np.floor((xy - center[:2]) / 0.30), axis=0) * 0.30
    if len(patches) < 6:
        return False
    eigen = np.linalg.eigvalsh(np.cov(patches, rowvar=False))
    return eigen[0] >= 0.01 and eigen[1] >= 0.04


def _correlations(a, b):
    left = a[:, 1:] - a[:, 1:].mean(axis=0)
    right = b[:, 1:] - b[:, 1:].mean(axis=0)
    return np.sum(left * right, axis=0) / np.maximum(
        np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0), 1e-6)


def _support_outside_peak(cv2, surface, xy, a, b):
    """Hold out the strongest shared structure; one similar object is not a scene."""
    local_xy = xy - surface.center[:2]
    u, v = (np.rint(local_xy / surface.cell).astype(np.intp) + _FINE_HALF).T
    energy = np.zeros_like(surface.weight)
    energy[v, u] = np.minimum(np.hypot(a[:, 1], a[:, 2]),
                              np.hypot(b[:, 1], b[:, 2])) ** 2
    concentration = cv2.GaussianBlur(energy, (0, 0), 0.4 / surface.cell,
                                     borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(concentration.argmax(), concentration.shape)
    peak = (np.array([x, y]) - _FINE_HALF) * surface.cell
    outside = np.linalg.norm(local_xy - peak, axis=1) > 0.85
    # Include cells where only one side has relief: otherwise disagreement
    # around the omitted object would be silently counted as missing data.
    return np.count_nonzero(outside) >= 20 and np.all(_correlations(a[outside], b[outside]) >= 0.30)


def _paired(cv2, source, target, pose, *, pivot=False, certify=False):
    if not len(source.xy) or not len(target.xy):
        return None
    moved = source.xy @ _rotation(pose[3]).T + pose[:2]
    uv = (moved - target.center[:2]) / target.cell + _FINE_HALF
    # Outside reference returns the constant zero mask, not an observed height.
    uv = np.clip(uv, -2, 2 * _FINE_HALF + 2).astype('f').reshape(1, -1, 2)
    valid = cv2.remap(target.weight, uv, None, cv2.INTER_LINEAR).ravel() > 0.7
    match = cv2.remap(target.image, uv, None, cv2.INTER_LINEAR).reshape(-1, 3)
    query = source.values
    valid &= ((np.maximum(query[:, 2], match[:, 2]) > 0.075) |
              (np.maximum(abs(query[:, 1]), abs(match[:, 1])) > 0.035))
    count = np.count_nonzero(valid)
    if count < 20:
        return None
    if certify and not _spatial_support(source.xy[valid], source.center):
        return None
    if pivot:
        return source.xy[valid].mean(axis=0)
    a, b = query[valid], match[valid]
    if certify and not _support_outside_peak(cv2, source, source.xy[valid], a, b):
        return None
    corr = _correlations(a, b)
    difference = b[:, 0] - a[:, 0]
    dz = np.median(difference)
    # Keep absolute odometry heights out of float32 maps.
    return corr, int(count), float(target.center[2] - source.center[2] + dz), float(np.median(abs(difference - dz)))


def _evaluate(cv2, models, pose, *, certify=False):
    scores, heights, counts = [], [], []
    for source, target in models:
        f = _paired(cv2, source, target, pose, certify=certify)
        r = _paired(cv2, target, source, _inverse(pose), certify=certify)
        if f is None or r is None:
            return 0.0, 0.0, 0
        relief, spread = np.minimum(f[0], r[0])
        count = min(f[1], r[1])
        height_mad = max(f[3], r[3])
        scores.append((0.60 * relief + 0.40 * spread) * math.exp(-height_mad / 0.22) *
                      math.sqrt(count / (count + 55.0)))
        counts.append(count)
        heights.append((f[2] - r[2]) / 2)
    return float(np.mean(scores)), float(np.median(heights)), min(counts)


def _refine(cv2, models, seed):
    pose = seed
    source, target = models[0]
    pivot = _paired(cv2, source, target, pose, pivot=True)
    if pivot is None:
        return None
    score = _evaluate(cv2, models, pose)[0]
    # Keep the yaw pivot in the overlap, not at an arbitrary frame origin.
    # <= 3 scales x 6 rounds x 6 poses per start, at most four starts.
    for step, angle in ((0.08, 2.0), (0.04, 1.0), (0.02, 0.5)):
        for _ in range(6):
            start, previous = pose, score
            for dx, dy, da in ((step, 0, 0), (-step, 0, 0), (0, step, 0),
                               (0, -step, 0), (0, 0, angle), (0, 0, -angle)):
                yaw = start[3] + math.radians(da)
                xy = start[:2] + pivot @ (_rotation(start[3]) - _rotation(yaw)).T + (dx, dy)
                trial = (float(xy[0]), float(xy[1]), 0.0, yaw)
                measured = _evaluate(cv2, models, trial)[0]
                if measured > score + 1e-6:
                    score, pose = measured, trial
            if score == previous:
                break
    score, dz, count = _evaluate(cv2, models, pose, certify=True)
    return score, (*pose[:2], dz, math.remainder(pose[3], math.tau)), count


def suggest_with_diagnostics(source, target, existing, *, allowed=None):
    """Return (preview list, diagnostics). Scores measure local agreement, not accuracy."""
    legacy = list(existing)
    evidence = {'legacy_count': len(legacy), 'proposals': [], 'added': 0}
    if not legacy:
        return legacy, evidence
    a, b = _bounded_cloud(source), _bounded_cloud(target)
    if a is None or b is None:
        return legacy, evidence

    import cv2

    seeds = _coarse_seeds(cv2, a, b)
    seeds = [(s, p) for s, p in seeds if allowed is None or allowed(p)]
    if not seeds:
        return legacy, evidence
    models = [(_surface(cv2, a, cell), _surface(cv2, b, cell)) for cell in _FINE_CELLS]
    # Compare old and new on identical data. Do not lower the legacy bar when
    # it lacks the spread required to promote a *new* candidate.
    legacy_scores = [_evaluate(cv2, models, p)[0] for p in legacy]
    required = max(0.70, max(legacy_scores) + 0.10)
    evidence.update(legacy_scores=legacy_scores, required=required)
    ranked = []
    for coarse, seed in seeds:
        fit = _refine(cv2, models, seed)
        if fit is None:
            continue
        score, pose, cells = fit
        allowed_pose = allowed is None or allowed(pose)
        evidence['proposals'].append({'coarse_score': coarse, 'local_score': score,
                                      'co_visible_cells_min': cells, 'allowed': bool(allowed_pose)})
        if allowed_pose and score >= required:
            ranked.append((score, pose))
    anchor = np.median(a[:, :2], axis=0)

    def duplicate(p, q):
        offset = (_rotation(p[3]) - _rotation(q[3])) @ anchor + np.subtract(p[:2], q[:2])
        return (np.linalg.norm(offset) <= 0.35 and
                abs(math.remainder(p[3] - q[3], math.tau)) <= math.radians(8))

    extra = []
    for _, pose in sorted(ranked, key=lambda item: -item[0]):
        if not any(duplicate(pose, other) for other in (*legacy, *extra)):
            extra.append(pose)
        if len(extra) == 2:
            break
    evidence['added'] = len(extra)
    return ([*extra, *legacy][:4] if extra else legacy), evidence


def suggest(source, target, existing, *, allowed=None):
    """Return up to four source-to-target previews, keeping the original leading mode."""
    poses, diagnostics = suggest_with_diagnostics(source, target, existing, allowed=allowed)
    _LOG.debug("height_relief_proposals %s", diagnostics)
    return poses
