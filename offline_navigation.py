"""Offline 2-D fixed-offset formation planner. No hardware interfaces or side effects.

All poses and clicked targets are in metres in one map frame. During this
preview every member translates by the same vector; turning a formation,
velocity control, moving obstacles and live terrain sensing are not modelled.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from numbers import Real

Point = tuple[float, float]
Cell = tuple[int, int]

# .39 m encloses the Go2's 0.70 x 0.31 m standing footprint at any heading.
# This is a static preview clearance, not a real-world safe stopping distance.
BODY_RADIUS_M = 0.39
_MAX_MAP_CELLS = 262_144
_MAX_ROBOTS = 16
_MAX_EXPANSIONS = 10_000
_MAX_COLLISION_WORK = 350_000
_EPS = 1e-9  # grid units; regard contact as a collision
_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0),
          (1, 1), (1, -1), (-1, -1), (-1, 1))


@dataclass
class PlanResult:
    ok: bool
    reason: str
    robot: str | None = None
    paths: dict[str, tuple[Point, ...]] = field(default_factory=dict)
    targets: dict[str, Point] = field(default_factory=dict)
    cell_kind: str | None = None
    cell: Cell | None = None


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _point(value):
    if isinstance(value, (str, bytes, Mapping)):
        return None
    try:
        if len(value) == 2 and all(_number(v) for v in value):
            return float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    return None


class _SearchLimit(Exception):
    pass


class _Budget:
    def __init__(self):
        self.expansions = _MAX_EXPANSIONS
        self.work = _MAX_COLLISION_WORK

    def spend(self, amount=1):
        self.work -= amount
        if self.work < 0:
            raise _SearchLimit


def _hits_cell(a, b, x, y, radius):
    """Exact swept circle vs closed unit square, in grid units."""
    left, right = min(a[0], b[0]), max(a[0], b[0])
    low, high = min(a[1], b[1]), max(a[1], b[1])
    dx = max(x - right, left - (x + 1), 0.)
    dy = max(y - high, low - (y + 1), 0.)
    r2 = (radius + _EPS)**2
    if dx*dx + dy*dy > r2:
        return False
    if left == right or low == high:
        return True  # An axis-aligned segment is its own AABB.

    vx, vy = b[0]-a[0], b[1]-a[1]
    # Segment-square intersection, then distance from each endpoint to the
    # square and from each square corner to the segment (includes tangency).
    tx0, tx1 = sorted(((x-a[0])/vx, (x+1-a[0])/vx))
    ty0, ty1 = sorted(((y-a[1])/vy, (y+1-a[1])/vy))
    if max(0., tx0, ty0) <= min(1., tx1, ty1):
        return True
    for px, py in (a, b):
        ex, ey = max(x-px, px-(x+1), 0.), max(y-py, py-(y+1), 0.)
        if ex*ex + ey*ey <= r2:
            return True
    denom = vx*vx + vy*vy
    for cx, cy in ((x,y), (x+1,y), (x,y+1), (x+1,y+1)):
        t = max(0., min(1., ((cx-a[0])*vx + (cy-a[1])*vy)/denom))
        ex, ey = cx-(a[0]+t*vx), cy-(a[1]+t*vy)
        if ex*ex + ey*ey <= r2:
            return True
    return False


class _Space:
    def __init__(self, grid):
        rows, resolution, origin = grid.rows, grid.resolution, _point(grid.origin)
        if (not isinstance(rows, (list, tuple)) or not rows or not rows[0]
                or len(rows)*len(rows[0]) > _MAX_MAP_CELLS
                or origin is None or not _number(resolution) or resolution <= 0):
            raise ValueError("invalid navigation grid")
        self.rows = tuple(rows)
        self.w, self.h = len(rows[0]), len(rows)
        self.origin, self.scale = origin, float(resolution)
        if any(not isinstance(row, str) or len(row) != self.w or set(row) - set(".#?!X")
               for row in rows):
            raise ValueError("invalid navigation cells")
        self.radius = BODY_RADIUS_M/self.scale
        if not math.isfinite(self.radius) or not all(math.isfinite(o + n*self.scale)
                and o + n*self.scale > o for o, n in zip(origin, (self.w, self.h))):
            raise ValueError("unrepresentable navigation extent")
        self.blocked = {i: tuple(x for x, c in enumerate(row) if c != '.')
                        for i, row in enumerate(rows) if row.count('.') != self.w}
        self.occupied_rows = tuple(self.blocked)

    def local(self, point):
        return tuple((v-o)/self.scale for v,o in zip(point, self.origin))

    def absolute(self, point):
        return tuple(o + v*self.scale for v,o in zip(point, self.origin))

    def contains(self, p):
        return 0 <= p[0] < self.w and 0 <= p[1] < self.h

    def blocker(self, a, b, budget):
        budget.spend()
        if not self.contains(a) or not self.contains(b):
            return 'outside', None
        # Give the actual clicked cell priority over incidental footprint obstructions.
        for px, py in (b, a):
            x, y = int(px), int(py)
            kind = self.rows[y][x]
            if kind != '.':
                return kind, (x, y)
        r = self.radius
        lo_x, hi_x = min(a[0], b[0])-r-_EPS, max(a[0], b[0])+r+_EPS
        lo_y, hi_y = min(a[1], b[1])-r-_EPS, max(a[1], b[1])+r+_EPS
        if lo_x <= 0 or lo_y <= 0 or hi_x >= self.w or hi_y >= self.h:
            return 'outside', None
        rows = self.occupied_rows
        start, end = bisect_left(rows, int(lo_y)), bisect_right(rows, int(hi_y))
        budget.spend(end-start)
        for k in range(start, end):
            y = rows[k]
            xs = self.blocked[y]
            left, right = bisect_left(xs, int(lo_x)), bisect_right(xs, int(hi_x))
            budget.spend(right-left)
            for i in range(left, right):
                x = xs[i]
                if _hits_cell(a, b, x, y, r):
                    return self.rows[y][x], (x, y)
        return None


def _sweep(space, formation, a, b, budget):
    for name, (dx, dy) in formation:
        collision = space.blocker((a[0]+dx, a[1]+dy), (b[0]+dx, b[1]+dy), budget)
        if collision:
            return (name, *collision)
    return None


def _route(space, formation, start, goal, budget):
    """8-connected A* plus swept connectors to the exact continuous endpoints."""
    source = (int(start[0]), int(start[1]))
    dest = (int(goal[0]), int(goal[1]))
    if max(abs(u-v) for u,v in zip(source,dest)) <= 1:
        if not _sweep(space, formation, start, goal, budget):
            return [start] if start == goal else [start, goal]
    cost, parents, seen_edges, queue = {}, {}, {}, []
    # The starting/ending cell center itself can be too close to a wall
    # even when the clicked point is valid. Consider neighbours as portals.
    for dc, dr in ((0,0), *_STEPS):
        c, r = source[0]+dc, source[1]+dr
        p = (c+.5, r+.5)
        if not space.contains(p) or _sweep(space, formation, start, p, budget):
            continue
        g = math.dist(start,p)
        cost[c,r], parents[c,r] = g, None
        heappush(queue,(g+math.dist(p,goal),g,c,r))
    while queue:
        _, g, c, r = heappop(queue)
        node = c, r
        if cost[node] != g:
            continue
        budget.expansions -= 1
        if budget.expansions < 0:
            raise _SearchLimit
        p = c+.5, r+.5
        if max(abs(c-dest[0]), abs(r-dest[1])) <= 1 and not _sweep(space, formation, p, goal, budget):
            trail = [goal]
            while node is not None:
                center = (node[0]+.5, node[1]+.5)
                if center != trail[-1]:
                    trail.append(center)
                node = parents[node]
            if start != trail[-1]:
                trail.append(start)
            return trail[::-1]
        for dc, dr in _STEPS:
            nxt = (c+dc, r+dr)
            q = (nxt[0]+.5, nxt[1]+.5)
            ng = g + math.hypot(dc,dr)
            if not space.contains(q) or ng >= cost.get(nxt, math.inf):
                continue
            edge = (node,nxt) if node < nxt else (nxt,node)
            if edge not in seen_edges:
                seen_edges[edge] = _sweep(space, formation, p, q, budget) is None
            if not seen_edges[edge]:
                continue
            cost[nxt], parents[nxt] = ng, node
            heappush(queue,(ng+math.dist(q, goal),ng,*nxt))
    return None


def plan_formation(grid, positions, leader, goal):
    """Plan in one map frame; callers must not supply tentative/local-odom positions.

    Returned waypoint lists are time-aligned in index for a rigid (non-rotating)
    translation. Failure never returns executable/partial paths. On formation
    failure, robot/cell identify a concrete obstruction on a leader-only route.
    """
    try:
        space = _Space(grid)
    except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
        return PlanResult(False, 'invalid_map')
    goal = _point(goal)
    if goal is None:
        return PlanResult(False, 'invalid_goal')
    if not isinstance(positions, Mapping):
        return PlanResult(False, 'invalid_positions')
    if len(positions) > _MAX_ROBOTS:
        return PlanResult(False, 'too_many_robots')
    if not isinstance(leader, str) or leader not in positions:
        return PlanResult(False, 'missing_leader')
    starts = {}
    for name, raw in positions.items():
        p = _point(raw)
        if not isinstance(name,str) or not name or p is None:
            return PlanResult(False, 'invalid_positions', name if isinstance(name,str) else None)
        starts[name] = p
    names = [leader] + sorted(starts.keys() - {leader})
    # Never derive formation offsets/targets from off-map inputs: even finite
    # caller-supplied coordinates can overflow when subtracted.
    for name in names:
        if not space.contains(space.local(starts[name])):
            return PlanResult(False, 'start_outside', name, cell_kind='outside')
    if not space.contains(space.local(goal)):
        return PlanResult(False, 'goal_outside', leader, cell_kind='outside')
    for i, name in enumerate(names):
        if any(math.dist(starts[name], starts[n]) <= 2*BODY_RADIUS_M for n in names[:i]):
            return PlanResult(False, 'robot_overlap', name)
    initial = starts[leader]
    targets = {n: goal if n == leader else (goal[0]+(starts[n][0]-initial[0]),
                                             goal[1]+(starts[n][1]-initial[1])) for n in names}
    for name, target in targets.items():
        if not all(map(math.isfinite, target)):
            return PlanResult(False, 'goal_outside', name, cell_kind='outside')
    offsets = [(n, ((starts[n][0]-initial[0])/space.scale,
                    (starts[n][1]-initial[1])/space.scale)) for n in names]
    budget = _Budget()
    try:
        for stage, endpoints in (('start',starts), ('goal',targets)):
            for name in names:
                p = space.local(endpoints[name])
                if not space.contains(p):
                    return PlanResult(False, stage+'_outside', name, targets=targets, cell_kind='outside')
                issue = space.blocker(p, p, budget)
                if issue:
                    return PlanResult(False, stage+'_blocked', name, targets=targets,
                                      cell_kind=issue[0], cell=issue[1])
        start, end = space.local(initial), space.local(goal)
        trail = _route(space, offsets, start, end, budget)
        if trail is None:
            solo = _route(space, offsets[:1], start, end, budget) if len(names)>1 else None
            if solo:
                for p,q in zip(solo, solo[1:]):
                    issue = _sweep(space, offsets[1:], p, q, budget)
                    if issue:
                        return PlanResult(False,'formation_no_path',issue[0],targets=targets,
                                          cell_kind=issue[1],cell=issue[2])
            return PlanResult(False, 'no_path', leader, targets=targets)
    except _SearchLimit:
        return PlanResult(False, 'search_limit', targets=targets)

    paths = {}
    for name, (dx,dy) in offsets:
        path = [space.absolute((x+dx,y+dy)) for x,y in trail]
        path[0], path[-1] = starts[name], targets[name]
        paths[name] = tuple(path)
    return PlanResult(True, 'ok', paths=paths, targets=targets)
