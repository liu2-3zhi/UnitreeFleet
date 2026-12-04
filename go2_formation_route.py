"""Offline Go2 rigid-formation route preview, with turns. No device I/O.

Map XY in metres, yaw in radians (counterclockwise). A primitive first rotates
the formation about the stationary leader, then translates straight forward.
Member offsets and yaw differences are constant in the leader's body frame.
Returned paths/headings are synchronized pose samples, NOT a timed trajectory:
no actuation, velocity, gait, dynamic obstacles or braking model is implied.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math

from offline_navigation import (BODY_RADIUS_M, PlanResult, _Budget, _SearchLimit,
                                _Space, _MAX_ROBOTS, _number, _point)


@dataclass
class OrientedPlan(PlanResult):
    headings: dict[str, tuple[float, ...]] = field(default_factory=dict)


# Lattice has eight possible headings; direct and terminal connectors retain
# the actual continuous endpoint and heading. Finite limits can exclude a
# feasible movement and are deliberately distinguished from a wall collision.
_MAX_STATES = 4500
_MAX_ARC_STEPS = 2048
_MAX_OUTPUT_FRAMES = 20_000
_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1),
         (-1, 0), (-1, -1), (0, -1), (1, -1))
_BIN = math.pi / 4


@dataclass(frozen=True)
class _Leg:
    start: tuple
    end: tuple
    yaw: float
    turn: float  # signed; need not be the shortest turn


def _to_goal(start, yaw, end):
    if start == end:
        return _Leg(start, end, yaw, 0.0)
    bearing = math.atan2(end[1] - start[1], end[0] - start[0])
    return _Leg(start, end, yaw, math.remainder(bearing - yaw, math.tau))


class _Team:
    """Owned by one search; geometry and budgets never leak into M3."""
    def __init__(self, space, starts, names, min_distance):
        self.space = space
        self.budget = _Budget()
        self.names = names
        self.yaw0 = math.remainder(starts[names[0]][2], math.tau)
        self.start = space.local(starts[names[0]][:2])
        self.offsets = tuple(((starts[n][0]-starts[names[0]][0])/space.scale,
                              (starts[n][1]-starts[names[0]][1])/space.scale) for n in names)
        outer = max(math.hypot(x, y) for x, y in self.offsets)
        self.turn_cost = max(space.radius, outer)
        self.step = math.radians(12)
        # If XY samples are linearly interpolated by a viewer, simultaneous
        # chords shrink every pair's distance by at most cos(step/2).
        if math.isfinite(min_distance):
            self.step = min(self.step, 1.8*math.acos(min(1., 2*BODY_RADIUS_M/min_distance)))
        # Cap angular chord sagitta in grid units even for a broad formation.
        if outer > 0:
            self.step = min(self.step, 4*math.asin(min(1., math.sqrt(.025/(2*outer)))))
        self.arc_space = copy(space)  # reuses same immutable occupancy index
        self.arc_space.radius += 2*outer*math.sin(self.step/4)**2
        self.heading_offsets = {}

    def centers(self, pivot, angle):
        key = math.remainder(angle, math.tau)
        offsets = self.heading_offsets.get(key)
        if offsets is None:
            a = key - self.yaw0
            c, s = math.cos(a), math.sin(a)
            offsets = tuple((c*x-s*y, s*x+c*y) for x,y in self.offsets)
            if len(self.heading_offsets) < 512:
                self.heading_offsets[key] = offsets
        return tuple((pivot[0]+x, pivot[1]+y) for x, y in offsets)

    def parts(self, turn):
        if turn == 0:
            return 0
        if self.step <= 0 or abs(turn) > self.step*_MAX_ARC_STEPS:
            raise _SearchLimit
        return max(1, math.ceil(abs(turn)/self.step))

    def check(self, leg):
        positions = self.centers(leg.start, leg.yaw)
        count = self.parts(leg.turn)
        for j in range(1, count+1):
            new = self.centers(leg.start, leg.yaw + leg.turn*j/count)
            # Each curved center track is contained in its chord capsule with
            # this extra sagitta; endpoints alone would miss the outside member.
            for i, (a,b) in enumerate(zip(positions, new)):
                if i == 0:  # stationary leader already checked at its exact center
                    continue
                hit = self.arc_space.blocker(a, b, self.budget)
                if hit:
                    return ('turn', self.names[i], *hit)
            positions = new
        if leg.start != leg.end:
            new = self.centers(leg.end, leg.yaw + leg.turn)
            for name, a, b in zip(self.names, positions, new):
                hit = self.space.blocker(a, b, self.budget)
                if hit:
                    return ('move', name, *hit)
        return None

    def output(self, starts, legs, exact_goal):
        paths = {n: [starts[n][:2]] for n in self.names}
        headings = {n: [math.remainder(starts[n][2], math.tau)] for n in self.names}
        delta = 0.

        def append(center, rotation):
            if len(paths[self.names[0]]) >= _MAX_OUTPUT_FRAMES:
                raise _SearchLimit
            positions = self.centers(center, self.yaw0+rotation)
            for n, pt in zip(self.names, positions):
                paths[n].append(self.space.absolute(pt))
                # Keep yaw continuous across +/-pi for synchronized interpolation.
                headings[n].append(headings[n][0] + rotation)

        for leg in legs:
            count = self.parts(leg.turn)
            for i in range(1, count+1):
                append(leg.start, delta+leg.turn*i/count)
            delta += leg.turn
            if leg.start != leg.end:
                append(leg.end, delta)
        paths[self.names[0]][-1] = exact_goal
        return OrientedPlan(True, 'ok', paths={n:tuple(p) for n,p in paths.items()},
                            headings={n:tuple(h) for n,h in headings.items()},
                            targets={n:p[-1] for n,p in paths.items()})


def _search(team, goal):
    start = team.start
    direct = _to_goal(start, team.yaw0, goal)
    blocker = team.check(direct)
    if not blocker:
        return [direct], None
    if blocker[0] == 'turn' and direct.turn:
        # Turning the other way can sweep an outside member clear of a corner.
        alternate = _Leg(start, goal, team.yaw0,
                         direct.turn-math.copysign(math.tau, direct.turn))
        if not team.check(alternate):
            return [alternate], None

    # Integer translations anchored at the exact starting XY (not a snapped
    # cell center). From each state: one forward segment or +/-45 degree turn.
    # A terminal connector can have a continuous bearing.
    queue, parents, costs = [], {}, {}
    turn_cache = {}
    states_left = _MAX_STATES

    def relax(node, cost, prev, leg):
        if cost >= costs.get(node, math.inf):
            return
        costs[node], parents[node] = cost, (prev, leg)
        h = math.hypot(start[0]+node[0]-goal[0], start[1]+node[1]-goal[1])
        heappush(queue, (cost+h, cost, node))

    for k in range(8):
        angle = k*_BIN
        leg = _Leg(start, start, team.yaw0, math.remainder(angle - team.yaw0, math.tau))
        if not team.check(leg):
            relax((0,0,k), abs(leg.turn)*team.turn_cost, None, leg)
    while queue:
        _, cost, node = heappop(queue)
        if costs[node] != cost:
            continue
        states_left -= 1
        if states_left < 0:
            raise _SearchLimit
        x,y,k = node
        p = (start[0]+x, start[1]+y)
        yaw = k*_BIN
        if max(abs(p[0]-goal[0]), abs(p[1]-goal[1])) <= 1.5:
            end = _to_goal(p, yaw, goal)
            if not team.check(end):
                legs = [end]
                here = node
                while here is not None:
                    here, leg = parents[here]
                    legs.append(leg)
                return legs[::-1], None

        dx,dy = _DIRS[k]
        q = (p[0]+dx, p[1]+dy)
        nxt = x+dx,y+dy,k
        g = cost + math.hypot(dx, dy)
        if team.space.contains(q) and g < costs.get(nxt, math.inf):
            leg = _Leg(p, q, yaw, 0.)
            if not team.check(leg):
                relax(nxt, g, node, leg)
        for sign in (-1,1):
            nk = (k+sign) % 8
            nxt = (x,y,nk)
            g = cost + _BIN*team.turn_cost
            if g >= costs.get(nxt, math.inf):
                continue
            edge = (x,y,min(k,nk),max(k,nk))
            leg = _Leg(p, p, yaw, sign*_BIN)
            if edge not in turn_cache:
                turn_cache[edge] = not team.check(leg)
            if turn_cache[edge]:
                relax(nxt, g, node, leg)
    # Concrete obstruction on the direct maneuver, not proof that this is
    # the unique cause or that no continuous-world path can exist.
    return None, blocker


def plan_oriented_formation(nav, poses, leader, goal_xy):
    """Preview a rigid formation given validated map-frame localization.

    Reject touching bodies and swept contact with blocked/unknown/drop/forbidden
    cells or map boundaries. Conservative disk bodies and finite heading/XY
    lattices can reject physically possible routes. No partial paths on failure.
    """
    try:
        space = _Space(nav)
    except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
        return OrientedPlan(False, 'invalid_map')
    goal = _point(goal_xy)
    if goal is None:
        return OrientedPlan(False, 'invalid_goal')
    if not isinstance(poses, Mapping):
        return OrientedPlan(False, 'invalid_positions')
    if len(poses) > _MAX_ROBOTS:
        return OrientedPlan(False, 'too_many_robots')
    if not isinstance(leader, str) or leader not in poses:
        return OrientedPlan(False, 'missing_leader')
    starts = {}
    for n, raw in poses.items():
        try:
            if (not isinstance(n,str) or not n or isinstance(raw, (str,bytes,Mapping))
                    or len(raw) != 3 or not all(_number(v) for v in raw)):
                raise ValueError
            starts[n] = tuple(map(float, raw))
        except (TypeError, ValueError, OverflowError):
            return OrientedPlan(False, 'invalid_positions', n if isinstance(n,str) else None)
    names = (leader, *sorted(starts.keys() - {leader}))
    for n in names:
        if not space.contains(space.local(starts[n][:2])):
            return OrientedPlan(False, 'start_outside', n, cell_kind='outside')
    dest = space.local(goal)
    if not space.contains(dest):
        return OrientedPlan(False, 'goal_outside', leader, cell_kind='outside')
    min_distance = math.inf
    for i,n in enumerate(names):
        for other in names[:i]:
            distance = math.dist(starts[n][:2], starts[other][:2])
            if distance <= 2*BODY_RADIUS_M + 1e-9:
                return OrientedPlan(False, 'robot_overlap', n)
            min_distance = min(distance, min_distance)

    try:
        team = _Team(space, starts, names, min_distance)
        for n in names:
            p = space.local(starts[n][:2])
            issue = space.blocker(p, p, team.budget)
            if issue:
                return OrientedPlan(False, 'start_blocked', n, cell_kind=issue[0], cell=issue[1])
        issue = space.blocker(dest, dest, team.budget)
        if issue:
            return OrientedPlan(False, 'goal_blocked', leader, cell_kind=issue[0], cell=issue[1])
        legs, obstruction = _search(team, dest)
        if legs is None:
            _, n, kind, cell = obstruction
            return OrientedPlan(False, 'formation_no_path' if len(names)>1 else 'no_path',
                                n, cell_kind=kind, cell=cell)
        return team.output(starts, legs, goal)
    except _SearchLimit:
        return OrientedPlan(False, 'search_limit')
