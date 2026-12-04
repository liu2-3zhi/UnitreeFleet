"""Feedback supervisory state machine. Produces intents; contains NO SDK or transport.

Offline evidence can exercise the entire state machine but cannot qualify a physical
platform. A deployed adapter would need site-specific measurements and independently
validated localization, clocks, sensing, watchdog and command-channel protection.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from uuid import uuid4

from go2_terrain_safety import BodyGroundFrame, MotionSample, TerrainCalibration, TerrainState, assess_terrain
from offline_navigation import BODY_RADIUS_M, _Budget, _SearchLimit, _Space


def map_key(nav):
    return nav.map_id, nav.revision, nav.restrictions_revision


@dataclass(frozen=True)
class RunLimits:
    max_speed: float
    max_turn: float
    position_tol: float
    yaw_tol: float
    still_speed: float
    still_turn: float
    dwell: float
    max_age: float
    max_tick_gap: float
    lag_slow: float
    lag_wait: float


@dataclass(frozen=True)
class NavigationSample:
    session: str  # robot, connection and odometry epoch
    map_key: tuple
    stamp: float  # verified monotonic timestamp of pose AND measured twist
    pose: tuple
    measured: tuple
    localized: bool
    connected: bool
    avoidance: object  # per-session fresh switch state from adapter
    obstacle_clear: bool | None
    frame: BodyGroundFrame | None
    calibration: TerrainCalibration | None
    speed_envelope_verified: bool = False
    drive_channel_verified: bool = False
    watchdog_verified: bool = False
    connection_epoch: int | None = None  # measured transport identity, not the switch request's epoch
    # Optional earliest/latest acquisition of the paired pose AND measured
    # twist; absolute integer ns in one verified reference boot for all members.
    # The adapter must prove the clock mapping/freshness. Never mix modes.
    stamp_bounds_ns: tuple[int, int] | None = None


@dataclass(frozen=True)
class NavigationStep:
    phase: str
    reason: str
    robot: str | None
    twists: dict
    waypoint: int
    total: int


def _number(v):
    try:
        return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
    except OverflowError:
        return False


def _vector(v,n):
    return isinstance(v,(tuple,list)) and len(v)==n and all(_number(x) for x in v)


def _angle(a,b):
    return math.remainder(a-b, math.tau)


def _braking_map_blocker(space, pose, bounds):
    """Intersect the conservative body-frame stopping rectangle with forbidden map cells."""
    x0,y0,x1,y1 = bounds
    ox,oy,yaw = pose
    c,s = math.cos(yaw),math.sin(yaw)
    a,b = (x1-x0)/(2*space.scale),(y1-y0)/(2*space.scale)
    u,v = (x0+x1)/2,(y0+y1)/2
    x,y = space.local((ox+c*u-s*v, oy+s*u+c*v))
    cx,sy = abs(c),abs(s)
    dx,dy = a*cx+b*sy, a*sy+b*cx
    eps = 1.e-9  # closed occupied cells: brushing a border is not clearance
    if x-dx<=eps or y-dy<=eps or x+dx>=space.w-eps or y+dy>=space.h-eps:
        return 'outside'
    row_min,row_max = math.floor(y-dy-eps),math.floor(y+dy+eps)
    col_min,col_max = math.floor(x-dx-eps),math.floor(x+dx+eps)
    rows = space.occupied_rows
    h = (cx+sy)/2
    for ri in range(bisect_left(rows,row_min),bisect_right(rows,row_max)):
        row = rows[ri]
        cols = space.blocked[row]
        for i in range(bisect_left(cols,col_min),bisect_right(cols,col_max)):
            col = cols[i]
            qx,qy = col+.5-x,row+.5-y
            # Map X and Y overlap by the loops above. Project onto the two
            # remaining rectangle axes before calling a rotated contact.
            if abs(qx*c+qy*s)<=a+h+eps and abs(-qx*s+qy*c)<=b+h+eps:
                return space.rows[row][col]
    return None


_ZERO = (0., 0., 0.)


class NavigationRun:
    """One operator-confirmed task, one immutable map/session binding; never auto resumes."""

    def __init__(self, nav, route, leader, sessions, *, initial_yaws, limits):
        if (not isinstance(limits, RunLimits) or not all(_number(x) and x>0 for x in vars(limits).values())
                or limits.lag_wait <= limits.lag_slow):
            raise ValueError("explicit finite tracking, latency and arrival limits required")
        if (not route.ok or not sessions or leader not in sessions or set(sessions)!=set(route.paths)
                or set(initial_yaws)!=set(sessions) or len(sessions)>16
                or not all(isinstance(s,str) and s for s in sessions.values())
                or len(set(sessions.values()))!=len(sessions) or not all(map(_number,initial_yaws.values()))):
            raise ValueError("one session-bound start for every planned member is required")
        self.token = uuid4().hex
        self.key, self.leader, self.sessions = map_key(nav), leader, dict(sessions)
        self.paths = {r:tuple(tuple(p) for p in path) for r,path in route.paths.items()}
        self.total = len(self.paths[leader])
        if not 1<=self.total<=100_000 or any(len(path)!=self.total or not all(_vector(p,2) for p in path)
                                             for path in self.paths.values()):
            raise ValueError("invalid synchronized paths")
        supplied = getattr(route,'headings',None)
        self.yaws = ({r:tuple([initial_yaws[r]] * self.total) for r in sessions} if supplied is None
                     else {r:tuple(values) for r,values in supplied.items()})
        if (set(self.yaws)!=set(sessions) or any(len(v)!=self.total or not all(map(_number,v))
                                                for v in self.yaws.values())):
            raise ValueError("invalid synchronized headings")
        self.limits = limits
        self._space = _Space(nav)
        self.phase, self.reason, self.robot = 'planned', 'needs_confirmation', None
        self.index = 0
        self._last_tick = self._still_since = None
        self._last_frames = {}
        self._tracking_previous = {}  # last complete, movement-eligible cohort
        self._connection_epochs = {}
        self._bounded_clock = None  # bound once per run, never downgrade to point stamps
        self._upper_seen_ns = {}
        self._settle_previous = self._settle_on_target = None
        self._max_gap_ns = int((Decimal(str(limits.max_tick_gap))*1_000_000_000)
                               .to_integral_value(rounding=ROUND_FLOOR))
        self._dwell_ns = int((Decimal(str(limits.dwell))*1_000_000_000)
                             .to_integral_value(rounding=ROUND_CEILING))

    def _result(self, twists=None):
        return NavigationStep(self.phase, self.reason, self.robot, twists or {}, self.index, self.total)

    def _zeros(self):
        return {r:_ZERO for r in self.sessions}

    def _halt(self, reason, robot=None):
        self.phase, self.reason, self.robot = 'stop_requested', reason, robot
        self._reset_dwell()
        return self._result(self._zeros())

    def stop(self, token, reason='cancelled'):
        if token!=self.token or self.phase in ('arrived','stopped'):
            return self._result()
        if self.phase=='stop_requested' and self.reason!='goal_reached_stop_requested':
            return self._result(self._zeros())  # preserve the first cause
        return self._halt(reason)

    def confirm(self, token, now, samples, current_map_key):
        if token!=self.token or self.phase!='planned':
            return self._result()
        self._notice_bounded_input(samples)
        for r in self.sessions:
            reason=self._sample_error(r,samples.get(r),now)
            if reason: return self._halt(reason,r)
            if not self._at(r,samples[r].pose,0):
                return self._halt('start_changed',r)
            epoch = samples[r].connection_epoch
            if type(epoch) is not int or epoch < 0:
                return self._halt('session_epoch_unverified',r)
            self._connection_epochs[r] = epoch
        self.phase='running'
        return self.tick(token,now,samples,current_map_key)

    def _sample_error(self, r, sample, now):
        if not isinstance(sample,NavigationSample) or sample.connected is not True: return 'disconnected'
        if sample.session!=self.sessions[r]: return 'session_changed'
        if r in self._connection_epochs and (type(sample.connection_epoch) is not int or
                                             sample.connection_epoch != self._connection_epochs[r]):
            return 'session_changed'
        if sample.map_key!=self.key: return 'map_changed'
        if sample.localized is not True: return 'localization_unconfirmed'
        if not _vector(sample.pose,3) or not _vector(sample.measured,3): return 'invalid_feedback'
        bounds = sample.stamp_bounds_ns
        if bounds is not None and not (type(bounds) is tuple and len(bounds) == 2
                and all(type(v) is int for v in bounds) and 0 <= bounds[0] <= bounds[1] < (1<<63)):
            return 'invalid_clock_bounds'
        if (not _number(now) or not _number(sample.stamp) or sample.stamp < 0
                or not 0<=now-sample.stamp<=self.limits.max_age
                or sample.stamp < self._last_frames.get(r, -math.inf)): return 'stale_feedback'
        return None

    def _at(self,r,pose,index):
        return (math.dist(pose[:2],self.paths[r][index]) <= self.limits.position_tol
                and abs(_angle(pose[2],self.yaws[r][index])) <= self.limits.yaw_tol)

    def _notice_bounded_input(self, samples):
        # Even an incomplete/mixed first cohort must not let subsequent scalar
        # timestamps silently stand in for its raw-clock evidence.
        if self._bounded_clock is None and any(isinstance(s, NavigationSample) and
                s.stamp_bounds_ns is not None for s in (samples.get(n) for n in self.sessions)):
            self._bounded_clock = True

    def _same_time_mode(self, samples):
        modes = {samples[name].stamp_bounds_ns is not None for name in self.sessions}
        if len(modes) != 1:
            return False
        mode = modes.pop()
        if self._bounded_clock is None:
            self._bounded_clock = mode
        return mode == self._bounded_clock

    def _advance_intervals(self, samples):
        """A distinct acquisition, not just a later receipt or a narrowed old interval."""
        ambiguous = None
        for name in self.sessions:
            lo, hi = samples[name].stamp_bounds_ns
            prev = self._upper_seen_ns.get(name, -1)
            if lo <= prev and ambiguous is None:
                ambiguous = name
            self._upper_seen_ns[name] = max(prev, hi)
        return ambiguous

    def _tracking_pose_error(self, name, obs):
        previous = self._tracking_previous.get(name)
        if previous is None:
            return None
        prev_lo, pose, cal = previous
        # Last tick's calibration qualified for tracking. A reconfigured sensor
        # or speed model is not evidence that the prior body could travel farther.
        if obs.calibration != cal:
            return 'tracking_calibration_changed'
        if self._bounded_clock:
            # Reject only displacements impossible even over the longest feasible
            # interval between acquisitions; never substitute the receipt time.
            gap = obs.stamp_bounds_ns[1] - prev_lo
            if gap > self._max_gap_ns:
                return 'tracking_feedback_gap'
            dt = gap / 1_000_000_000
        else:
            dt = obs.stamp - prev_lo
            if dt > self.limits.max_tick_gap:
                return 'tracking_feedback_gap'
            if not dt and tuple(obs.pose) != pose:
                return 'localization_jump'
        # Both endpoints can carry error. Use the existing spatial margin and
        # software angle tolerance, not commanded speeds or arbitrary Go2 specs.
        if (math.dist(obs.pose[:2],pose[:2]) > cal.max_speed_mps*dt + 2*cal.position_margin_m
                or abs(_angle(obs.pose[2],pose[2])) > cal.max_yaw_rate_radps*dt + 2*self.limits.yaw_tol):
            return 'localization_jump'
        return None

    def _reset_dwell(self):
        self._still_since = self._settle_previous = self._settle_on_target = None

    def _settle(self, samples, now, current_map_key):
        # A dead or replaced connection cannot establish that the old body stopped.
        self._notice_bounded_input(samples)
        if (any(self._sample_error(r,samples.get(r),now) for r in self.sessions)
                or not self._same_time_mode(samples)):
            self._reset_dwell()
            return self._result(self._zeros())
        if self._last_tick is None or not 0 <= now-self._last_tick <= self.limits.max_tick_gap:
            self._reset_dwell()
        self._last_tick = now
        if self._bounded_clock and self._advance_intervals(samples) is not None:
            self._reset_dwell()
            return self._result(self._zeros())

        # Preserve bounded timestamps as integers; the scalar mode is for a
        # single known clock. Freeze pose tuples so a reused input cannot alter
        # the previous observation after it has been accepted.
        previous = self._settle_previous
        current = {}
        repeated = False
        for name in self.sessions:
            o = samples[name]
            if not self._bounded_clock and self._last_frames.get(name) == o.stamp:
                repeated = True
            self._last_frames[name] = o.stamp
            lo, hi = o.stamp_bounds_ns if self._bounded_clock else (o.stamp, o.stamp)
            current[name] = (lo, hi, tuple(o.pose))
        if any(math.hypot(*samples[r].measured[:2]) > self.limits.still_speed
               or abs(samples[r].measured[2]) > self.limits.still_turn for r in self.sessions):
            self._reset_dwell()
            return self._result(self._zeros())

        # A stationary stop outside the goal can still become 'stopped', but an
        # arrival needs a *whole* stationary window inside the goal on this map.
        on_target = (self.reason == 'goal_reached_stop_requested' and current_map_key == self.key
                     and all(self._at(r,samples[r].pose,-1) for r in self.sessions))
        if repeated:
            # A literal replay of the same scalar cohort cannot advance time.
            # Partial reuse or a changed position at one stamp contradicts a
            # coherent new cohort; the next fresh one starts a new window.
            if current != previous or on_target != self._settle_on_target:
                self._reset_dwell()
            return self._result(self._zeros())

        if previous is not None:
            for name, (lo, hi, pose) in current.items():
                prev_lo, prev_hi, prev_pose = previous[name]
                # Longest possible gap must be covered; shortest possible time
                # must accommodate the displacement at the allowed still speed.
                if self._bounded_clock:
                    gap_too_long = hi-prev_lo > self._max_gap_ns
                    dt = (lo-prev_hi) / 1_000_000_000
                else:
                    gap_too_long = hi-prev_lo > self.limits.max_tick_gap
                    dt = lo-prev_hi
                if (on_target != self._settle_on_target or gap_too_long
                        or math.dist(pose[:2],prev_pose[:2]) > dt*self.limits.still_speed
                        or abs(_angle(pose[2],prev_pose[2])) > dt*self.limits.still_turn):
                    self._reset_dwell()
                    break
        self._settle_previous, self._settle_on_target = current, on_target
        if self._still_since is None:
            self._still_since = max(hi for _, hi, _ in current.values())
        duration = min(lo for lo, _, _ in current.values()) - self._still_since
        if duration >= (self._dwell_ns if self._bounded_clock else self.limits.dwell):
            if on_target: self.phase,self.reason='arrived','measured_arrival'
            else:
                if self.reason=='goal_reached_stop_requested': self.reason='arrival_not_verified'
                self.phase='stopped'
            return self._result()
        return self._result(self._zeros())

    def tick(self, token, now, samples, current_map_key):
        if token!=self.token or self.phase in ('planned','arrived','stopped'):
            return self._result()  # stale callbacks cannot even stop a new owner
        if self.phase=='stop_requested':
            return self._settle(samples,now,current_map_key)
        if not _number(now) or (self._last_tick is not None and
                                not 0<=now-self._last_tick<=self.limits.max_tick_gap):
            return self._halt('control_tick_stale')
        self._last_tick=now
        if current_map_key!=self.key: return self._halt('map_changed')
        for r in self.sessions:
            sample=samples.get(r)
            reason=self._sample_error(r,sample,now)
            if reason:return self._halt(reason,r)
            self._last_frames[r]=sample.stamp
            av=sample.avoidance
            if (getattr(av,'status',None)!='verified' or getattr(av,'actual',None) is not True
                    or getattr(av,'requested',None) is not True):
                return self._halt('avoidance_not_verified',r)
            read_at = getattr(av, 'read_at', None)
            if (type(sample.connection_epoch) is not int or sample.connection_epoch < 0 or
                    type(getattr(av,'connection_epoch',None)) is not int or
                    av.connection_epoch != sample.connection_epoch or not _number(read_at)
                    or read_at < 0 or not 0 <= now-read_at <= self.limits.max_age):
                return self._halt('avoidance_stale_or_wrong_session',r)
            if sample.obstacle_clear is not True:return self._halt('obstacle_or_unknown',r)
            if sample.watchdog_verified is not True:return self._halt('watchdog_unverified',r)
            if sample.drive_channel_verified is not True:return self._halt('channel_unverified',r)
        if not self._same_time_mode(samples):
            return self._halt('mixed_feedback_clock')
        if self._bounded_clock:
            ambiguous = self._advance_intervals(samples)
            if ambiguous is not None:
                return self._halt('feedback_not_advanced', ambiguous)
        # Check before advancing a waypoint, including a jump straight to the goal.
        for name in self.sessions:
            if (reason := self._tracking_pose_error(name, samples[name])):
                return self._halt(reason, name)
        if all(self._at(r,samples[r].pose,self.index) for r in self.sessions):
            if self.index+1==self.total:return self._halt('goal_reached_stop_requested')
            self.index+=1
        limits=self.limits
        twists={}
        lead=samples[self.leader].pose
        pace=1.
        for r in self.sessions:
            # Compare actual body separations in the LEADER frame, not raw odometry.
            dx=self.paths[r][0][0]-self.paths[self.leader][0][0]
            dy=self.paths[r][0][1]-self.paths[self.leader][0][1]
            theta=lead[2]-self.yaws[self.leader][0]
            x=lead[0]+math.cos(theta)*dx-math.sin(theta)*dy
            y=lead[1]+math.sin(theta)*dx+math.cos(theta)*dy
            err=math.dist(samples[r].pose[:2],(x,y))
            pace=min(pace,max(0.,(limits.lag_wait-err)/(limits.lag_wait-limits.lag_slow)))
        previous=[]
        for r in self.sessions:
            ox,oy,yaw=samples[r].pose;x,y=self.paths[r][self.index]
            # Recheck feedback-to-waypoint, including cross-track drift into a blocked cell.
            try: block=self._space.blocker(self._space.local((ox,oy)),self._space.local((x,y)),_Budget())
            except _SearchLimit:return self._halt('map_check_budget',r)
            if block:return self._halt('map_obstruction:'+block[0],r)
            for name in previous:
                if math.dist((ox,oy),samples[name].pose[:2])<=2*BODY_RADIUS_M:
                    return self._halt('body_separation',r)
            previous.append(r)
            dx,dy=x-ox,y-oy;distance=math.hypot(dx,dy)
            scale=min(1.5,limits.max_speed/max(distance,1.e-9)) if distance>limits.position_tol else 0.
            vx=(math.cos(yaw)*dx+math.sin(yaw)*dy)*scale
            vy=(-math.sin(yaw)*dx+math.cos(yaw)*dy)*scale
            da=_angle(self.yaws[r][self.index],yaw)
            w=0. if abs(da)<=limits.yaw_tol else max(-limits.max_turn,min(limits.max_turn,2.*da))
            speed_scale=pace if r==self.leader else 1.
            twists[r]=vx*speed_scale,vy*speed_scale,w*speed_scale
        # Evaluate every member before releasing ANY intent.
        stopping_radii = {}
        for r,v in twists.items():
            o=samples[r]
            motion=MotionSample(o.session,o.stamp,o.measured,v,envelope_verified=o.speed_envelope_verified)
            terrain=assess_terrain(o.frame,motion,o.calibration,now=now,expected_session=o.session)
            if terrain.state is not TerrainState.SUPPORTED:return self._halt('terrain:'+terrain.reason,r)
            if (kind:=_braking_map_blocker(self._space,o.pose,terrain.bounds_xy)):
                return self._halt('braking_map_obstruction:'+kind,r)
            # Even if both centers are clear *now*, neither robot can stop
            # instantly. Independent bounding discs also cover different braking
            # times and motion directions; no assumption of synchronized packets.
            c = o.calibration
            speed = math.hypot(max(abs(o.measured[0]), abs(v[0])),
                               max(abs(o.measured[1]), abs(v[1])))
            body = math.hypot(max(c.body_length_m/2,c.foot_front_m,c.foot_back_m)+c.position_margin_m,
                              max(c.body_width_m/2,c.foot_left_m,c.foot_right_m)+c.position_margin_m)
            radius = max(BODY_RADIUS_M,body) + speed*(now-o.stamp+c.stop_latency_s) + speed**2/(2*c.min_brake_mps2)
            if any(math.dist(o.pose[:2],samples[n].pose[:2]) <= radius+other
                   for n,other in stopping_radii.items()):
                return self._halt('braking_separation',r)
            stopping_radii[r] = radius
        self._tracking_previous = {
            r: (samples[r].stamp_bounds_ns[0] if self._bounded_clock else samples[r].stamp,
                tuple(samples[r].pose), samples[r].calibration) for r in self.sessions}
        self.reason,self.robot=('waiting_for_formation' if pace==0. else 'tracking'),None
        return self._result(twists)
