"""Deterministic offline virtual plant for NavigationRun. No transport or SDK.

A sample is the output of a simulated sensor in an explicit virtual grid
world, NOT a measurement of the real world reconstructed from a saved PCD.
All capabilities/calibration attestations below apply only inside this lab.
There is no hardware factory, callback, or adapter capable of sending an intent.
"""

from __future__ import annotations

import math
from numbers import Real
from uuid import uuid4

import numpy as np

from go2_avoidance import AvoidanceState
from go2_navigation_run import NavigationRun, NavigationSample, NavigationStep, RunLimits, map_key
from go2_terrain_safety import BodyGroundFrame, TerrainCalibration
from offline_navigation import BODY_RADIUS_M, _Budget, _SearchLimit, _Space


_ZERO = (0., 0., 0.)
_CAL_ID = 'VIRTUAL-LAB-ONLY/flat-world-v1'
# Defined by this virtual plant; not measured values for any physical Go2.
_SIM_CAL = TerrainCalibration(
    calibration_id=_CAL_ID, body_length_m=.70, body_width_m=.31,
    foot_front_m=.36, foot_back_m=.36, foot_left_m=.20, foot_right_m=.20,
    position_margin_m=.015, coverage_cell_m=.10, max_scan_age_s=.25,
    max_sync_skew_s=.04, stop_latency_s=.10, min_brake_mps2=.80,
    min_yaw_brake_radps2=1.5, max_speed_mps=.70, max_yaw_rate_radps=1.2,
    ground_tolerance_m=.018, max_drop_m=.10, max_rise_m=.12, max_grade=.18)
_SIM_LIMITS = RunLimits(max_speed=.35, max_turn=.70, position_tol=.045, yaw_tol=.055,
                        still_speed=.015, still_turn=.025, dwell=.25, max_age=.22,
                        max_tick_gap=.32, lag_slow=.16, lag_wait=.36)
_FAULTS = frozenset(('clear', 'missing_ground', 'drop', 'obstacle', 'disconnect', 'localization_lost'))
_TERMINAL = frozenset(('arrived','stopped','stop_unconfirmed'))
_MAX_SECONDS = 180.
_MAX_TICKS = 4000
_MAX_SETTLE_SECONDS = 3.


class NavigationLab:
    """One map, one non-restartable confirmed run; time advances only when asked.

    start/advance/cancel return NavigationStep. inject changes one virtual
    member's observations for the next tick; 'clear' removes its fault but
    cannot re-arm a halted task. poses are simulator truth for drawing, not a
    claim that the disconnected/unlocalized robot reported its position.
    """

    def __init__(self, nav, route, leader, poses):
        names = set(route.paths)
        if not route.ok or not names or not names.issubset(poses) or leader not in names:
            raise ValueError('a successful route and map poses for every member are required')
        try:
            self._poses = {n:tuple(float(x) for x in poses[n]) for n in route.paths}
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('invalid virtual pose') from exc
        if any(len(p)!=3 or not all(map(math.isfinite,p)) for p in self._poses.values()):
            raise ValueError('invalid virtual pose')
        epoch = uuid4().hex
        self._sessions = {n:f'virtual/{epoch}/{n}' for n in route.paths}
        self._run = NavigationRun(nav, route, leader, self._sessions,
                                  initial_yaws={n:p[2] for n,p in self._poses.items()},
                                  limits=_SIM_LIMITS)
        self._key = map_key(nav)
        self._space = _Space(nav)
        self._grid = np.array([list(r) for r in nav.rows], dtype='U1')
        self._time, self._ticks = 1., 0
        self._stopping_since = None
        self._commands = dict.fromkeys(route.paths, _ZERO)
        self._measured = dict(self._commands)
        self._faults = {}
        self._blocked = set()
        xy = np.arange(-1.02,1.03,.04)
        x,y = np.meshgrid(xy,xy)
        self._body_xy = np.column_stack((x.ravel(), y.ravel()))
        self.last = NavigationStep('planned','needs_confirmation',None,{},0,self._run.total)

    @property
    def poses(self):
        return dict(self._poses)

    @property
    def done(self):
        return self.last.phase in _TERMINAL

    @property
    def elapsed(self):
        return self._time - 1.

    def _record(self, step):
        # A caller drawing/mutating a result's dictionary cannot command the plant.
        self._commands = {n:tuple(step.twists.get(n,_ZERO)) for n in self._sessions}
        if step.phase == 'stop_requested' and self._stopping_since is None:
            self._stopping_since = self._time
        self.last = step
        return step

    def _virtual_scan(self, pose, fault):
        x,y,yaw = pose
        c,s = math.cos(yaw), math.sin(yaw)
        xy = self._body_xy
        ox,oy = self._space.origin
        col = np.floor((x + c*xy[:,0] - s*xy[:,1] - ox)/self._space.scale).astype(int)
        row = np.floor((y + s*xy[:,0] + c*xy[:,1] - oy)/self._space.scale).astype(int)
        inside = (col>=0) & (col<self._space.w) & (row>=0) & (row<self._space.h)
        surface = np.full(len(xy),'?',dtype='U1')
        surface[inside] = self._grid[row[inside],col[inside]]
        # A virtual restricted area is not a physical wall or a confirmed floor.
        visible = (surface!='?') & (surface!='X')
        if fault == 'missing_ground':
            visible &= (np.maximum(np.abs(xy[:,0]),np.abs(xy[:,1])) > .15)
        z = np.where(surface=='!', -.56, np.where(surface=='#', -.08, -.30))
        scan = np.column_stack((xy[visible],z[visible]))
        if fault == 'drop':
            scan = np.vstack((scan,(.22,.08,-.54)))
        return scan

    def _observations(self):
        out={}
        for n,sess in self._sessions.items():
            fault = self._faults.get(n)
            online = fault != 'disconnect'
            frame = (BodyGroundFrame(self._virtual_scan(self._poses[n],fault), sess, _CAL_ID,
                                     'body_flu_level', True, self._time, self._time,
                                     self._time, self._time, (0.,0.,-.30), True) if online else None)
            out[n] = NavigationSample(session=sess, map_key=self._key, stamp=self._time,
                                      pose=self._poses[n], measured=self._measured[n],
                                      localized=online and fault!='localization_lost', connected=online,
                                      connection_epoch=1,
                                      avoidance=AvoidanceState(True,True,'verified','virtual sensor',self._time,1),
                                      obstacle_clear=online and fault!='obstacle' and n not in self._blocked,
                                      frame=frame, calibration=_SIM_CAL, speed_envelope_verified=True,
                                      drive_channel_verified=True, watchdog_verified=True)
        return out

    def start(self):
        if self.last.phase != 'planned':
            return self.last
        return self._record(self._run.confirm(self._run.token,self._time,self._observations(),self._key))

    def cancel(self, reason='cancelled'):
        if not isinstance(reason,str) or not reason.strip():
            raise ValueError('stop reason required')
        if self.done:
            return self.last
        return self._record(self._run.stop(self._run.token,reason))

    def inject(self, robot, kind):
        if robot not in self._sessions or kind not in _FAULTS:
            raise ValueError('unknown lab member or fault')
        if kind == 'clear':
            self._faults.pop(robot,None)
        else:
            self._faults[robot] = kind

    def _integrate(self, dt):
        # Body twist is converted using each member's individual map yaw.
        # Integrate recent commands; zero intents still require deceleration.
        proposed, velocities = {}, {}
        for n,(x,y,yaw) in self._poses.items():
            vx,vy,w = self._measured[n]
            tx,ty,tw = self._commands[n]
            dv = math.hypot(tx-vx,ty-vy)
            factor = min(1., 1.2*dt/dv) if dv else 0.
            nx,ny = vx+(tx-vx)*factor, vy+(ty-vy)*factor
            nw = w+max(-2.1*dt,min(2.1*dt,tw-w))
            dtheta = .5*(w+nw)*dt
            heading = yaw+.5*dtheta
            bx,by = .5*(vx+nx)*dt,.5*(vy+ny)*dt
            proposed[n] = (x+math.cos(heading)*bx-math.sin(heading)*by,
                           y+math.sin(heading)*bx+math.cos(heading)*by, yaw+dtheta)
            velocities[n] = nx,ny,nw
        # The virtual world never silently walks through a wall or another
        # simulated member. Freeze the entire update on contact and report it
        # as an obstacle at the next independent controller observation.
        blocked = set()
        budget = _Budget()
        previous = []
        for n,end in proposed.items():
            start = self._poses[n][:2]
            try:
                if self._space.blocker(self._space.local(start),self._space.local(end[:2]),budget):
                    blocked.add(n)
            except _SearchLimit:
                blocked.add(n)
            for other in previous:
                p,q = self._poses[other],proposed[other]
                dx,dy = start[0]-p[0],start[1]-p[1]
                ux,uy = (end[0]-q[0])-dx,(end[1]-q[1])-dy
                norm = ux*ux + uy*uy
                at = min(1.,max(0.,-(dx*ux+dy*uy)/norm)) if norm else 0.
                if math.hypot(dx+at*ux,dy+at*uy) <= 2*BODY_RADIUS_M:
                    blocked.update((n,other))
            previous.append(n)
        if blocked:
            self._blocked.update(blocked)
            self._measured = dict.fromkeys(self._sessions, _ZERO)
        else:
            self._poses, self._measured = proposed,velocities

    def advance(self, dt=.1):
        if isinstance(dt,bool) or not isinstance(dt,Real) or not math.isfinite(dt) or not 0 < dt <= .25:
            raise ValueError('virtual tick must be finite and in (0, .25] seconds')
        if self.done or self.last.phase == 'planned':
            return self.last
        self._ticks += 1
        self._time += float(dt)
        self._integrate(float(dt))
        if self.last.phase=='running' and (self.elapsed>=_MAX_SECONDS or self._ticks>=_MAX_TICKS):
            return self.cancel('lab_time_limit')
        step = self._record(self._run.tick(self._run.token,self._time,self._observations(),self._key))
        if (step.phase=='stop_requested' and
                (self._time-self._stopping_since>=_MAX_SETTLE_SECONDS or self._ticks>=_MAX_TICKS+100)):
            return self._record(NavigationStep('stop_unconfirmed',step.reason,step.robot,
                                               dict.fromkeys(self._sessions,_ZERO),step.waypoint,step.total))
        return step
