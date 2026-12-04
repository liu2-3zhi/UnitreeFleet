"""Worst-case interval evidence for a synchronized virtual stationary window."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from go2_navigation_run import NavigationRun, NavigationSample, RunLimits, map_key
from offline_nav_map import NavMap


NS = 1_000_000_000
BASE = 8_000_000_000_000_000_011  # exact ns not representable in double


class BoundedNavigationTests(unittest.TestCase):
    def setUp(self):
        self.nav=NavMap('room',1,.5,(0.,0.),('.'*10,)*10)
        self.poses={'A':(1.,1.,0.),'B':(1.,2.4,0.)}
        self.sessions={'A':'A/1','B':'B/1'}
        self.route=SimpleNamespace(ok=True,paths={n:(p[:2],) for n,p in self.poses.items()})
        self.limits=RunLimits(.4,.7,.04,.05,.03,.06,.2,.4,.24,.10,.32)

    def samples(self, tick, a, b=None):
        spans={'A':a,'B':a if b is None else b}
        out={}
        for n,p in self.poses.items():
            lo,hi=spans[n]
            at=tick/NS
            out[n]=NavigationSample(session=self.sessions[n],map_key=map_key(self.nav),stamp=lo/NS,
                pose=p,measured=(0.,0.,0.),localized=True,connected=True,
                avoidance=SimpleNamespace(status='verified',requested=True,actual=True,read_at=at,
                                          connection_epoch=1),obstacle_clear=True,frame=None,calibration=None,
                speed_envelope_verified=True,drive_channel_verified=True,watchdog_verified=True,
                connection_epoch=1,stamp_bounds_ns=(BASE+lo,BASE+hi))
        return out

    def run_new(self,limits=None):
        r=NavigationRun(self.nav,self.route,'A',self.sessions,initial_yaws={'A':0.,'B':0.},
                        limits=self.limits if limits is None else limits)
        obs=self.samples(NS,(NS,NS))
        self.assertEqual(r.confirm(r.token,1.,obs,map_key(self.nav)).phase,'stop_requested')
        return r

    def tick(self,r,t,a,b=None):
        return r.tick(r.token,t/NS,self.samples(t,a,b),map_key(self.nav))

    def test_start_latest_member_upper_and_end_earliest_member_lower(self):
        r=self.run_new()
        self.tick(r,1_050_000_000,(1_010_000_000,1_025_000_000),(1_020_000_000,1_040_000_000))
        self.tick(r,1_135_000_000,(1_110_000_000,1_130_000_000))
        # Lower-to-lower exceeds .20 s; jointly guaranteed span is only .19 s.
        s=self.tick(r,1_250_000_000,(1_235_000_000,1_245_000_000),(1_230_000_000,1_235_000_000))
        self.assertEqual(s.phase,'stop_requested')
        self.assertEqual(s.twists,dict.fromkeys(('A','B'),(0.,0.,0.)))
        self.assertEqual(self.tick(r,1_285_000_000,(1_260_000_000,1_270_000_000)).phase,'arrived')

    def test_ns_ceil_does_not_round_dwell_down(self):
        r=self.run_new(replace(self.limits,dwell=.2000000001))
        for t in (1_010_000_000,1_110_000_000,1_210_000_000):
            self.assertEqual(self.tick(r,t+1,(t,t)).phase,'stop_requested')
        t=1_210_000_001
        self.assertEqual(self.tick(r,t+1,(t,t)).phase,'arrived')

    def test_upper_gap_can_break_despite_frequent_host_ticks(self):
        r=self.run_new(replace(self.limits,max_tick_gap=.13))
        self.tick(r,1_050_000_000,(1_005_000_000,1_010_000_000))
        self.tick(r,1_155_000_000,(1_095_000_000,1_150_000_000)) # .145 gap from previous lo
        s=self.tick(r,1_250_000_000,(1_215_000_000,1_225_000_000))
        self.assertEqual(s.phase,'stop_requested')

    def test_one_reused_or_overlapping_member_cannot_fill_window(self):
        r=self.run_new()
        self.tick(r,1_031_000_000,(1_020_000_000,1_030_000_000))
        self.tick(r,1_140_000_000,(1_125_000_000,1_135_000_000),(1_030_000_000,1_135_000_000))
        self.tick(r,1_240_000_000,(1_225_000_000,1_235_000_000))
        self.assertEqual(self.tick(r,1_310_000_000,(1_300_000_000,1_305_000_000)).phase,'stop_requested')

    def test_rejected_mixed_confirmation_cannot_downgrade_to_scalar_settle(self):
        r=NavigationRun(self.nav,self.route,'A',self.sessions,initial_yaws={'A':0.,'B':0.},limits=self.limits)
        obs=self.samples(NS,(NS,NS));obs['A']=replace(obs['A'],stamp_bounds_ns=None)
        self.assertEqual(r.confirm(r.token,1.,obs,map_key(self.nav)).phase,'stop_requested')
        for t in (1_010_000_000,1_110_000_000,1_220_000_000,1_330_000_000):
            raw=self.samples(t,(t,t))
            obs={n:replace(x,stamp_bounds_ns=None) for n,x in raw.items()}
            self.assertEqual(r.tick(r.token,t/NS,obs,map_key(self.nav)).phase,'stop_requested')

    def test_malformed_or_mixed_clocks_never_confirm_within_run(self):
        for obj in ((True,5),[1,2],(3,2),(-1,3),(1,1<<63),(1.,2),None):
            r=self.run_new()
            for t in (1_010_000_000,1_110_000_000,1_220_000_000,1_330_000_000):
                obs=self.samples(t,(t,t));obs['B']=replace(obs['B'],stamp_bounds_ns=obj)
                s=r.tick(r.token,t/NS,obs,map_key(self.nav))
                self.assertEqual(s.phase,'stop_requested',obj)
                self.assertTrue(all(not any(v) for v in s.twists.values()))
        r=self.run_new()
        for t in (1_010_000_000,1_110_000_000,1_220_000_000,1_330_000_000):
            obs={n:replace(o,stamp_bounds_ns=None) for n,o in self.samples(t,(t,t)).items()}
            self.assertEqual(r.tick(r.token,t/NS,obs,map_key(self.nav)).phase,'stop_requested')


if __name__=='__main__':
    unittest.main()
