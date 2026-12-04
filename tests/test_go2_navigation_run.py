"""Closed-loop navigation evidence uses virtual odometry & synthetic ground only."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

import numpy as np
from offline_nav_map import NavMap
from offline_navigation import plan_formation
from go2_terrain_safety import TerrainCalibration, BodyGroundFrame
from go2_avoidance import AvoidanceState
from go2_navigation_run import NavigationRun, NavigationSample, RunLimits, map_key


class NavigationRunTests(unittest.TestCase):
    def setUp(self):
        self.nav = NavMap('test', 1, .5, (0.,0.), ('.'*12,)*10)
        self.xy = {'A':(1.25,1.25),'B':(1.25,2.75)}
        self.goal = (2.75,1.25)
        self.route = plan_formation(self.nav, self.xy, 'A', self.goal)
        self.limits = RunLimits(.4,.8,.04,.07,.02,.035,.20,.25,.36,.12,.30)
        self.cal = TerrainCalibration('synthetic',.70,.31,.36,.34,.17,.17,.025,.10,.25,.05,.12,
                                      .8,1.4,.5,1.2,.02,.10,.12,.18)
        y,x=np.indices((61,61))*.025-.75
        self.points=np.c_[x.ravel(), y.ravel(),np.full(x.size,-.30)]
        self.sessions={'A':'A/conn1/odom1','B':'B/conn1/odom1'}

    def run_new(self):
        return NavigationRun(self.nav, self.route, 'A', self.sessions,
                             initial_yaws=dict.fromkeys(self.xy,0.), limits=self.limits)

    def observations(self,t):
        out={}
        for n,sess in self.sessions.items():
            frame=BodyGroundFrame(self.points,sess,'synthetic','body_flu_level',True,t,t,t,t,
                                  (0.,0.,-.30),True)
            out[n]=NavigationSample(session=sess,map_key=map_key(self.nav),connection_epoch=1,stamp=t,pose=(*self.xy[n],0.),
                                    measured=(0.,0.,0.),localized=True,connected=True,
                                    avoidance=AvoidanceState(True,True,'verified','',t,1),
                                    obstacle_clear=True,frame=frame,calibration=self.cal,
                                    speed_envelope_verified=True,drive_channel_verified=True,
                                    watchdog_verified=True)
        return out

    def test_requires_new_confirmation_and_evidence_for_every_member(self):
        for kwargs,why in [
          ({'localized':False},'localization'),({'session':'reboot'},'session'),
          ({'map_key':('another',1,0)},'map'),({'stamp':1.0},'stale'),
          ({'avoidance':AvoidanceState(True,False,'mismatch','')},'avoidance'),
          ({'obstacle_clear':False},'obstacle'),({'watchdog_verified':False},'watchdog'),
          ({'drive_channel_verified':False},'channel'),({'frame':None},'terrain')]:
            r=self.run_new();obs=self.observations(10.)
            self.assertFalse(r.tick(r.token,10.,obs,map_key(self.nav)).twists)
            obs['B']=replace(obs['B'],**kwargs)
            step=r.confirm(r.token,10.,obs,map_key(self.nav))
            self.assertEqual(step.robot,'B',kwargs)
            self.assertIn(why,step.reason)
            self.assertTrue(all(v==(0.,0.,0.) for v in step.twists.values()))
            good=r.tick(r.token,10.1,self.observations(10.1),map_key(self.nav))
            self.assertNotEqual(good.phase,'running')

    def test_reaching_pose_requires_fresh_settled_feedback_over_time(self):
        r=self.run_new();obs=self.observations(10.)
        self.assertEqual(r.confirm(r.token,10.,obs,map_key(self.nav)).phase, 'running')
        t=10.
        for _ in range(160):
            obs=self.observations(t)
            step=r.tick(r.token,t,obs,map_key(self.nav))
            if step.phase=='stop_requested': break
            self.assertEqual(step.phase,'running',step)
            for n,(vx,vy,w) in step.twists.items():
                x,y=self.xy[n];self.xy[n]=(x+vx*.1,y+vy*.1)
            t+=.1
        self.assertEqual(step.phase,'stop_requested')
        self.assertEqual(step.reason,'goal_reached_stop_requested')
        t+=.1;obs=self.observations(t);obs['B']=replace(obs['B'],measured=(.09,0.,0.))
        self.assertNotEqual(r.tick(r.token,t,obs,map_key(self.nav)).phase,'arrived')
        t+=.1;obs=self.observations(t)
        self.assertNotEqual(r.tick(r.token,t,obs,map_key(self.nav)).phase,'arrived')
        self.assertNotEqual(r.tick(r.token,t+.1,obs,map_key(self.nav)).phase,'arrived')
        self.assertEqual(r.tick(r.token,t+.21,self.observations(t+.21),map_key(self.nav)).phase,'arrived')

    def test_cancel_disconnect_hazard_and_late_events(self):
        for event in ('cancel','disconnect','drop','missing','map_edit','late_tick'):
            r=self.run_new();r.confirm(r.token,8.,self.observations(8.),map_key(self.nav))
            t=8.1;obs=self.observations(t); key=map_key(self.nav)
            if event=='cancel':r.stop(r.token,'manual_takeover')
            elif event=='disconnect':obs['A']=replace(obs['A'],connected=False)
            elif event=='drop':
                f=obs['B'].frame;obs['B']=replace(obs['B'],frame=replace(f,points=np.vstack((self.points,[0.,.1,-.5]))))
            elif event=='missing':obs['B']=replace(obs['B'],frame=None)
            elif event=='map_edit':key=(key[0],key[1],key[2]+1)
            elif event=='late_tick': t+=1.;obs=self.observations(t)
            stop=r.tick(r.token,t,obs,key);self.assertEqual(stop.phase,'stop_requested',event)
            self.assertTrue(all(v==(0.,0.,0.) for v in stop.twists.values()))
            if event=='drop':self.assertEqual((stop.robot,stop.reason),('B','terrain:drop'))
            r2=self.run_new()
            self.assertEqual(r2.tick(r.token,t,obs,key).twists,{})
            r2.stop(r.token,'late_cancel')
            self.assertEqual(r2.phase,'planned')

    def test_expired_or_previous_connection_switch_readback_is_not_ready(self):
        for stamp, epoch in ((1.,1),(10.,2),(10.2,1),(None,None)):
            r=self.run_new();obs=self.observations(10.)
            obs['A']=replace(obs['A'], avoidance=AvoidanceState(True,True,'verified','',stamp,epoch))
            step=r.confirm(r.token,10.,obs,map_key(self.nav))
            self.assertEqual(step.phase,'stop_requested')
            self.assertIn('avoidance',step.reason)

    def test_stationary_samples_separated_by_feedback_blackout_do_not_prove_continuous_dwell(self):
        r=self.run_new();r.confirm(r.token,1.,self.observations(1.),map_key(self.nav))
        r.stop(r.token,'manual_takeover')
        r.tick(r.token,1.1,self.observations(1.1),map_key(self.nav))
        self.assertEqual(r.tick(r.token,8.,self.observations(8.),map_key(self.nav)).phase,'stop_requested')

    def test_old_session_label_cannot_mask_connection_epoch_change(self):
        r=self.run_new()
        self.assertEqual(r.confirm(r.token,10.,self.observations(10.),map_key(self.nav)).phase,'running')
        for stamp in (10.1,10.28,10.42):
            obs=self.observations(stamp)
            obs['B']=replace(obs['B'],connection_epoch=2,
                             avoidance=AvoidanceState(True,True,'verified','',stamp,2))
            step=r.tick(r.token,stamp,obs,map_key(self.nav))
            self.assertEqual((step.phase,step.reason,step.robot),('stop_requested','session_changed','B'))
            self.assertFalse(any(any(v) for v in step.twists.values()))

    def test_braking_envelopes_cannot_reach_each_other(self):
        # The combined transverse measured speed + forward intent is inside
        # this synthetic calibration; the inter-body stopping margin must veto.
        self.cal=replace(self.cal,max_speed_mps=.7)
        self.xy['B']=(1.25,2.18)
        self.route=plan_formation(self.nav,self.xy,'A',self.goal)
        self.assertTrue(self.route.ok)
        r=self.run_new();obs=self.observations(4.)
        obs['A']=replace(obs['A'],measured=(0.,.38,0.))
        obs['B']=replace(obs['B'],measured=(0.,-.38,0.))
        step=r.confirm(r.token,4.,obs,map_key(self.nav))
        self.assertEqual(step.phase,'stop_requested')
        self.assertEqual(step.reason,'braking_separation')
        self.assertTrue(all(v==(0.,0.,0.) for v in step.twists.values()))

    def test_measured_motion_braking_respects_no_go_even_when_path_and_floor_are_clear(self):
        self.nav=NavMap('bounds',1,.5,(0.,0.),tuple('XXXXXXXX' if i==4 else '........' for i in range(8)))
        self.sessions={'A':'A/conn1/odom1'}
        self.xy={'A':(1.25,1.58)}
        route=plan_formation(self.nav,self.xy,'A',(1.65,1.58))
        self.assertTrue(route.ok)
        r=NavigationRun(self.nav,route,'A',self.sessions,initial_yaws={'A':np.pi/2},limits=self.limits)
        obs=self.observations(1.)
        obs['A']=replace(obs['A'],pose=(*self.xy['A'],np.pi/2),measured=(.38,0.,0.),
                         calibration=replace(self.cal,max_speed_mps=.75))
        step=r.confirm(r.token,1.,obs,map_key(self.nav))
        self.assertEqual((step.phase,step.reason,step.robot),('stop_requested','braking_map_obstruction:X','A'))
        self.assertEqual(step.twists,{'A':(0.,0.,0.)})

    def test_lagging_follower_paces_leader_and_can_catch_up(self):
        r=self.run_new()
        r.confirm(r.token,7.,self.observations(7.),map_key(self.nav))
        # Grow the following error with credible measured motion rather
        # than instantaneously placing B 0.35 m behind on the first tick.
        for i in range(1,10):
            t=7.0+i*.1
            self.xy['A']=(1.25+i*.035,1.25)
            obs=self.observations(t)
            obs['A']=replace(obs['A'],measured=(.35,0.,0.))
            step=r.tick(r.token,t,obs,map_key(self.nav))
            self.assertEqual(step.phase,'running',step)
        self.assertEqual(step.twists['A'],(0.,0.,0.))
        self.assertGreater(step.twists['B'][0],0.)
