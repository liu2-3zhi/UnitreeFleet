"""Synthetic FLU transforms, frozen timestamps and historical evidence only."""
from dataclasses import replace
import math
import unittest

import numpy as np

from go2_shadow_capture import (CaptureBinding, RecordedBody, RecordedScan, SensorMount,
                                assess_shadow, convert_shadow_capture)
from go2_terrain_safety import TerrainCalibration, TerrainState, assess_terrain


def rx(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])


def ry(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])


def rz(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.key=CaptureBinding('demo',3,'odom/boot2','synthetic-layout','host1/clock3')
        self.cal=TerrainCalibration('synthetic-layout',.6,.3,.32,.32,.2,.2,.02,.10,
                                    .24,.025,.1,.8,1.5,.8,1.6,.01,.09,.1,.2)
        self.t=230.
        self.mount=SensorMount(self.key,'robot/lidar',np.eye(3),(0.,0.,0.),True)
        xy=np.arange(-.99,1.,.025);x,y=np.meshgrid(xy,xy)
        self.points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,-.31)))
        self.mask=np.zeros(len(self.points),bool)
        self.scan=RecordedScan(self.key,'robot/lidar',self.t,self.t+.015,self.points,self.mask,
                               'single_sensor_scan',True,True)
        self.body=RecordedBody(self.key,self.t,np.eye(3),self.t,(0.,0.,-.31),self.t,
                               (.12,0.,0.),(0.,0.,.2),self.t,(.18,.04,.25),True,True,True,True)

    def convert(self, scan=None, body=None, mount=None, at=None, expected=None):
        return convert_shadow_capture(self.scan if scan is None else scan,
                                     self.body if body is None else body,
                                     self.mount if mount is None else mount,
                                     expected=self.key if expected is None else expected,
                                     calibration=self.cal,replay_now=self.t+.02 if at is None else at)

    def test_recorded_scan_assesses_only_in_shadow(self):
        out=self.convert()
        self.assertTrue(out.ok,out)
        self.assertFalse(out.motion_authorized)
        self.assertFalse(out.frame.live_verified)
        self.assertIs(assess_terrain(out.frame,out.motion,self.cal,now=self.t+.02,
                                    expected_session=out.session_id).state,TerrainState.UNKNOWN)
        self.assertIs(assess_shadow(out,self.cal,replay_now=self.t+.02).state,TerrainState.SUPPORTED)
        self.assertIs(assess_shadow(out,self.cal,replay_now=self.t+1).state,TerrainState.UNKNOWN)
        self.assertIs(assess_shadow(out,self.cal,replay_now=self.t-.01).state,TerrainState.UNKNOWN)
        self.assertFalse(out.frame.live_verified)

    def test_full_extrinsics_tilt_heading_and_projected_yaw_rate(self):
        roll,pitch,yaw=-.25,.44,1.07
        level_from_body=ry(pitch)@rx(roll)
        body_to_gravity=rz(yaw)@level_from_body
        extrinsic=rz(.52)@ry(-.13); offset=np.array([.26,-.08,.055])
        p=np.array([[.1,.2,.4],[0.,0.,0.],[1.,.2,-.32]])
        mount=replace(self.mount,rotation_sensor_to_body=extrinsic,translation_sensor_in_body_m=offset)
        scan=replace(self.scan,points=p,self_mask=(True,False,False))
        # A horizontal floor in the level frame, represented in the tilted body frame.
        n=level_from_body.T@np.array([0.,0.,1.]); ground=(-n[0]/n[2],-n[1]/n[2],-.31/n[2])
        lin=np.array([.23,-.12,.085]); omega=(.1,.31,-.23)
        body=replace(self.body,body_to_gravity=body_to_gravity,ground_plane_body=ground,
                     linear_velocity_body=lin,angular_velocity_body=omega)
        out=self.convert(scan,body,mount)
        self.assertTrue(out.ok,out.reason)
        np.testing.assert_allclose(out.frame.points,((p[1:]@extrinsic.T+offset)@level_from_body.T),atol=1e-12)
        np.testing.assert_allclose(out.frame.ground_plane,(0.,0.,-.31),atol=1e-12)
        expected=(math.sin(roll)*omega[1]+math.cos(roll)*omega[2])/math.cos(pitch)
        np.testing.assert_allclose(out.motion.measured,(*(level_from_body@lin)[:2],expected),atol=1e-12)
        np.testing.assert_allclose(out.motion.requested,self.body.requested_level)
        # Changing world yaw must not rotate the FLU-level result into world/map XY.
        again=self.convert(scan,replace(body,body_to_gravity=rz(-2.)@level_from_body),mount)
        np.testing.assert_allclose(again.frame.points,out.frame.points,atol=1e-12)

    def test_independent_tilted_sensor_scene_finds_drop_in_reverse_braking_sweep(self):
        # Construct a level-frame world, then independently invert the measured
        # mounting and tilt to produce the simulated raw LiDAR measurements.
        rot=ry(-.20)@rx(.15); mount_r=rz(-.65)@ry(.25)
        offset=np.array([.24,.11,.06]); normal=rot.T@np.array([0.,0.,1.])
        plane=(-normal[0]/normal[2],-normal[1]/normal[2],-.31/normal[2])
        level=np.vstack((self.points,[-.53,.03,-.54]))
        sensor=(level@rot-offset)@mount_r
        scan=replace(self.scan,points=sensor,self_mask=np.zeros(len(sensor),bool))
        mount=replace(self.mount,rotation_sensor_to_body=mount_r,translation_sensor_in_body_m=offset)
        body=replace(self.body,body_to_gravity=rz(1.9)@rot,ground_plane_body=plane,
                     angular_velocity_body=(0.,0.,0.),linear_velocity_body=(0.,0.,0.),
                     requested_level=(0.,0.,0.))
        still=self.convert(scan,body,mount)
        self.assertIs(assess_shadow(still,self.cal,replay_now=self.t+.02).state,TerrainState.SUPPORTED)
        # The command remains zero but measured braking still reaches the drop behind.
        back=replace(body,linear_velocity_body=rot.T@np.array([-.55,0.,0.]))
        moving=self.convert(scan,back,mount)
        self.assertEqual(assess_shadow(moving,self.cal,replay_now=self.t+.02).reason,'drop')

    def test_clock_frame_identity_and_proofs_fail_closed(self):
        for key in (replace(self.key,robot_id='other'),replace(self.key,connection_epoch=4),
                    replace(self.key,odom_session='reboot'),replace(self.key,clock_id='other-clock'),
                    replace(self.key,calibration_id='different')):
            for b,s,m in ((replace(self.body,binding=key),self.scan,self.mount),
                          (self.body,replace(self.scan,binding=key),self.mount),
                          (self.body,self.scan,replace(self.mount,binding=key))):
                self.assertFalse(self.convert(s,b,m).ok)
        cases=[self.convert(scan=replace(self.scan,source_kind='pcd_map')),
               self.convert(scan=replace(self.scan,clock_verified=False)),
               self.convert(scan=replace(self.scan,captured_at=None)),
               self.convert(body=replace(self.body,attitude_at=self.t-.08)),
               self.convert(body=replace(self.body,ground_at=self.t-.08)),
               self.convert(body=replace(self.body,motion_at=self.t-.08)),
               self.convert(body=replace(self.body,command_at=self.t+.06)),
               self.convert(body=replace(self.body,ground_verified=False)),
               self.convert(body=replace(self.body,envelope_verified=False)),
               self.convert(mount=replace(self.mount,verified=False)),
               self.convert(at=self.t+2.),self.convert(at=self.t-.1)]
        for frame in ('odom','/robot/map','world','base_link'):
            cases.append(self.convert(scan=replace(self.scan,sensor_frame=frame),
                                      mount=replace(self.mount,sensor_frame=frame)))
        for out in cases:
            self.assertFalse(out.ok,out);self.assertIsNone(out.frame)
            self.assertFalse(out.motion_authorized)
            self.assertIs(assess_shadow(out,self.cal,replay_now=self.t).state,TerrainState.UNKNOWN)

    def test_unverified_self_filter_invalid_rotations_and_vertical_heading(self):
        for mask,verified in ((None,True),([False],True),([0]*len(self.points),True),
                              (self.mask,False),(np.ones(len(self.points),bool),True)):
            self.assertFalse(self.convert(scan=replace(self.scan,self_mask=mask,self_filter_verified=verified)).ok)
        for bad in (np.diag([-1,1,1]),np.diag([1,1,.8]),np.ones((3,2)),np.full((3,3),np.nan)):
            self.assertFalse(self.convert(mount=replace(self.mount,rotation_sensor_to_body=bad)).ok)
            self.assertFalse(self.convert(body=replace(self.body,body_to_gravity=bad)).ok)
        self.assertFalse(self.convert(body=replace(self.body,body_to_gravity=ry(math.pi/2))).ok)

    def test_assessment_cannot_substitute_a_more_permissive_calibration_or_expired_command(self):
        out=self.convert(body=replace(self.body,command_at=self.t-.02))
        self.assertTrue(out.ok)
        changed=replace(self.cal,max_drop_m=.60)
        self.assertIs(assess_shadow(out,changed,replay_now=self.t+.02).state,TerrainState.UNKNOWN)
        # All exported frame/motion stamps would still be fresh, but the actual
        # log of the requested velocity has crossed the age limit.
        verdict=assess_shadow(out,self.cal,replay_now=self.t+.23)
        self.assertIs(verdict.state,TerrainState.UNKNOWN)
        self.assertEqual(verdict.reason,'stale_or_unsynchronized')

    def test_snapshots_cannot_be_changed_after_construction(self):
        self.points[:]=99.;self.mask[:]=True
        out=self.convert();self.assertTrue(out.ok)
        with self.assertRaises(ValueError):out.frame.points.setflags(write=True)
        with self.assertRaises(ValueError):self.scan.points[0,0]=33.
        with self.assertRaises(ValueError):self.body.body_to_gravity[0,0]=3.
        with self.assertRaises(ValueError):self.mount.rotation_sensor_to_body[1,0]=3.
        # The actual terrain assessor must still detect a genuine low return.
        p=np.vstack((self.scan.points, (.12,-.08,-.5)))
        case=self.convert(scan=replace(self.scan,points=p,self_mask=np.zeros(len(p),bool)))
        self.assertEqual(assess_shadow(case,self.cal,replay_now=self.t+.02).reason,'drop')


if __name__=='__main__':
    unittest.main()
