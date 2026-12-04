import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from go2_map_localization import MapLocalizer, load_map_bundle, save_map_bundle
from lidar_mapping import PointCloudMap, transform_points
from offline_nav_map import NavMap, PcdSource, save_map


def inverse(p):
    c,s=math.cos(p[3]),math.sin(p[3])
    return (-c*p[0]-s*p[1],s*p[0]-c*p[1],-p[2],-p[3])


class MapBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.pcd=self.folder/'original.pcd'
        # The trailing blank line makes a parse/reserialize distinguishable.
        self.pcd.write_bytes((PointCloudMap(points=[[0,0,0],[1,0,0],[1,1,.1]]).to_pcd()+'\n').encode())
        self.nav=NavMap("hall",3,.2,(-1.,-2.),(".#?","!X."),restrictions_revision=7,
                        source_pcd=PcdSource('original.pcd',hashlib.sha256(self.pcd.read_bytes()).hexdigest(),0.))
        self.path=self.folder/'portable.go2map'

    def test_transfer_preserves_exact_source_and_metric_grid(self):
        save_map_bundle(self.nav,self.pcd,self.path)
        raw=self.pcd.read_bytes()
        self.pcd.unlink()
        bundle=load_map_bundle(self.path)
        self.assertEqual(bundle.pcd_bytes,raw)
        self.assertEqual(bundle.nav,self.nav)
        self.assertEqual(bundle.points.shape,(3,3))
        self.assertFalse(bundle.points.flags.writeable)
        with self.assertRaises(ValueError):
            bundle.points.setflags(write=True)

    def test_reject_modified_source_duplicate_and_unexpected_members(self):
        save_map_bundle(self.nav,self.pcd,self.path)
        with zipfile.ZipFile(self.path) as z:
            entries={n:z.read(n) for n in z.namelist()}
        for name,raw in [('source.pcd',entries['source.pcd']+b' '),
                         ('map.json',entries['map.json']+b' '),('../source.pcd',b'bad')]:
            with self.subTest(name=name):
                with zipfile.ZipFile(self.path,'w') as z:
                    for n,b in {**entries,name:raw}.items():z.writestr(n,b)
                with self.assertRaises(ValueError):load_map_bundle(self.path)
        import warnings
        with warnings.catch_warnings(),zipfile.ZipFile(self.path,'w') as z:
            warnings.simplefilter('ignore',UserWarning)
            for n,b in entries.items():z.writestr(n,b)
            z.writestr('source.pcd',entries['source.pcd'])
        with self.assertRaises(ValueError):load_map_bundle(self.path)

    def test_mismatched_import_is_rejected_without_replacing_file(self):
        self.path.write_bytes(b'keep')
        self.pcd.write_bytes(self.pcd.read_bytes()+b' ')
        with self.assertRaises(ValueError):save_map_bundle(self.nav,self.pcd,self.path)
        self.assertEqual(self.path.read_bytes(),b'keep')


class MapLocalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        folder=Path(cls.tmp.name)
        p=Path(__file__).parent/'testdata/pointcloud/live-20261129-181805-side-by-side/02-cloud.pcd'
        xyz=PointCloudMap.from_pcd(p).snapshot()
        # Single-robot archive with disjoint row sets; imposed map transform is known.
        perm=np.random.default_rng(1368).permutation(len(xyz))
        target=xyz[perm[:18000]];cls.source=xyz[perm[18000:36000]]
        srcfile=folder/'map.pcd'
        PointCloudMap(points=target).export_pcd(srcfile)
        cls.nav=NavMap('room',1,.25,(-4.,-5.),('..','.X'),source_pcd=PcdSource('map.pcd',hashlib.sha256(srcfile.read_bytes()).hexdigest(),0.))
        cls.pcd=srcfile;cls.folder=folder
        save_map_bundle(cls.nav,srcfile,folder/'room.go2map')
        cls.bundle=load_map_bundle(folder/'room.go2map')
        # Synthetic surveyed control positions near real returns in both views.
        # Their map coordinates are fixed *before* fitting, not the output
        # of registering the two sample sets. Apply small survey uncertainty.
        anchors=np.array([[-.2,-.2], [2.25,0.8], [.9,2.1],[-1.5,1.0]])
        src=np.array([cls.source[np.argmin(((cls.source[:,:2]-a)**2).sum(1))] for a in anchors])
        dst=src+np.random.default_rng(928).normal(0,.008,src.shape)
        cls.marks=(src,dst)

    def setUp(self):
        self.now=10.
        self.loc=MapLocalizer(self.bundle,clock=lambda:self.now)

    def test_two_independent_odoms_join_map_and_old_devices_not_refit(self):
        a=self.loc.bind('A',1,'odom-a')
        b=self.loc.bind('B',4,'odom-b')
        mapped = []
        for key,pose in [(a,(1.1,-.8,.1,.27)),(b,(-1.3,.4,-.05,-.52))]:
            scan=transform_points(self.source,inverse(pose))
            x,y=self.marks
            marks=transform_points(x,inverse(pose))
            result=self.loc.localize(key,scan,observed_at=self.now,landmark_pairs=(marks[:3],y[:3]),
                                     check_pairs=(marks[3:],y[3:]))
            self.assertEqual(result.status,"confirmed",result)
            estimate=self.loc.pose_in_map(key,(0.,0.,0.,0.),observed_at=self.now)
            np.testing.assert_allclose(estimate[:3],pose[:3],atol=.10)
            self.assertLess(abs(math.remainder(estimate[3]-pose[3],math.tau)),math.radians(3))
            mapped.append(estimate)
        # Rotate the reference body in its own odom after fixing its map transform.
        odom_a=(.25,.1,.02,math.pi/2)
        odom_b=(-.2,.3,.05,-.35)
        ref=self.loc.pose_in_map(a,odom_a,observed_at=self.now)
        cur=self.loc.pose_in_map(b,odom_b,observed_at=self.now)
        ab=self.loc.relative_pose(a,odom_a,b,odom_b,reference_observed_at=self.now,observed_at=self.now)
        ba=self.loc.relative_pose(b,odom_b,a,odom_a,reference_observed_at=self.now,observed_at=self.now)
        self.assertEqual((ab.reference_id,ab.robot_id,ab.frame,ab.linear_unit,ab.yaw_unit),('A','B','reference_body','m','rad'))
        expected=transform_points([cur[:3]],inverse(ref))[0]
        np.testing.assert_allclose(ab.pose[:3],expected,atol=1e-8)
        self.assertGreater(math.dist(ab.pose[:2],np.subtract(cur[:2],ref[:2])),1.)
        np.testing.assert_allclose(inverse(ab.pose),ba.pose,atol=1e-8)
        expired=self.loc.relative_pose(a,odom_a,b,odom_b,reference_observed_at=self.now-2.,observed_at=self.now)
        self.assertIsNone(expired.pose)
        self.assertEqual(expired.reason,'reference:odometry_expired')
        skew=self.loc.relative_pose(a,odom_a,b,odom_b,reference_observed_at=self.now-.40,observed_at=self.now)
        self.assertEqual((skew.pose, skew.reason), (None, "odometry_time_skew"))
        no_pose=self.loc.relative_pose(a,odom_a,b,None,reference_observed_at=self.now,observed_at=self.now)
        self.assertEqual((no_pose.pose,no_pose.reason),(None,"member:no_odometry"))
        self.loc.disconnect('B')
        missing=self.loc.relative_pose(a,odom_a,b,odom_b,reference_observed_at=self.now,observed_at=self.now)
        self.assertEqual((missing.pose,missing.reason),(None,'member:session_or_map_changed'))
        self.assertIsNone(self.loc.pose_in_map(b,(0,0,0,0),observed_at=self.now))
        self.assertIsNotNone(self.loc.pose_in_map(a,(0,0,0,0),observed_at=self.now))
        self.now+=2.
        self.assertIsNone(self.loc.pose_in_map(a,(0,0,0,0),observed_at=10.))

    def test_no_independent_evidence_and_stale_map_keys_never_confirm(self):
        k=self.loc.bind('A',1,'odom-A')
        with patch('go2_map_localization.estimate_planar_candidates',return_value=((9.,9.,0.,0.),)):
            result=self.loc.localize(k,self.source,observed_at=self.now)
            self.assertNotEqual(result.status,'confirmed')
            self.assertIsNone(self.loc.pose_in_map(k,(0,0,0,0),observed_at=self.now))
            bad=self.loc.localize(k,self.source,observed_at=self.now,check_pairs=self.marks)
            self.assertNotEqual(bad.status,'confirmed')
        x,y=self.marks
        rep=self.loc.localize(k,self.source,observed_at=self.now,landmark_pairs=(x[:2],y[:2]),check_pairs=(x[:1],y[:1]))
        self.assertNotEqual(rep.status,'confirmed')
        with patch('go2_map_localization.estimate_planar_candidates',side_effect=AssertionError('stale fit')):
            self.loc.bind('A',2,'odom-A')
            self.assertNotEqual(self.loc.localize(k,self.source,observed_at=self.now).status,'confirmed')
            k2=self.loc.bind('A',2,'odom-A')
            self.loc.bind('A',2,'odom-reset')
            self.assertNotEqual(self.loc.localize(k2,self.source,observed_at=self.now).status,'confirmed')
            key=self.loc.bind('C',1,'own')
            save_map_bundle(replace(self.nav,revision=2),self.pcd,self.folder/'changed.go2map')
            self.loc.replace_map(load_map_bundle(self.folder/'changed.go2map'))
            self.assertNotEqual(self.loc.localize(key,self.source,observed_at=self.now).status,'confirmed')

    def test_finished_old_solve_cannot_restore_new_epoch_and_restriction_only_edits_survive(self):
        key=self.loc.bind('A',1,'odom')
        def slow(*args):
            self.loc.disconnect('A')
            self.loc.bind('A',1,'odom')  # same strings, new observed epoch handle
            return ((0.,0.,0.,0.),)
        with patch('go2_map_localization.estimate_planar_candidates',side_effect=slow):
            self.assertEqual(self.loc.localize(key,self.source,observed_at=10.,check_pairs=self.marks).status,'invalid')
        k=self.loc.bind('A',1,'odom')
        self.loc.replace_map(type(self.bundle)(self.nav.with_forbidden(0,0),self.bundle.pcd_bytes))
        self.assertIs(k,self.loc.bind('A',1,'odom'))
        with patch('go2_map_localization.estimate_planar_candidates',return_value=((0.,0.,0.,0.),)):
            fix=self.loc.localize(k,self.source,observed_at=10.,check_pairs=self.marks)
        self.assertEqual(fix.status,'confirmed')
        self.now+=90.
        self.assertEqual(self.loc.status(k).status,'stale')
        self.assertIsNone(self.loc.pose_in_map(k,(0.,0.,0.,0.),observed_at=self.now))

    def test_cli_pack_then_localize_bound_replay_without_motion(self):
        pose=(-.95,1.2,.09,.14)
        x,y=self.marks
        marks=transform_points(x,inverse(pose))
        scanfile=self.folder/'robot.pcd'
        PointCloudMap(points=transform_points(self.source,inverse(pose))).export_pcd(scanfile)
        nav_file, bundle_file,obs_file=(self.folder/n for n in ('cli.json','cli.go2map','obs.json'))
        save_map(self.nav,nav_file)
        source_hash=hashlib.sha256(self.pcd.read_bytes()).hexdigest()
        job={'schema':'unitree.go2-map-observations','version':1,'map_id':'room','revision':1,
             'robots':[{'id':'test','connection_epoch':1,'odom_session':'A','scan':'robot.pcd','frame':'odom',
                        'odom_pose':[0,0,0,0],'landmark_pairs':{'odom':marks[:3].tolist(),'map':y[:3].tolist()},
                        'check_pairs':{'odom':marks[3:].tolist(),'map':y[3:].tolist()}}]}
        job['robots'].append({**job['robots'][0], 'id':'stale', 'scan_age_s':8.})
        obs_file.write_text(json.dumps(job),encoding='utf-8')
        def cli(*args):
            return subprocess.run([sys.executable,'-m','go2_map_localization',*args],
                                  cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                                  env=dict(os.environ,OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1"))
        packed=cli('pack',nav_file,self.pcd,bundle_file)
        self.assertEqual(packed.returncode,0,packed.stderr)
        result=cli('localize',bundle_file,obs_file,'--reference','test')
        self.assertEqual(result.returncode,0,result.stderr)
        report=json.loads(result.stdout)
        self.assertFalse(report['motion_authorized'])
        self.assertEqual(report['robots'][0]['status'],'confirmed')
        np.testing.assert_allclose(report['robots'][0]['map_pose'][:3],pose[:3],atol=.10)
        np.testing.assert_allclose(report['relative']['robots'][0]['relative_pose'],[0.]*4,atol=1e-8)
        self.assertEqual(report['relative']['robots'][1]['reason'],'member:scan_expired')
        self.assertIsNone(report['relative']['robots'][1]['relative_pose'])
        self.assertEqual(report['relative']['axes'],['forward','left','up','counterclockwise'])
        self.assertNotEqual(cli('localize',bundle_file,obs_file,'--reference','absent').returncode,0)
        self.assertEqual(hashlib.sha256(self.pcd.read_bytes()).hexdigest(),source_hash)
        self.assertNotEqual(cli('pack',nav_file,self.pcd,nav_file).returncode,0)
        job['robots'][0]['scan']='../escape.pcd'
        obs_file.write_text(json.dumps(job))
        self.assertNotEqual(cli('localize',bundle_file,obs_file).returncode,0)
