"""Acquisition order protection for per-device map fixes. Synthetic, no robot I/O."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from go2_map_localization import MapBundle, MapLocalizer
from lidar_mapping import PointCloudMap
from offline_nav_map import NavMap, PcdSource


class LocalizationOrderTests(unittest.TestCase):
    def setUp(self):
        xx,yy=np.meshgrid(np.linspace(-2.,2.,21),np.linspace(-2.,2.,21))
        self.cloud=np.column_stack((xx.ravel(),yy.ravel(),np.zeros(xx.size)))
        raw=PointCloudMap(points=self.cloud).to_pcd().encode('ascii')
        nav=NavMap('m',1,.25,(-2.,-2.),('.'*16,)*16,
                   source_pcd=PcdSource('map.pcd',hashlib.sha256(raw).hexdigest(),0.))
        self.loc=MapLocalizer(MapBundle(nav,raw),clock=lambda:10.)
        self.key=self.loc.bind('A',1,'odom1')
        self.fit=np.array([[-1.,-1.,0.],[1.,-1.,0.],[-1.,1.,0.]])
        self.check=np.array([[1.,1.,0.]])

    def surveyed(self,key,at,shift=0.):
        d=np.array((shift,0.,0.))
        return self.loc.localize(key,self.cloud-d,observed_at=at,
                                 landmark_pairs=(self.fit-d,self.fit),check_pairs=(self.check-d,self.check))

    def test_delayed_fresh_or_equal_scan_cannot_replace_a_confirmed_fix(self):
        original=self.surveyed(self.key,10.)
        self.assertEqual(original.status,'confirmed')
        for at in (9.7,10.):
            with self.subTest(at=at):
                rejected=self.surveyed(self.key,at,.4)
                self.assertNotEqual(rejected.status,'confirmed')
                self.assertIs(self.loc.status(self.key),original)
                pose=self.loc.pose_in_map(self.key,(0,0,0,0),observed_at=10.)
                np.testing.assert_allclose(pose,(0,0,0,0),atol=1e-7)

    def test_old_scan_and_equal_marker_retry_cannot_supersede_inflight(self):
        # Reenter while the first search holds its request token but has no result yet.
        check=np.vstack((self.fit,self.check))
        def search(*_):
            for at in (9.7,10.):
                result=self.surveyed(self.key,at,.4)
                self.assertNotEqual(result.status,'confirmed')
            return ((0.,0.,0.,0.),)
        with patch('go2_map_localization.estimate_planar_candidates',side_effect=search):
            finish=self.loc.localize(self.key,self.cloud,observed_at=10.,check_pairs=(check,check))
        self.assertEqual(finish.status,'confirmed')
        self.assertIs(self.loc.status(self.key),finish)

    def test_new_distinct_scan_can_invalidate_a_confirmed_fix(self):
        self.assertEqual(self.surveyed(self.key,9.7).status,'confirmed')
        with patch('go2_map_localization.estimate_planar_candidates',return_value=()):
            rejected=self.loc.localize(self.key,self.cloud,observed_at=10.)
        self.assertEqual(rejected.status,'unlocalized')
        self.assertIsNone(self.loc.pose_in_map(self.key,(0,0,0,0),observed_at=10.))
        self.assertNotEqual(self.surveyed(self.key,9.85).status,'confirmed')

    def test_completed_unresolved_scan_can_receive_independent_annotations(self):
        with patch('go2_map_localization.estimate_planar_candidates',return_value=((0.,0.,0.,0.),)):
            unresolved=self.loc.localize(self.key,self.cloud,observed_at=10.)
        self.assertEqual(unresolved.status,'review')
        # A different scan with the same clock reading is not an annotation
        # retry, even if internally consistent marks could otherwise fit it.
        self.assertNotEqual(self.surveyed(self.key,10.,.4).status,'confirmed')
        self.assertIs(self.loc.status(self.key),unresolved)
        self.assertEqual(self.surveyed(self.key,10.).status,'confirmed')

    def test_watermark_is_per_binding_not_a_global_robot_or_map_clock(self):
        self.assertEqual(self.surveyed(self.key,10.).status,'confirmed')
        b=self.loc.bind('B',1,'odom1')
        other=self.surveyed(b,9.6,.4)
        self.assertEqual(other.status,'confirmed')
        fresh=self.loc.bind('A',2,'new-odom')
        self.assertEqual(self.surveyed(fresh,9.5).status,'confirmed')
        self.assertEqual(self.surveyed(self.key,10.).status,'invalid')
        self.assertIs(self.loc.status(b),other)


if __name__=='__main__':
    unittest.main()
