"""A clicked label is not independent if its underlying range return was fitted."""
import unittest
from hashlib import sha256
import numpy as np

from go2_map_localization import MapBundle, MapLocalizer
from lidar_mapping import PointCloudMap
from offline_nav_map import NavMap, PcdSource


class LocalizationHoldoutSupportTests(unittest.TestCase):
    def match(self, xyz, fit, check):
        pcd=PointCloudMap(points=xyz).to_pcd().encode()
        nav=NavMap("holdout",1,.25,(-1.,-1.),("."*16,)*16,
                   source_pcd=PcdSource("holdout.pcd",sha256(pcd).hexdigest(),0.))
        engine=MapLocalizer(MapBundle(nav,pcd),clock=lambda:10.)
        key=engine.bind("A",1,"odom-1")
        result=engine.localize(key,xyz,observed_at=10.,landmark_pairs=fit,check_pairs=check)
        return result,engine.pose_in_map(key,(0,0,0,0),observed_at=10.)

    def test_separated_labels_sharing_a_return_are_not_independent(self):
        # Source and target raw scans are identical. The survey labels have
        # been shifted within the existing 15 cm per-label support allowance.
        # Two claimed labels are 25.2 cm apart, but the same raw return at
        # the origin is the only support for both on both sides.
        raw=np.array([[0.,0.,0.],[1.5,0.,0.],[0.,1.5,0.]])
        fit=raw+[-.08,0.,0.]
        fit[0,1]=-.126
        hold=np.array([[-.08,.126,0.]])
        offset=np.array([.16,0.,0.])
        result,pose=self.match(raw,(fit,fit+offset),(hold,hold+offset))
        self.assertNotEqual(result.status,"confirmed")
        self.assertIsNone(pose)

    def test_an_observed_separate_holdout_keeps_the_verified_solution(self):
        raw=np.array([[0.,0.,0.],[1.5,0.,0.],[0.,1.5,0.],[1.5,1.5,0.]])
        fit,hold=raw[:3],raw[3:]
        result,pose=self.match(raw,(fit,fit),(hold,hold))
        self.assertEqual(result.status,"confirmed")
        np.testing.assert_allclose(pose,(0.,0.,0.,0.),atol=1.e-8)
