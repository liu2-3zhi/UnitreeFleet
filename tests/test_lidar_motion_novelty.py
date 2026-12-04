"""Control acquisition changes independently of row order in a large archived scene."""
from pathlib import Path
import unittest

import numpy as np

from lidar_mapping import PointCloudMap, localize_planar_candidates


class MotionNoveltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=(Path(__file__).parent/'testdata'/'pointcloud'/
              'live-20261129-193210-side-by-side-reversed'/'01-cloud.pcd')
        cls.scene=PointCloudMap.from_pcd(path).snapshot()
        cls.seeds=((0.,0.,0.,0.),(1.8,-1.5,0.,1.4))

    def test_same_40148_returns_in_different_order_are_not_a_new_view(self):
        p=self.scene
        self.assertEqual(len(p),40148)
        shuffled=p[np.random.default_rng(22).permutation(len(p))]
        # The true transform is known by construction; there is *zero* new
        # acquisition evidence to support selecting it from the two seeds.
        with self.assertLogs('unitree.mapping.solver',level='INFO') as logs:
            pose=localize_planar_candidates(shuffled,p,p,p,self.seeds)
        self.assertIsNone(pose)
        self.assertIn('reason=no_new_structure','\n'.join(logs.output))

    def test_small_measurement_changes_next_to_old_returns_are_not_new(self):
        p=self.scene
        rng=np.random.default_rng(22)
        before=p[rng.permutation(len(p))]
        # Some points cross 5 cm voxel faces, but every endpoint remains within
        # 3.5 cm of an actually observed point in the previous view.
        repeated=p+rng.uniform(-.02,.02,p.shape)
        with self.assertLogs('unitree.mapping.solver',level='INFO') as logs:
            pose=localize_planar_candidates(before,p,repeated,p,self.seeds)
        self.assertIsNone(pose)
        self.assertIn('reason=no_new_structure','\n'.join(logs.output))

    def test_large_scene_can_still_resolve_a_real_new_shared_surface(self):
        p=self.scene
        before=p[np.random.default_rng(22).permutation(len(p))]
        y,z=np.meshgrid(np.linspace(-.7,.7,24),np.linspace(.45,1.4,20))
        wall=np.column_stack((np.full(y.size,p[:,0].max()+1.),y.ravel(),z.ravel()))
        after=np.vstack((p,wall))
        # Both devices see the same curtain after the move; only the source
        # newly revealed it. Do not require the peer's scan to change too.
        with self.assertLogs('unitree.mapping.solver',level='INFO') as logs:
            pose=localize_planar_candidates(before,after,after,after,self.seeds)
        self.assertIsNotNone(pose)
        self.assertIn('reason=new_structure','\n'.join(logs.output))
        np.testing.assert_allclose(pose,(0.,0.,0.,0.),atol=.02)


if __name__=='__main__':
    unittest.main()
