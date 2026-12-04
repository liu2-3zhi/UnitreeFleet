"""No network/SDK: feedback and terrain come from a deterministic virtual world."""
import math
import unittest

from go2_navigation_lab import NavigationLab
from go2_formation_route import plan_oriented_formation
from offline_nav_map import NavMap
from offline_navigation import plan_formation


class NavigationLabTests(unittest.TestCase):
    def create(self, *, oriented=False):
        nav = NavMap('sim', 1, .5, (0.,0.), ('.'*18,)*14)
        poses = {'lead':(2., 2., math.pi/2), 'wing':(3.15, 2., -.35)}
        goal = (2., 3.) if not oriented else (4., 2.)
        r = (plan_oriented_formation(nav, poses, 'lead', goal) if oriented else
             plan_formation(nav, {n:p[:2] for n,p in poses.items()}, 'lead', goal))
        self.assertTrue(r.ok)
        return NavigationLab(nav, r, 'lead', poses), r

    def test_starts_idle_moves_on_feedback_then_confirms_arrival(self):
        lab, route = self.create()
        before = lab.poses
        self.assertFalse(lab.advance().twists)
        self.assertEqual(lab.poses, before)
        self.assertEqual(lab.start().phase, 'running')
        phases = []
        for _ in range(350):
            s = lab.advance()
            phases.append(s.phase)
            if lab.done:break
        self.assertIn('stop_requested', phases)
        self.assertEqual(s.phase, 'arrived', s)
        self.assertGreater(lab.poses['lead'][1], before['lead'][1]+.8)
        self.assertLess(math.dist(lab.poses['wing'][:2],route.targets['wing']), .10)
        self.assertNotEqual(lab.poses['wing'], lab.poses['lead'])
        copy = lab.poses; copy['wing'] = (100,100,1)
        self.assertNotEqual(lab.poses['wing'], copy['wing'])

    def test_different_yaws_and_outer_turn_are_followed(self):
        lab, route = self.create(oriented=True)
        start = lab.poses
        lab.start()
        for _ in range(900):
            step = lab.advance()
            if lab.done:break
        self.assertEqual(step.phase, 'arrived', step)
        for n in start:
            self.assertLess(math.dist(lab.poses[n][:2],route.targets[n]),.10)
            self.assertLess(abs(math.remainder(lab.poses[n][2]-route.headings[n][-1],math.tau)),.13)
        self.assertGreater(abs(math.remainder(lab.poses['lead'][2]-start['lead'][2],math.tau)),1.)

    def test_cancel_requires_fresh_stationary_feedback_and_no_restart(self):
        lab,_=self.create(); lab.start()
        for _ in range(5):lab.advance()
        requested=lab.cancel('manual_takeover')
        self.assertEqual(requested.phase,'stop_requested')
        self.assertTrue(all(t==(0.,0.,0.) for t in requested.twists.values()))
        self.assertFalse(lab.done)
        for _ in range(50):
            s=lab.advance()
            if lab.done:break
        self.assertTrue(lab.done)
        self.assertNotIn(s.phase, ('running','arrived','stop_unconfirmed'))
        self.assertEqual(lab.start().phase,s.phase)

    def test_faults_are_per_member_and_never_emit_new_positive_twists(self):
        for kind, message in [('missing_ground','terrain'),('drop','terrain:drop'),
                              ('obstacle','obstacle'),('disconnect','disconnect'),
                              ('localization_lost','localization')]:
            with self.subTest(kind=kind):
                lab,_=self.create(); lab.start(); lab.advance()
                lab.inject('wing',kind)
                step=lab.advance()
                self.assertEqual(step.phase,'stop_requested')
                self.assertEqual(step.robot,'wing')
                self.assertIn(message,step.reason)
                self.assertTrue(all(t==(0.,0.,0.) for t in step.twists.values()))
                if kind=='disconnect':
                    for _ in range(70):
                        step=lab.advance()
                        if lab.done:break
                    self.assertEqual(step.phase,'stop_unconfirmed',step)
                    self.assertTrue(lab.done)

    def test_invalid_tick_and_fault_do_not_mutate_state(self):
        lab,_ = self.create()
        old=lab.poses
        for dt in (-1.,0.,float('nan'), True):
            with self.assertRaises(ValueError):lab.advance(dt)
        with self.assertRaises(ValueError):lab.inject('not in team','drop')
        with self.assertRaises(ValueError):lab.inject('wing','not_a_fault')
        self.assertEqual(lab.poses,old)


if __name__ == '__main__':
    unittest.main()
