"""Offline geometry: replay the entire formation, not just leader endpoints."""
import math
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from go2_formation_route import plan_oriented_formation
from offline_navigation import BODY_RADIUS_M


@dataclass
class Grid:
    rows: tuple
    resolution: float = 1.
    origin: tuple = (0., 0.)


class OrientedFormationTests(unittest.TestCase):
    def test_metric_straight_route_exact_and_synchronized(self):
        grid = Grid(('.'*18,)*14, .5, (-2., -3.))
        start = {'lead': (-.35, -.35, 0.), 'wing': (-.55, 1., .31)}
        goal = (4.18, -.35)
        res = plan_oriented_formation(grid, start, 'lead', goal)
        self.assertTrue(res.ok, res)
        self.assertEqual(res.paths['lead'], (start['lead'][:2], goal))
        self.assertEqual(res.headings['wing'], (.31, .31))
        self.assertEqual(res.targets['lead'], goal)
        self.assertAlmostEqual(res.targets['wing'][0], 3.98)
        self.assertAlmostEqual(res.targets['wing'][1], 1.)

    def check_rigidity(self, res, start):
        self.assertTrue(res.ok, res)
        leader = res.paths['lead']
        for n in start:
            self.assertEqual(len(leader), len(res.paths[n]))
            self.assertEqual(len(leader), len(res.headings[n]))
        yaw0 = start['lead'][2]
        for n, (x, y, yaw) in start.items():
            ox, oy = x-start['lead'][0], y-start['lead'][1]
            for i, ((lx, ly), heading) in enumerate(zip(leader, res.headings['lead'])):
                a = heading-yaw0
                self.assertAlmostEqual(res.paths[n][i][0], lx + math.cos(a)*ox - math.sin(a)*oy)
                self.assertAlmostEqual(res.paths[n][i][1], ly + math.sin(a)*ox + math.cos(a)*oy)
                self.assertAlmostEqual(math.remainder(res.headings[n][i]-heading-(yaw-yaw0), math.tau), 0.)

    def test_half_turn_moves_outer_robot_along_arc_and_keeps_relative_yaw(self):
        start = {'lead': (5.5, 4.5, 0.), 'wing': (5.5, 5.8, .35)}
        res = plan_oriented_formation(Grid(('.'*10,)*10), start, 'lead', (2.15, 4.5))
        self.check_rigidity(res, start)
        self.assertGreater(len(res.paths['lead']), 5)
        self.assertAlmostEqual(abs(math.remainder(res.headings['lead'][-1], math.tau)), math.pi)
        self.assertAlmostEqual(res.targets['wing'][0], 2.15)
        self.assertAlmostEqual(res.targets['wing'][1], 3.2)

    def test_outer_turn_obstacle_avoided_continuously(self):
        # Both ends of a naive quarter-turn are free, but its middle intersects X.
        rows = ['.'*35 for _ in range(35)]
        rows[16] = rows[16][:16] + 'X' + rows[16][17:]
        start = {'lead': (2.5, 2.5, 0.), 'wing': (3.6, 2.5, -.1)}
        res = plan_oriented_formation(Grid(tuple(rows), .2), start, 'lead', (2.5, 4.6))
        self.check_rigidity(res, start)
        for i in range(1, len(res.paths['lead'])):
            p, q = res.paths['lead'][i-1:i+1]; a, b = res.headings['lead'][i-1:i+1]
            for k in range(17):
                f = k/16; theta = a + f*(b-a)
                lx, ly = [u+(v-u)*f for u,v in zip(p,q)]
                for x,y in [(lx,ly),(lx+1.1*math.cos(theta),ly+1.1*math.sin(theta))]:
                    dx,dy = max(3.2-x,0,x-3.4),max(3.2-y,0,y-3.4)
                    self.assertGreater(math.hypot(dx,dy), BODY_RADIUS_M)

    def test_wide_team_cannot_follow_single_leader_through_deep_narrow_gate(self):
        grid = Grid(tuple('.....###.....' if y!=4 else '.'*13 for y in range(9)))
        start = {'lead': (2.5,4.5,0.)}; goal = (10.5,4.5)
        self.assertTrue(plan_oriented_formation(grid,start,'lead',goal).ok)
        res = plan_oriented_formation(grid, {**start,'wing':(2.5,5.6,.2)}, 'lead', goal)
        self.assertFalse(res.ok)
        self.assertEqual((res.robot,res.cell_kind), ('wing','#'))
        self.assertFalse(res.paths); self.assertFalse(res.headings)

    def test_start_and_goal_checks_unknown_drop_and_boundary(self):
        for kind in '?!X#':
            grid=Grid(('......', '..'+kind+'...', '......', '......'))
            pos={'lead':(.6,1.5,0.)}
            result=plan_oriented_formation(grid,pos,'lead',(1.92,1.5))
            self.assertEqual((result.ok,result.cell_kind,result.robot), (False,kind,'lead'))
            self.assertEqual(result.cell,(2,1))
            self.assertFalse(result.paths)
            wing=plan_oriented_formation(grid,{**pos,'wing':(2.2,1.6,.2)},'lead',(.6,1.5))
            self.assertEqual((wing.reason,wing.robot,wing.cell_kind),('start_blocked','wing',kind))
        open_grid=Grid(('.'*6,)*5)
        self.assertEqual(plan_oriented_formation(open_grid,{'a':(.1,.1,0.)},'a',(2.,2.)).cell_kind,'outside')
        self.assertEqual(plan_oriented_formation(open_grid,{'a':(2.,2.,0.)},'a',(6.1,2.)).reason,'goal_outside')
        still=plan_oriented_formation(open_grid,{'a':(2.,2.,1.)},'a',(2.,2.))
        self.assertEqual(still.paths,{'a':((2.,2.),)})
        self.assertEqual(still.headings,{'a':(1.,)})

    def test_invalid_start_and_budget_never_return_partial_plan(self):
        grid=Grid(('.....','..#..','..#..','..#..','.....'))
        for poses,reason in [({'a':(1.,1.,float('nan'))},'invalid_positions'),
                             ({'a':(1.,1.,0.),'b':(1.3,1.,.5)},'robot_overlap')]:
            res=plan_oriented_formation(grid,poses,'a',(3.5,2.5))
            self.assertEqual(res.reason,reason);self.assertFalse(res.targets)
        with patch('go2_formation_route._MAX_STATES',0):
            res=plan_oriented_formation(grid,{'a':(.5,2.5,0.)},'a',(4.5,2.5))
            self.assertEqual(res.reason,'search_limit');self.assertFalse(res.paths)


if __name__=='__main__':
    unittest.main()
