"""Navigation preview must reject an unsafe formation even when the leader fits."""
import math
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from offline_navigation import plan_formation


@dataclass
class Grid:
    rows: tuple
    resolution: float = 1.0
    origin: tuple = (0., 0.)

    def world_to_cell(self, x, y):
        c, r = (math.floor((v-o)/self.resolution) for v, o in zip((x, y), self.origin))
        if 0 <= c < len(self.rows[0]) and 0 <= r < len(self.rows):
            return c, r

    def cell_center(self, c, r):
        return tuple(o+(i+.5)*self.resolution for o,i in zip(self.origin,(c,r)))


class OfflineNavigationTests(unittest.TestCase):
    def test_exact_metric_endpoints_and_fixed_formation(self):
        grid = Grid(('.'*10,)*8, .5, (-2., 3.))
        starts = {'other': (-.75, 5.30), 'lead': (-1.25, 4.2)}
        click = (1.18, 4.31)
        result = plan_formation(grid, starts, 'lead', click)
        self.assertTrue(result.ok, result)
        self.assertEqual(result.paths['lead'][0], starts['lead'])
        self.assertEqual(result.paths['lead'][-1], click)
        self.assertEqual(result.targets['lead'], click)
        for lp, fp in zip(result.paths['lead'], result.paths['other'], strict=True):
            self.assertAlmostEqual(fp[0]-lp[0], .5)
            self.assertAlmostEqual(fp[1]-lp[1], 1.1)
        self.assertEqual(result.paths['other'][0], starts['other'])
        self.assertEqual(result.targets['other'], result.paths['other'][-1])

    def test_route_can_go_around_wall_and_does_not_cut_corners(self):
        grid = Grid(('.......', '...#...', '...#...', '...#...', '.......'))
        result = plan_formation(grid, {'A': (1.5, 2.5)}, 'A', (5.5, 2.5))
        self.assertTrue(result.ok, result)
        self.assertTrue(any(y <= 1 or y >= 4 for _, y in result.paths['A']))
        # Independently replay the whole polyline against the occupied rectangles.
        for a,b in zip(result.paths['A'], result.paths['A'][1:]):
            for i in range(101):
                x,y = (u+(v-u)*i/100 for u,v in zip(a,b))
                dx,dy = max(3-x,0,x-4),max(1-y,0,y-4)
                self.assertGreater(math.hypot(dx,dy), .39)
        diagonal = Grid(('.#','#.'))
        self.assertFalse(plan_formation(diagonal, {'A': (.5,.5)}, 'A', (1.5,1.5)).ok)

    def test_follower_cannot_cross_single_lane_opening(self):
        grid = Grid(tuple('....#....' if y!=3 else '.........' for y in range(7)))
        leader = {'lead': (1.5,3.5)}
        self.assertTrue(plan_formation(grid, leader, 'lead', (7.5,3.5)).ok)
        result = plan_formation(grid, {**leader,'tail': (1.5,4.55)}, 'lead', (7.5,3.5))
        self.assertFalse(result.ok)
        self.assertEqual((result.reason,result.robot), ('formation_no_path','tail'))
        self.assertEqual(result.cell_kind, '#')
        self.assertFalse(result.paths)

    def test_follower_target_can_become_forbidden_without_leader_goal_changing(self):
        starts={'lead':(1.5,1.5),'tail':(1.5,2.5)}
        grid=Grid(('.......','.......','.....X.','.......'))
        r=plan_formation(grid,starts,'lead',(5.5,1.5))
        self.assertEqual((r.ok,r.reason,r.robot,r.cell_kind),(False,'goal_blocked','tail','X'))
        self.assertEqual(r.targets, {'lead':(5.5,1.5), 'tail':(5.5,2.5)})

    def test_avoidable_obstruction_on_follower_track_reroutes_the_whole_team(self):
        grid = Grid(tuple('....X....' if y == 4 else '.........' for y in range(8)))
        starts = {'lead': (1.5, 3.5), 'tail': (1.5, 4.5)}
        goal = (7.5, 3.5)
        leader_only = plan_formation(grid, {'lead': starts['lead']}, 'lead', goal)
        self.assertTrue(all(y == 3.5 for _, y in leader_only.paths['lead']))
        team = plan_formation(grid, starts, 'lead', goal)
        self.assertTrue(team.ok, team)
        self.assertNotEqual(team.paths['lead'], leader_only.paths['lead'])
        for p, q in zip(team.paths['tail'], team.paths['tail'][1:]):
            for i in range(101):
                x, y = (a + (b - a)*i/100 for a, b in zip(p, q))
                self.assertGreater(math.hypot(max(4-x, 0, x-5), max(4-y, 0, y-5)), .39)

    def test_unknown_drop_and_unobserved_edge_are_never_traversable(self):
        for bad in '#?!X':
            blocked=Grid(('.....','..'+bad+'..','.....'))
            r=plan_formation(blocked,{'lead':(.5,1.5)},'lead',(2.4,1.6))
            self.assertEqual((r.reason,r.cell_kind),('goal_blocked',bad))
            # Click is inside a FREE cell, but the body extends onto the bad cell.
            r=plan_formation(blocked,{'lead':(.5,1.5)},'lead',(1.85,1.5))
            self.assertEqual((r.reason,r.cell_kind),('goal_blocked',bad))
        grid=Grid(('.....',)*5)
        self.assertEqual(plan_formation(grid,{'A':(.1,2.5)},'A',(2.5,2.5)).cell_kind,'outside')
        self.assertEqual(plan_formation(grid,{'A':(2.5,2.5)},'A',(-.1,2.5)).reason,'goal_outside')

    def test_invalid_unlocated_and_overlapping_robots_fail_closed(self):
        grid=Grid(('.....',)*5)
        for positions, leader, goal, reason in [
            ({'A':(2.,2.)},'B',(3.,3.),'missing_leader'),
            ({'A':(2.,2.),'B':None},'A',(3.,3.),'invalid_positions'),
            ({str(i): (2., 2.) for i in range(17)}, '0', (3., 3.), 'too_many_robots'),
            ({'A':(2.,2.)},'A',(math.nan,3.),'invalid_goal'),
            ({'A':(2.,2.),'B':(2.3,2.)},'A',(3.,3.),'robot_overlap'),
        ]:
            with self.subTest(reason=reason):
                r=plan_formation(grid,positions,leader,goal)
                self.assertFalse(r.ok)
                self.assertEqual(r.reason,reason)
                self.assertFalse(r.paths)
        self.assertEqual(plan_formation(Grid(('xxxx',)),{'A':(2.,2.)},'A',(3.,3.)).reason,'invalid_map')
        # Rejected extrapolation must not leak an infinite coordinate to the canvas.
        far = plan_formation(grid, {'A': (-1e308, 2.), 'B': (1e308, 2.)}, 'A', (1e308, 3.))
        self.assertEqual(far.reason, 'start_outside')
        self.assertFalse(far.targets)

    def test_same_cell_goal_is_not_snapped_and_budget_exhaustion_is_distinct(self):
        grid=Grid(('.'*32,)*32)
        exact = plan_formation(grid,{'A':(2.25,2.25)},'A',(2.65,2.55))
        self.assertEqual(exact.paths['A'],((2.25,2.25),(2.65,2.55)))
        with patch('offline_navigation._MAX_EXPANSIONS', 1):
            r=plan_formation(grid,{'A':(2.25,2.25)},'A',(25.,25.))
            self.assertFalse(r.ok)
            self.assertEqual(r.reason,'search_limit')
