"""Strict, simulation-only fleet adapter; no I/O or replay-clock substitution."""
from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
import unittest

from examples.make_go2_site_fixture import terrain_raw_clock_document, terrain_document
from go2_fleet_terrain import TerrainArchive
from go2_shadow_capture import assess_shadow
from go2_terrain_safety import TerrainState, assess_terrain


N = 1_000_000_000


class FleetTerrainTests(unittest.TestCase):
    def test_select_exact_ticks_preserve_bounds_and_nonlive_frame(self):
        base = 8_000_000_000*N
        doc = terrain_raw_clock_document(origin=base)
        archive = TerrainArchive(doc)
        self.assertEqual(archive.binding,doc['expected'])
        self.assertEqual(asdict(archive.calibration),doc['calibration'])
        first,second,third = [r['timing']['replay_ns'] for r in doc['frames']]
        self.assertIsNone(archive.at(first-1,base_ns=base).conversion)
        good = archive.at(first,base_ns=base)
        self.assertIsNone(good.reason)
        self.assertTrue(good.conversion.ok)
        self.assertFalse(good.conversion.frame.live_verified)
        self.assertFalse(good.conversion.motion_authorized)
        self.assertEqual(good.conversion.frame.captured_monotonic,(good.intervals['capture'][0]-base)/N)
        self.assertLess(good.conversion.frame.captured_monotonic,10.)
        self.assertEqual(good.conversion.motion.measured_at,(good.intervals['motion'][0]-base)/N)
        now=(first-base)/N
        self.assertIs(assess_shadow(good.conversion,archive.calibration,replay_now=now).state,TerrainState.SUPPORTED)
        self.assertIs(assess_terrain(good.conversion.frame,good.conversion.motion,archive.calibration,
                                   now=now,expected_session=good.conversion.session_id).state,TerrainState.UNKNOWN)
        self.assertIsNotNone(archive.at(first,base_ns=base).reason)
        bad=archive.at(second,base_ns=base)
        self.assertEqual(assess_shadow(bad.conversion,archive.calibration,replay_now=(second-base)/N).reason,'drop')
        stale=archive.at(third,base_ns=base)
        self.assertEqual(stale.reason,'stale_or_unsynchronized'); self.assertIsNone(stale.conversion)

    def test_float_handoff_does_not_shorten_worst_case_braking_age(self):
        doc=terrain_raw_clock_document()
        now=doc['frames'][0]['timing']['replay_ns']
        for base in (0, 14, 23):
            row=TerrainArchive(doc).at(now,base_ns=base)
            self.assertIsNone(row.reason)
            # Directly subtracting two rounded floats understates the age with
            # base=14ns even though it passes integer freshness gate.
            age=(now-base)/N-row.conversion.frame.captured_monotonic
            desired=Fraction(now-row.intervals['capture'][0],N)
            self.assertGreaterEqual(Fraction.from_float(age),desired)

    def test_no_scan_reuse_at_later_tick_even_if_valid_age(self):
        d=terrain_raw_clock_document()
        f=d['frames'][0]; second=deepcopy(f); second['timing']['replay_ns']+=5_000_000
        # Different nominal source tick, but its certified capture still overlaps
        # the earlier interval. Age and receipt checks otherwise pass.
        second['timing']['capture']['tick_ns']+=80_000
        d['frames']=[f,second];a=TerrainArchive(d)
        self.assertIsNone(a.at(f['timing']['replay_ns'],base_ns=0).reason)
        ans=a.at(second['timing']['replay_ns'],base_ns=0)
        self.assertEqual(ans.reason,'capture_not_advanced');self.assertIsNone(ans.conversion)
        self.assertIn('capture',ans.intervals)

    def test_wrong_boot_partial_intervals_invalid_points_and_no_host_clock(self):
        d=terrain_raw_clock_document()
        d['frames'][0]['timing']['motion']['clock_id']='previous-boot'
        d['frames'][1]['scan']['points']=[];d['frames'][1]['scan']['self_mask']=[]
        a=TerrainArchive(d)
        bad=a.at(d['frames'][0]['timing']['replay_ns'],base_ns=0)
        self.assertEqual(bad.reason,'clock_domain_mismatch')
        self.assertEqual(set(bad.intervals),{'capture','attitude','ground'})
        empty=a.at(d['frames'][1]['timing']['replay_ns'],base_ns=0)
        self.assertEqual(empty.reason,'invalid_points');self.assertIsNone(empty.conversion)
        self.assertIsNotNone(a.at(False,base_ns=0).reason)

    def test_schema_scope_and_immutable_inputs(self):
        for change in ('field','unknown','v1','override','duplicate_time','empty_archive'):
            d=terrain_raw_clock_document()
            if change in ('field','unknown'):d['evidence_kind']=change
            elif change=='v1':d=terrain_document()
            elif change=='override':d['frames'][0]['scan']['captured_at']=10.
            elif change=='duplicate_time':d['frames'][1]['timing']['replay_ns']=d['frames'][0]['timing']['replay_ns']
            else:d['frames']=[]
            with self.subTest(change=change), self.assertRaises(ValueError):TerrainArchive(d)
        d=terrain_raw_clock_document();a=TerrainArchive(d);t=d['frames'][0]['timing']['replay_ns']
        a.binding['calibration_id']='bad';d['expected']['clock_id']='forged'
        d['frames'][0]['scan']['points'].clear();d['frames'][0]['timing']['replay_ns']+=1
        row=a.at(t,base_ns=0)
        self.assertIsNone(row.reason)
        self.assertNotEqual(a.binding['calibration_id'],'bad')
        self.assertTrue(row.conversion.frame.points.shape[0])

    def test_clock_base_and_received_time_are_never_rebased_per_record(self):
        b=2_000_000_000*N;d=terrain_raw_clock_document(origin=b)
        f,s=d['frames'][:2]
        e=TerrainArchive(d)
        bad=e.at(f['timing']['replay_ns'],base_ns=f['timing']['replay_ns'])
        self.assertIsNotNone(bad.reason);self.assertIsNone(bad.conversion)
        a=TerrainArchive(d)
        good=a.at(f['timing']['replay_ns'],base_ns=b)
        self.assertEqual(good.conversion.frame.received_monotonic,(f['timing']['received_ns']-b)/N)
        self.assertIsNotNone(a.at(s['timing']['replay_ns'],base_ns=b+1).reason)
        late=TerrainArchive(d).at(s['timing']['replay_ns'],base_ns=0)
        self.assertIsNone(late.conversion)  # float spacing no longer resolves nanoseconds


if __name__=='__main__':
    unittest.main()
