"""Scope/row identity tests only: these synthetic labels are not field evidence."""
from copy import deepcopy
import unittest

from go2_commissioning_scope import binding, key, requirements, validate_scope


def member(firmware='fixture-fw'):
    return dict(model='Go2', firmware=firmware, calibration_id='cal-1',
                connection_epoch=3, odom_session='odom-boot', clock_id='host-clock',
                channels={r:'shared-service' for r in
                          ('manual','precision','calibration','navigation','formation')})


def scope():
    return dict(site_id='indoor-test', trial_id='fixture-001', app_sha256='a'*64,
                sdk_version='fixture-sdk', config_sha256='b'*64, map_key=['map',1,0],
                map={'path':'map.go2map','sha256':'c'*64},
                members={'B':member('fw-B'),'A':member('fw-A')})


class CommissioningScopeTests(unittest.TestCase):
    def test_complete_case_matrix_without_per_channel_or_direction_substitution(self):
        s=scope();s['members']['B']['channels']['choreography']='shared-service'
        rows=requirements(s); ids=[key(row) for row in rows]
        self.assertTrue(all(set(row)=={'case','robot_id','channel','direction'} for row in rows))
        self.assertEqual(len(rows),40)
        self.assertEqual(len(set(ids)),len(rows))
        expected={('SITE-1',None,None,None),('M2-1',None,None,None),('M3-1',None,None,None)}
        for rid, robot in s['members'].items():
            expected.update((case,rid,channel,None) for case,channel in
                            [('SITE-2',None),('M1-1','manual'),('M1-2','manual'),
                             ('M2-2','calibration'),('M2-3',None),('M4-1','navigation'),
                             ('M5-1','formation'),('M5-2','formation')])
            expected.update(('M4-2',rid,'navigation',d) for d in
                            ('forward','backward','left','right','turn'))
            expected.update(('M4-3',rid,channel,None) for channel in robot['channels'])
        self.assertEqual(set(ids),expected)
        swapped=deepcopy(s);swapped['members']=dict(reversed(s['members'].items()))
        self.assertEqual(requirements(swapped),rows)

    def test_single_member_m5_not_applicable_but_per_role_checks_remain(self):
        s=scope();del s['members']['A']
        rows=requirements(s)
        self.assertEqual(len(rows),19)
        self.assertFalse(any(r['case'].startswith('M5-') for r in rows))
        self.assertIn(('M4-3','B','formation',None),[key(r) for r in rows])

    def test_bindings_do_not_alias_and_roster_is_sorted(self):
        s=scope(); clean=validate_scope(s);rows=requirements(s)
        whole=binding(s,rows[0]);self.assertEqual(whole,dict(map_key=['map',1,0],roster=['A','B'],robot=None,service=None))
        row=next(r for r in rows if key(r)==('M4-2','B','navigation','turn'))
        b=binding(s,row)
        self.assertEqual(b['robot'],s['members']['B']);self.assertEqual(b['service'],'shared-service')
        whole['roster'].clear();b['robot']['channels'].clear();b['map_key'][1]=123
        self.assertEqual(s,clean);self.assertEqual(binding(s,row)['map_key'],['map',1,0])

    def test_invalid_scope_never_silently_loses_members_or_weakens_gates(self):
        for label,change in [
            ('unexpected',lambda s:s.update(waive_m4=True)),
            ('model',lambda s:s['members']['A'].update(model='G1')),
            ('epoch-bool',lambda s:s['members']['B'].update(connection_epoch=True)),
            ('no-firmware',lambda s:s['members']['A'].pop('firmware')),
            ('empty-clock',lambda s:s['members']['A'].update(clock_id='  ')),
            ('no-role',lambda s:s['members']['A']['channels'].pop('formation')),
            ('unknown-role',lambda s:s['members']['A']['channels'].update(fallback='other')),
            ('blank-service',lambda s:s['members']['A']['channels'].update(manual='')),
            ('invalid-map-ref',lambda s:s['map'].update(path='../map.go2map')),
            ('malformed-hash',lambda s:s.update(config_sha256='b'*63)),
            ('map-revision',lambda s:s['map_key'].__setitem__(1,True)),
            ('map-key-short',lambda s:s['map_key'].pop()),
            ('empty-members',lambda s:s['members'].clear()),
            ('too-many',lambda s:s.update(members={str(i):member() for i in range(17)})),
        ]:
            s=scope();change(s)
            with self.subTest(label=label), self.assertRaises(ValueError):validate_scope(s)

    def test_unknown_row_or_missing_identity_column_cannot_get_global_binding(self):
        s=scope()
        bad=[dict(case='M4-2',robot_id='A',channel='navigation',direction=None),
             dict(case='M4-3',robot_id='A',channel='choreography',direction=None),
             dict(case='M1-2',robot_id='C',channel='manual',direction=None),
             dict(case='SITE-1',robot_id=None,channel=None)]
        for row in bad:
            with self.subTest(row=row),self.assertRaises(ValueError):binding(s,row)
        with self.assertRaises(ValueError):key({'case':'SITE-1'})


if __name__=='__main__':
    unittest.main()
