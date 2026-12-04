"""Generation-fenced group retirement, without a driver or real transport."""
from dataclasses import replace
from threading import Event, Thread
import unittest

from motion_authority import MotionAuthority


class MotionRetirementTests(unittest.TestCase):
    def setUp(self):
        self.auth = MotionAuthority()
        self.connections = {k: object() for k in 'abcde'}
        self.old = {r: self.auth.transition(r, c, 'navigation', 'start')
                    for r, c in self.connections.items()}

    def retire(self, scope, lookup=None, owner='navigation'):
        return self.auth.retire_owned(scope, self.connections.get if lookup is None else lookup,
                                      owner, 'cancelled')

    def test_scope_with_lost_replaced_and_taken_over_members(self):
        self.connections['b'] = None
        self.connections['c'] = object()
        manual = self.auth.transition('d', self.connections['d'], 'manual', 'handoff')
        scope = {n: self.old[n] for n in 'abcd'}
        new = self.retire(scope)
        self.assertEqual(set(new), {'a'})
        self.assertIs(new['a'].connection, self.old['a'].connection)
        self.assertEqual(new['a'].generation, self.old['a'].generation+1)
        self.assertEqual(self.auth.status('a').owner, 'stopping')
        for n in 'bc':
            self.assertEqual(self.auth.status(n).owner, 'idle')
            self.assertEqual(self.auth.status(n).generation, self.old[n].generation+1)
        for n in 'abcd':
            self.assertFalse(self.auth.matches(self.old[n], self.old[n].connection, allow_stopping=True))
        self.assertTrue(self.auth.matches(manual, self.connections['d']))
        self.assertTrue(self.auth.matches(self.old['e'], self.connections['e']))  # same owner outside scope
        self.assertEqual(self.retire(scope), {})
        writes = []
        self.assertFalse(self.auth.dispatch(tuple(scope.values()), self.connections.get,
                                            lambda: writes.append('late')))
        self.assertTrue(self.auth.dispatch(tuple(new.values()), self.connections.get,
                                          lambda: writes.append('local neutral'), stopping=True))
        self.assertEqual(writes, ['local neutral'])

    def test_new_ownership_new_generation_and_emergency_cannot_be_overwritten(self):
        replacement = self.auth.transition('a', self.connections['a'], 'navigation', 'new run')
        emergency = self.auth.transition('b', self.connections['b'], 'stopping', 'emergency')
        b = self.auth.status('b')
        c = self.auth.status('c')
        self.assertEqual(self.retire({'a':self.old['a'], 'b':self.old['b']},owner='navigation'), {})
        self.assertTrue(self.auth.matches(replacement, self.connections['a']))
        self.assertEqual(self.auth.status('b'), b)
        self.assertEqual(self.retire({'b':emergency}, owner='stopping'), {})
        self.assertEqual(self.auth.status('b'), b)
        self.assertEqual(self.retire({'c':self.old['c']},owner='manual'), {})
        self.assertEqual(self.auth.status('c'), c)

    def test_bad_ids_null_or_unbound_connections_cannot_retire_someone_else(self):
        original = {n:self.auth.status(n) for n in 'abcde'}
        invalid = {'a':self.old['b'], 'b':None, 'c':replace(self.old['c'], connection=None),
                   'd':replace(self.old['d'], connection=object()),
                   'e':replace(self.old['e'], generation=True)}
        self.assertEqual(self.retire(invalid), {})
        self.assertEqual({n:self.auth.status(n) for n in 'abcde'}, original)
        self.assertEqual(self.retire({}), {})
        self.assertEqual(self.retire(None), {})
        self.assertEqual(set(self.retire({'a':self.old['b'],'d':None,'e':self.old['e']})), {'e'})

    def test_reentrant_retirement_lookup_does_not_clobber_new_emergency(self):
        def replaced(rid):
            self.auth.transition(rid, self.connections[rid], 'stopping', 'emergency')
            return self.connections[rid]
        self.assertEqual(self.retire({'a':self.old['a']}, replaced), {})
        self.assertEqual(self.auth.status('a').reason, 'emergency')

    def test_other_authority_thread_cannot_observe_a_half_retired_group(self):
        entered, release, observing, finished = (Event() for _ in range(4))
        observed = []
        result = []
        def lookup(rid):
            if rid == 'b':
                entered.set()
                if not release.wait(2.):
                    raise AssertionError('missing release')
            return self.connections[rid]
        def run():
            result.append(self.retire({n:self.old[n] for n in 'ab'}, lookup))
        def inspect():
            observing.set()
            observed.append((self.auth.status('a').owner, self.auth.status('b').owner))
            finished.set()
        worker = Thread(target=run)
        reader = Thread(target=inspect)
        worker.start()
        try:
            self.assertTrue(entered.wait(2.))
            reader.start()
            self.assertTrue(observing.wait(2.))
            self.assertFalse(finished.wait(.05))
        finally:
            release.set()
            worker.join(2.)
            if reader.ident is not None:
                reader.join(2.)
        self.assertEqual(observed, [('stopping','stopping')])
        self.assertEqual(set(result[0]), {'a','b'})


if __name__ == '__main__':
    unittest.main()
