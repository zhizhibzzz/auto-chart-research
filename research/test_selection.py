import unittest
import random
from continuity import groups, examples
from density import allocate, select
from reproduce import read_csv


class SelectionTests(unittest.TestCase):
    def test_window_capacity(self):
        rng = random.Random(42)
        for mode in ('uniform', 'proportional'):
            for _ in range(100):
                sizes = [rng.randrange(12) for _ in range(rng.randrange(12))]
                budget = rng.randrange(60)
                used = allocate(sizes, budget, mode)
                self.assertEqual(sum(used), min(budget, sum(sizes)))
                self.assertEqual(len(used), len(sizes))
                self.assertTrue(all(0 <= n <= m for n, m in zip(used, sizes)))
        self.assertEqual(allocate([10, 20], 12, 'proportional'), [4, 8])
        self.assertEqual(select([8, 9, -0.005, 1], 2, 16, 'uniform'), [-0.005, 8])

    def test_density_baseline(self):
        refs = {(r['chart'], r['tolerance_ms']): r['hits']
                for r in read_csv('first_time_onsets.csv') if r['method'] == 'flux'}
        rows = read_csv('first_time_density.csv')
        self.assertEqual(len(rows), 54)
        for r in rows:
            self.assertEqual(int(r['selected']), 288)
            if r['mode'] == 'global':
                self.assertEqual(r['hits'], refs[r['chart'], r['tolerance_ms']])

    def test_transitive_grouping(self):
        rows = [dict(pack=p, title=t) for p, t in
                [('a','Foo'), ('b',' foo '), ('b','bar'), ('c','Bar'), ('d','other')]]
        self.assertEqual(groups(rows), dict(a='a', b='a', c='a', d='d'))

    def test_target_hidden(self):
        def trial(a):
            return next(examples([(0,0,1,'f',1), (1,0,1,'f',a), (1,0,1,'g',1-a)]))
        x, y = trial(1)
        other, target = trial(0)
        self.assertTrue((x == other).all())
        self.assertTrue((y != target).all())
