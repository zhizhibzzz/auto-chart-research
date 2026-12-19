import unittest

import numpy as np

from pick_audio import select
from pulse import accents, estimate
from pulse_study import nominal, assess


class PulseSelection(unittest.TestCase):
    def setUp(self):
        self.grid = nominal(2000,120)
        self.events = [(110,'kick',1.1),(511,'kick',1.0),(580,'kick',1.02)]
        self.levels = {'kick':1.}

    def test_beat_half_and_periodic_distance(self):
        a = accents([0,125,250,499,501,750],self.grid)
        self.assertAlmostEqual(a[0],.15)
        self.assertAlmostEqual(a[2],.075)
        self.assertLess(a[1],.001)
        self.assertAlmostEqual(a[3],a[4])
        self.assertAlmostEqual(a[2],a[5])

    def test_boost_without_snapping(self):
        plain = select(self.events,self.levels,1)
        boosted = select(self.events,self.levels,1,grid=self.grid)
        self.assertEqual([r['onset_ms'] for r in plain if r['selection']],[110])
        self.assertEqual([r['onset_ms'] for r in boosted if r['selection']],[511])

    def test_constraints(self):
        for rests,want in [([], [110,511]),([(500,520)],[110,580])]:
            rows = select(self.events,self.levels,3,spacing=100,rests=rests,grid=self.grid)
            self.assertEqual([r['onset_ms'] for r in rows if r['selection']],want)

    def test_no_grid(self):
        empty = estimate(np.zeros((48000,1)),16000)
        self.assertEqual(select(self.events,self.levels,1),
                         select(self.events,self.levels,1,grid=empty))
        self.assertEqual(assess('silent',empty,self.grid)['hits'],0)

    def test_double_tempo_counts_extra_beats(self):
        pred = dict(nominal(2000,240),alternative_bpm=120,contrast=4)
        result = assess('double',pred,self.grid)
        self.assertEqual(result['hits'],4)
        self.assertEqual(result['estimated'],8)
        self.assertAlmostEqual(result['f1'],2/3,places=6)
