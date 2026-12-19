import itertools
import random
import unittest

from onsets import matches
from sm5_diagnosis import breakdown,ceilings


class Diagnosis(unittest.TestCase):
    def test_near_coincident_reference(self):
        row = breakdown([100,100],[97,104],[100])
        self.assertEqual(row['uncovered50'],1)
        self.assertEqual(row['hits25'],1)
        row = breakdown([90,110],[97,104],[90])
        self.assertEqual(row['spacing'],1)

    def test_distinct_losses(self):
        row = breakdown([0,50,100,300],[50,260,500],[0,100,300])
        self.assertEqual((row['uncovered50'],row['tolerance'],row['fill']),(1,1,1))
        self.assertEqual(row['ranking'],0)

    def test_close_reference_exhaustive(self):
        rng = random.Random(6712)
        for _ in range(100):
            ts = sorted(rng.sample(range(450),8))
            ref = sorted(rng.sample(range(450),10))
            best = {}
            for n in range(9):
                for path in itertools.combinations(ts,n):
                    if all(b-a>=100 for a,b in zip(path,path[1:])):
                        best[n] = max(best.get(n,0),matches(path,ref,25))
            for n,v in best.items():
                self.assertEqual(ceilings(ts,ref,n),(max(best.values()),v))
            with self.assertRaises(ValueError):
                ceilings(ts,ref,max(best)+1)
