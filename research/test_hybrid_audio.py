import unittest
from hybrid_audio import augment
from pick_audio import choose,select
from reproduce import read_csv


class Hybrid(unittest.TestCase):
    def test_unknown_no_continuity(self):
        self.assertEqual(choose([0,100,200],['unknown','unknown','kick'],[1,.95,1],2,.15),[0,2])
        rows = select([(0,'unknown',1.),(200,'unknown',1.)],{'unknown':1.},2)
        self.assertFalse(any(r['continuation'] for r in rows))

    def test_exclusion(self):
        peaks = [74,75,125,126]
        self.assertEqual(augment([(100,'kick',2.)],{},peaks,[1.,2.,2.,3.]),
                         [(74,'unknown',.5),(100,'kick',2.),(126,'unknown',1.5)])
        self.assertEqual(augment([],{},[],[]),[])

    def test_loss_accounting(self):
        for name,size in [('sm5_diagnosis.csv',45),('sm5_hybrid.csv',30)]:
            rows = read_csv(name)
            self.assertEqual(len(rows),size)
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in
                    ('uncovered50','tolerance','spacing','budget','fill','ranking','hits25')),
                    int(r['reference']))
                self.assertEqual(int(r['exact_ceiling']),int(r['hits25'])+int(r['ranking']))
