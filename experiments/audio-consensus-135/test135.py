import unittest
from build135 import rank,priorities,strength,cell
from score135 import trial,F,mean

class Test(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(rank([9,2,2,6]),[7,2,2,5])
    def test_time(self):
        self.assertEqual(cell(0,0,300,2.5),1)
        self.assertEqual(cell(1,6,300,0),270)
    def test_meter(self):
        self.assertEqual([strength(k) for k in [0,6,3,1,12]],[3,2,1,0,3])
        self.assertGreater(priorities(1,1,1,0)['meter_consensus'],priorities(95,95,95,6)['meter_consensus'])
    def test_transitions(self):
        a=priorities(4,9,1,1)
        b=priorities(5,8,2,2)
        r=trial(a,b)
        self.assertEqual((r['gain'],r['create_tie'],r['correct']),(F(1,2),1,0))
        self.assertEqual(trial(b,a)['loss'],F(1,2))
    def test_weight(self):
        self.assertEqual(mean([mean([{'x':1}]*3),mean([{'x':0}])])['x'],F(1,2))
