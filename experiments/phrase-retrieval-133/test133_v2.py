import unittest
from retrieve133 import vectors,ranks,np
from evaluate133 import patterns,score,F

class Test(unittest.TestCase):
    def test_zero(self):
        g=list(range(12))
        z=np.zeros((12,8))
        order=ranks(g,z,z)['5']
        self.assertEqual(order['context'],[0,1,9,10,11])
        self.assertEqual(order['near'],[1,9,0,10,11])
    def test_empty(self):
        with self.assertRaises(ValueError): ranks([1,2],None,None)
    def test_missing(self):
        x=np.zeros(1000)
        keys,a,b=vectors(x,20,0,1000)
        self.assertNotIn(0,keys)
        self.assertIn(1,keys)
        self.assertFalse(a.any() or b.any())
        x[40]=np.nan
        self.assertNotIn(1,vectors(x,20,0,1000)[0])
    def test_collision(self):
        self.assertEqual(patterns([0,2,20,480,485,960],120,0),{1:(0,1)})
    def test_rank(self):
        q=score(0,dict(near=[4,5,6,7],context=[4,6,7,5]),{0:(1,2),5:(1,2)})
        self.assertEqual((q['chance'],q['near3'],q['context3'],q['context_rank']),(F(1,4),1,0,4))
        self.assertEqual(score(0,dict(near=[4,5,6]),{0:(1,2)})['near_rank'],'')
    def test_short_only_missing(self):
        x=np.zeros(1000)
        x[200]=np.nan
        with self.assertRaisesRegex(ValueError,'short missing'): vectors(x,20,0,1000)
