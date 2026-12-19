import unittest
from score144 import M,F,mean,win,reversal,unique,aggregate
def row(c,t,side,x):
    return dict(group='g',chart=c,frame=t,a='a',b='b',size=1,families='a|b',side=side,both=1,
                **{m:0 if m=='fixed' else x for m in M})
class Test(unittest.TestCase):
    def test_reversal(self):
        x=row('a',10,1,1);y=row('a',2,0,-1)
        self.assertEqual(reversal(x,y,'bridge'),(1,0,1))
        self.assertEqual(reversal(y,x,'bridge'),(0,0,0))
        self.assertEqual(reversal(x,x,'bridge'),(F(1,2),1,0))
        self.assertEqual(unique(x,y),unique(y,x))
    def test_reuse(self):
        data=[row(c,t,s^rev,x) for c,rev in [('a',0),('b',1)] for t,s,x in [(1,1,1),(2,0,-1)]]
        z,_=aggregate(data,False)
        self.assertEqual((z['unique'],z['covered']),(1,2))
        self.assertEqual(z['metrics'][0]['dedup'],F(1,2))
    def test_empty(self):
        z,_=aggregate([],False)
        self.assertIsNone(z['metrics'][0]['score'])
        self.assertIsNone(mean([]))
