import unittest
from score145_v2 import dedup,base,F
class Test(unittest.TestCase):
    def test_keys(self):
        def row(t,u,x):return dict(group='G',frame_a=t,frame_b=u,a='a',b='b',solo_both=x)
        self.assertEqual(dedup([row(10,20,1),row(20,10,0),row(30,40,1)],'solo'),F(3,4))
    def test_role(self):
        self.assertEqual(base.reversal({'solo':2},{'solo':1},'solo'),(1,0,0))
        self.assertEqual(base.reversal({'solo':1},{'solo':-2},'solo'),(1,0,1))
        self.assertEqual(base.reversal({'solo':0},{'solo':0},'solo'),(F(1,2),1,0))
