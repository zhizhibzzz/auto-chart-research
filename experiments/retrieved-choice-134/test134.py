import unittest
from score134 import direction,measures,mirror,difference,reduce_groups,interpret,VALUES,SCORE,F

class Test(unittest.TestCase):
    def setUp(self):
        self.order={'near':[0,8,9],'context':[8,0,9],'inside':[9,8,0]}
    def test_dir(self):
        self.assertEqual(direction(1,0,1),'reverse')
        self.assertEqual(direction(0,0,1),'same')
        self.assertEqual(direction(0,0,0),'tie')
    def test_missing(self):
        z,m=measures(4,self.order,{0:'same',9:'tie'})
        self.assertEqual(z['context'],F(1,2))
        self.assertEqual(interpret(z)['context_conditional'],None)
        self.assertEqual(z['all'],F(2,3))
        self.assertEqual(z['only_near'],-F(1,2))
        self.assertEqual(m['mirror'],1)
    def test_mirror(self):
        self.assertEqual(mirror(4,self.order),0)
        self.assertIsNone(mirror(0,self.order))
    def test_closure(self):
        for x in VALUES:
            for y in VALUES:
                self.assertEqual(sum(difference(x,y).values()),SCORE[x]-SCORE[y])
    def test_weights(self):
        _,s=reduce_groups({('a',0,1):{'v':1},('a',0,2):{'v':1},('a',1,1):{'v':0}})
        self.assertEqual(s['a']['v'],F(1,2))
