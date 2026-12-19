import unittest,inspect
from build132 import graph,locate
from score132 import query,mean,F

class Test(unittest.TestCase):
    def test_half(self):
        self.assertEqual([locate(v,120,0) for v in [4,5,475,-6]],[(0,0),(0,1),(1,0),(-1,47)])
    def test_collision(self):
        g=graph([0,2,20,480,970,980],120,0,1200)
        self.assertEqual(g['counts'],dict(collision=1,singleton=1,partial=1,nonempty=3,usable=0))
    def test_distance(self):
        r=graph([0,10,1440,1450,1920,1930,1940,2400,2410],120,0,3000)
        self.assertEqual(r['records'][0],[0,0,1,[[7,8]],[[4,5]],[]])
        self.assertEqual(list(inspect.signature(graph).parameters),['high','T','phase','duration'])
    def test_opposite(self):
        r=[0,0,1,[[2,3]],[[4,5]],[]]
        y=[1,0,0,1,1,0]
        self.assertEqual(query(r,y,'main')[1]['gap'],-1)
        self.assertEqual(query(r,y,'density')[0],'no_control')
        self.assertEqual(query(r,[1]*6,'main')[0],'no_choice')
        y[-1]=1
        self.assertEqual(query(r,y,'neutral')[1]['gap'],F(-1,2))
    def test_missing(self):
        self.assertEqual(query([0,0,1,[],[],[]],[0,1],'main'),('neither',None))
    def test_weight(self):
        self.assertEqual(mean([mean([1,0]),mean([1])]),F(3,4))
        self.assertIsNone(mean([]))
