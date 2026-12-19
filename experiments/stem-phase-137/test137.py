import unittest
from measure137 import phasor,measure,np
from score137 import delta,vote,score,F
class Test(unittest.TestCase):
    def test_zero(self):
        self.assertIsNone(phasor(np.zeros(512),1))
    def test_angle(self):
        x=np.zeros(512)
        x[15::64]=3
        for k in [1,2]:
            self.assertAlmostEqual(phasor(x,k)[3],k*15.5/64)
    def test_wrap(self):
        self.assertAlmostEqual(delta(.01,.99),.02)
        self.assertEqual(delta(0,.5),-.5)
    def test_tie(self):
        self.assertEqual(vote(.25,.25+9e-13),F(1,2))
        self.assertEqual(vote(.25,.25+2e-12),0)
    def test_threshold(self):
        r=dict(T=400,k=1,z=[[0,0,.05,t] for t in (0,.25,.22)])
        self.assertEqual(score(r)['status'],'conflict')
        self.assertEqual(score(r)['B'],1)
        r['z'][0][2]=.04999
        self.assertEqual(score(r)['status'],'weak')
    def test_boundary(self):
        s=dict(period_ms=400,duration_ms=7000,song='test')
        z=list(measure(s,np.ones((1300,3))))
        self.assertEqual(len(z),4)
        self.assertIsNone(z[0]['z'])
        self.assertEqual(score(z[-1])['status'],'weak')
