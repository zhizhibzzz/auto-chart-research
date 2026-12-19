from build138 import D,read,analyze,peaks,narrow,sustain,support,local_ranks,np,pick_audio,median_filter
from evaluate138 import matched,attainable
from itertools import combinations
import unittest
class Test(unittest.TestCase):
    def test_zero(self):
        m,x=analyze(np.zeros((40000,2)),16000)
        self.assertEqual(len(x['link']),0)
        self.assertIsNone(m['period'])
    def test_sustain(self):
        x=np.zeros((45,1))
        x[21:24]=1
        self.assertFalse(sustain(x).any())
        x[21:]=1
        self.assertEqual(sustain(x)[18],1)
    def test_boundary(self):
        t=np.array([0,475,1025,1050])
        z=np.array([[1.,0],[1,0],[0,0],[1,0]])
        np.testing.assert_allclose(support(t,z,np.ones(4),1000)[0],[1/6,2/6])
        np.testing.assert_array_equal(local_ranks([2,2,5,5]),[.25,.25,.75,.75])
        np.testing.assert_array_equal(peaks(np.array([0.,1.,0]),10,1)[0],[])
    def test_overlap(self):
        x=np.random.default_rng(138).normal(size=(1051*80,2))
        y=narrow(x,16000)
        for i in (505,512,520,1019,1024):
            np.testing.assert_allclose(narrow(x[(i-25)*80:(i+26)*80],16000)[25],y[i],atol=1e-12)
    def test_gap(self):
        self.assertEqual(pick_audio.choose([0,99,100],['a']*3,[2,9,3],2,0,100),[0,2])
    def test_edges(self):
        self.assertEqual(matched([0,40,75],[25,100],25),2)
        self.assertEqual(matched([0,40],[20],25),1)
        self.assertEqual(attainable([0,75],[25,100],25,2),1)
    def test_exhaust(self):
        rng=np.random.default_rng(14)
        for _ in range(125):
            u=sorted(rng.choice(401,7,replace=False).tolist())
            y=sorted(rng.choice(401,5,replace=False).tolist())
            for w in (25,50):
                best=0
                for n in range(1,5):
                    for a in combinations(u,n):
                        if all(b-t>=100 for t,b in zip(a,a[1:])) and any(all(abs(t-b)<=w for t,b in zip(a,r)) for r in combinations(y,n)): best=n
                self.assertEqual(attainable(u,y,w,4),best)
    def test_hash(self):
        with self.assertRaises(ValueError): read(D/'plan.md','0'*64)
