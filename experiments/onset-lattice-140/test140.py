from build140 import solve,grid,evidence,acoustic,normalize,np
import unittest,random,itertools
class Test(unittest.TestCase):
    def test_static(self):
        self.assertFalse(acoustic(np.zeros((4000,2)),16000).any())
        self.assertFalse(normalize(np.zeros((8,3))).any())
    def test_shape(self):
        x=np.zeros((50,2))
        x[21:,0]=4
        x[21,1]=3
        np.testing.assert_allclose(evidence(x)[20],[4,7,4])
        self.assertFalse(evidence(x)[:12].any())
    def test_edge(self):
        self.assertEqual(grid(0,10),[0,5])
        self.assertEqual(grid(50,95),list(range(5,95,5)))
    def test_overlap(self):
        x=np.random.default_rng(141).normal(size=(80000,2))
        a=acoustic(x,16000)
        for i in [503,512,520]:
            np.testing.assert_allclose(a[i],acoustic(x[(i-30)*80:(i+30)*80],16000)[30],atol=1e-12)
    def test_ties(self):
        self.assertEqual(solve([30],[[20,30,40]],[[1,0,1]])[-1],(20,))
        self.assertEqual(solve([30],[[20,30,40]],[[1,1,1]])[-1],(30,))
    def test_exhaust(self):
        anchors=[50,155,300,400]
        ts=[[a-30,a,a+30] for a in anchors]
        rng=random.Random(140)
        for _ in range(150):
            weights=[[rng.randrange(4) for t in ls] for ls in ts]
            def score(seq):
                return (-sum(w[a.index(z)] for w,a,z in zip(weights,ts,seq)),sum(t!=v for t,v in zip(seq,anchors)),
                        sum(abs(t-v) for t,v in zip(seq,anchors)),seq)
            best=min(score(v) for v in itertools.product(*ts) if min(np.diff(v))>=100)
            self.assertEqual(solve(anchors,ts,weights),best)
