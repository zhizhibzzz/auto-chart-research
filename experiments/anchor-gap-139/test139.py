import unittest,itertools,random
from score139 import choices,solve,ratio,F

def trial(a,p,y):
    return solve(a,p,choices(a,p),y,[1]*len(p))
class Test(unittest.TestCase):
    def test_inclusive(self):
        self.assertEqual(choices([100],[54,55,100,145,146]),[[1,2,3]])
    def test_conflict(self):
        q=trial([100,200],[100,145,155,200],[0,1,1,0])
        self.assertEqual((q['L'],q['loose'],q['changed']),(0,2,0))
    def test_chain(self):
        q=trial([100,200],[100,140,200,240],[0,1,0,0])
        self.assertEqual((q['L'],q['changed'],q['abs_ms']),(1,2,80))
    def test_tie(self):
        q=trial([100],[60,100,120],[1,0,1])
        self.assertEqual(q['abs_ms'],20)
        self.assertIsNone(ratio(4,4,4))
        self.assertEqual(ratio(1,3,4),F(2,3))
    def test_exhaustive(self):
        rng=random.Random(139)
        for _ in range(250):
            a=[100,200,315,445]
            p=sorted(set(a+[rng.randrange(12,99)*5 for _ in range(11)]))
            y=[rng.randrange(2) for _ in p]
            q=trial(a,p,y)
            eligible=[[v for v in p if abs(v-t)<=45] for t in a]
            best=max((sum(y[p.index(s)] for s in seq),-sum(u!=v for u,v in zip(seq,a)),
                      -sum(abs(u-v) for u,v in zip(seq,a))) for seq in itertools.product(*eligible)
                     if min(t-s for s,t in zip(seq,seq[1:]))>=100)
            self.assertEqual(best,(q['L'],-q['changed'],-q['abs_ms']))
