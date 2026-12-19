import unittest,itertools
from build130 import solve,MODES,read,table,rows,ROOT
from evaluate130 import sections,quality,paired,F

class Vote(unittest.TestCase):
    def test_exhaust(self):
        for seq in itertools.product([(56,68),(68,56),(59,60),(61,62)],repeat=4):
            for m in MODES[1:]:
                def cost(path):
                    v=0
                    for i,(a,b) in enumerate(zip(seq,path)):
                        if a!=b:
                            duplicate=i and a==seq[i-1]
                            v+=1 if m=='uniform' else (int(m=='repeat') if duplicate and m!='base' else 5)
                        if i: v+=sum(min(30,abs(5*(j-k))) for j,k in zip(path[i-1],b))
                    return v,path
                self.assertEqual(solve(seq,m),min(itertools.product(*[(a,a[::-1]) for a in seq]),key=cost))
    def test_tie(self):
        for m in MODES[1:]:
            self.assertEqual(solve(((62,60),(60,62)),m),((60,62),)*2)
    def test_no_evidence(self):
        a=['DDDDD','SSSSSS','DDDDD','DDDDDD','SSSSS','WWWWWW']
        b=[r.translate(str.maketrans('SD','DS')) for r in a]
        self.assertEqual(paired(a,b),(0,0))
    def test_grid(self):
        self.assertEqual(sections([2119,2120,2220,2221])[8],[1,2])
    def test_success(self):
        a=['DDDSS','DDDDSS']*3
        self.assertEqual(quality(a,a)['complete'],1)
        a[1]='DDDSSS'
        self.assertEqual(quality(a,a)['complete'],0)
        self.assertEqual(paired(a,a),(F(11,20),0))
    def test_risk(self):
        a=['SSSSS','SSSSSS','WWWWW','DDDDDD','SSSSS','SSSSSS']
        self.assertEqual(quality(a,a)['risk'],1)
        a[0]='WSSSS'
        self.assertEqual(quality(a,a)['risk'],0)
    def test_serialization(self):
        r=[dict(case='x,y',D='1/7')]
        self.assertEqual(list(rows(table(r))),r)
    def test_integrity(self):
        with self.assertRaises(ValueError): read(ROOT/'plan.md','0'*64)
