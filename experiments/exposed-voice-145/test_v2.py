from test_score145 import Test
from score145_v2 import METHODS,base,split
class TestExtended(Test):
    def test_compatibility(self):
        base.M=[*METHODS,'density']
        def vote(i):
            return dict(group='g',chart='x',frame=i,families='a|b',size=1,a='a',b='b',side=i,both=1,
                        **{m:2*i-1 for m in base.M})
        result,rows=base.aggregate([vote(1),vote(0)],False)
        self.assertEqual(result['covered'],1)
        self.assertEqual(split(rows['layers'],['chart'])[0]['solo_both'],1)
del Test
