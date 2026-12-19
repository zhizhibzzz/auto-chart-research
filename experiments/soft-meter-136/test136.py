import unittest
from build136 import D,read,smooth,distance
from score136 import compare,avg,F
class Test(unittest.TestCase):
    def test_fold(self):
        for u in range(48): self.assertEqual(smooth(u,317.9),smooth(48-u,317.9))
        self.assertEqual(distance(18,401),200.5)
    def test_tie(self):
        q=compare((10,0,.1),(9,0,.1))
        self.assertEqual((q['soft'],q['soft_local'],q['hard_tie']),(F(1,2),1,1))
    def test_priority(self):
        q=compare((1,3,.1),(95,2,.14))
        self.assertEqual((q['hard_local'],q['soft_local']),(1,0))
    def test_weights(self):
        self.assertEqual(avg([avg([dict(a=1)]*3),dict(a=0)])['a'],F(1,2))
    def test_reject(self):
        with self.assertRaises(ValueError): read(D/'plan.md','0'*64)
