import unittest
from build145 import D,F,save,extract
class Test(unittest.TestCase):
    def test_edges(self):
        z=extract([(i,'a') for i in [-2001,-2000,-80,-79,0,79,80,2000,2001]]+[(100,'b')])
        self.assertEqual(z[0,'a']['all_n'],4)
        self.assertEqual(z[0,'a']['all_N'],5)
        self.assertEqual(z[0,'a']['all'],F(4*10-9*5,60))
        self.assertEqual(z[0,'a']['past_n'],2)
        self.assertEqual(z[0,'a']['future_n'],1)
    def test_edges25(self):
        z=extract([(0,'a'),(25,'b'),(51,'c'),(190,'a'),(190,'b')])
        self.assertEqual([r['isolated'] for r in z.values()],[0,0,1,0,0])
        self.assertEqual(z[190,'a']['solo'],0)
        self.assertEqual(z[190,'a']['solo_N'],1)
    def test_empty(self):
        self.assertEqual(extract([(0,'a'),(0,'b')])[0,'a']['solo'],0)
        self.assertEqual(extract([(5,'a')])[5,'a']['stack'],0)
        with self.assertRaises(ValueError):extract([(0,'a')]*2)
    def test_overwrite(self):
        with self.assertRaises(FileExistsError):save(D,{})
