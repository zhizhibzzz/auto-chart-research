import unittest
from freeze144 import scores,counts,D,save,F
class Test(unittest.TestCase):
    def test_closed(self):
        self.assertEqual(counts(1010,[9,10,930,931,1010,1089,1115,1985,2011]),(2,2,2))
        self.assertEqual(counts(1010,[930,1010,1116]),(1,1,0))
    def test_one_to_one(self):
        self.assertEqual(counts(200,[70,120,200,305]),(2,1,1))
    def test_isolation(self):
        self.assertEqual(scores([(200,'a'),(100,'a'),(300,'b')])[0],(1,0,0,F(0)))
        self.assertEqual(scores([(200,'a')])[0],(0,0,0,F(0)))
        with self.assertRaises(ValueError):scores([(0,'a'),(0,'a')])
    def test_existing(self):
        with self.assertRaises(FileExistsError):save(D,{})
