import unittest
from score143 import match,D,save
class Test(unittest.TestCase):
    def test_match(self):
        self.assertEqual(match([0,25],[25,50],25),{0,1})
        self.assertEqual(match([25],[0,50],25),{0})
        self.assertEqual(match([0,25],[25],25),{0})
        self.assertEqual(match([0,100],[25.1,74.99],25),set())
    def test_existing(self):
        with self.assertRaises(FileExistsError):save(D,{})
