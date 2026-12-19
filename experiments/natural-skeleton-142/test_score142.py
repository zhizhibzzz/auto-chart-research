import unittest
from score142 import D,save,hits,rho,blank,windows,one
class Score(unittest.TestCase):
    def test_collision(self):
        self.assertEqual(hits([25,50],[0,25],25),2)
        self.assertEqual(hits([50],[25,75],25),1)
        self.assertEqual(hits([49],[74.00001],25),0)
    def test_windows(self):
        w=windows([3999,4000,8000,12000,18000],[4000,12000],19000)
        self.assertEqual([x['pred'] for x in w],[1,1,1,1])
        self.assertEqual([x['ref'] for x in w],[0,1,0,1])
        self.assertEqual([x['area'] for x in w if not x['ref']],['edge','inner'])
        self.assertEqual(blank(w)['points'],2)
        self.assertIsNone(blank([])['rate'])
    def test_ranks(self):
        self.assertEqual(rho([1,1],[2,3]),0)
        self.assertAlmostEqual(rho([1,1,2],[1,2,2]),.5)
        self.assertEqual(one([0,4000],[0,4000],8000,[0,4000])[0]['f125'],1)
    def test_existing(self):
        with self.assertRaises(FileExistsError): save(D,{})
