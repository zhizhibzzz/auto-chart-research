import unittest
from freeze143 import D,layer,context,np,infer,sk
class Test(unittest.TestCase):
    def test_phase(self):
        t=np.array([0,25,75,100,125,126,200])
        x=np.array([1,6,8,9,3,18,2])
        a,b=context(t,x,200)
        self.assertEqual(a[0],2/8)
        self.assertEqual(b[0],9/8)
        self.assertEqual(b[6],9/8)
        self.assertEqual(context(np.array([100]),np.array([2]),25).sum(),0)
    def test_layer(self):
        self.assertEqual(layer(500,2),500)
        self.assertEqual(layer(500,5),250)
        self.assertEqual(layer(250,2),500)
        self.assertIsNone(layer(None,2))
    def test_fallback(self):
        paths,_,_=infer(np.arange(0,1000,50),np.ones(20),None,16000,16000)
        for v in paths.values():self.assertEqual(paths['flux'],v)
    def test_conflicts_negative(self):
        self.assertEqual(sk.upstream.pick_audio.choose([0,50,150],['a']*3,[-2,-1,-5],2,0,150),[0,2])
    def test_nooverwrite(self):
        with self.assertRaises(FileExistsError):sk.save(D,{})
