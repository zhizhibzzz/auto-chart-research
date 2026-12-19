import unittest
from build131 import contexts,features,nearest,read,HERE,np
from score131 import wins,auc,mean,F,libraries

class Test(unittest.TestCase):
    def test_mask(self):
        x=np.arange(1000,dtype=float)
        index=np.array([500])
        y=contexts(x,index,64)
        x[453:548]=100000
        np.testing.assert_array_equal(y,contexts(x,index,64))
        x[452]=-55
        self.assertFalse(np.array_equal(y,contexts(x,index,64)))
    def test_tie_zero(self):
        a=features(np.zeros(2000),(abs(np.arange(2000)-1000)<=900),20)
        row=a[a[:,0]==1000][0]
        self.assertEqual(row[4],0)
        self.assertEqual(list(row[7:]),[120,200,280])
    def test_grid(self):
        self.assertEqual([nearest(v) for v in [-2.5,0,2.5]],[-3,0,3])
        with self.assertRaises(ValueError): contexts(np.zeros(300),np.array([79]),20)
        with self.assertRaises(ValueError): features(np.zeros(300),np.arange(300)==100,20)
    def test_far(self):
        x=np.random.default_rng(502).random(5000)
        x[3300:3701]=x[1300:1701]
        x[3500]=77
        f=features(x,abs(np.arange(5000)-2500)<2300,25)
        r=f[f[:,0]==1500][0]
        self.assertEqual(r[7],3500)
        self.assertEqual(r[5],77)
        self.assertGreaterEqual(np.min(abs(f[:,7:]-f[:,0,None])),400)
    def test_auc(self):
        self.assertEqual(wins([1,3],[2,3]),(1,1,2))
        self.assertEqual(auc((1,1,2)),F(3,8))
        self.assertEqual(mean([mean([1,1,1]),mean([0])]),F(1,2))
    def test_lock(self):
        with self.assertRaises(ValueError): read(HERE/'plan.md','0'*64)
    def test_labels(self):
        _,er=libraries()
        self.assertEqual(er.match_points([10.,34.,200.],[35.,225.])['labels'],[False,True,True])
        self.assertEqual([er.phase_bin(t,0,400) for t in [49,50,150]],[0,1,2])
