import unittest,io
from freeze142 import D,s,extract,np
class Test(unittest.TestCase):
    def test_profiles(self):
        x=np.random.default_rng(0).normal(0,.1,(80000,2)).astype('f')
        item,b=extract(x,16000)
        z=np.load(io.BytesIO(b))
        v=item['paths']
        for m,seqs in v.items():
            for level,path in seqs.items():
                n,g=s.PROFILES[level if m!='fixed' else 'standard']
                self.assertEqual(len(path),5*n)
                self.assertTrue(np.all(np.diff(path)>=g))
                self.assertTrue(set(path)<=set(z['times']))
        self.assertEqual(v['fixed']['dense'],z['link'].tolist())
        self.assertEqual(v['flux']['standard'],z['F'].tolist())
    def test_overwrite(self):
        with self.assertRaises(FileExistsError): s.save(D,{})
