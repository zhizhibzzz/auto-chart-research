import tempfile
import unittest
from pathlib import Path
import numpy as np
from attack_delay import offsets,synthetic
from muldjord import external
from target_frames import shift,labels,stats,solve,normalize,infer


class FrameTest(unittest.TestCase):
    def test_no_wrap(self):
        x = np.arange(1,5)
        for k,expected in [(1,[0,1,2,3]),(-2,[3,4,0,0]),(0,x),(4,[0]*4),(-5,[0]*4)]:
            np.testing.assert_array_equal(shift(x,k),expected)

    def test_closed_window(self):
        np.testing.assert_array_equal(labels(8,[35]),[0,1,1,1,1,1,1,0])

    def test_chunked_fit(self):
        rng = np.random.default_rng(127)
        x = rng.normal(size=(200,8))
        x[:,1] = 1
        y = rng.random(200)
        mu,w = solve([stats(x[:67],y[:67]),stats(x[67:],y[67:])])
        z = (x-x.mean(0))/x.std(0).clip(.001)
        expected = z@np.linalg.solve(z.T@z+2*np.eye(8),z.T@(y-y.mean()))
        np.testing.assert_allclose((x-mu)@w,expected,atol=1e-10)

    def test_normalize(self):
        self.assertAlmostEqual(np.mean(normalize(np.arange(5.),.7)**2),.49)
        with self.assertRaises(ValueError):
            normalize(np.zeros(5),1)

    def test_offsets(self):
        env = np.zeros(100)
        env[25] = 1
        np.testing.assert_array_equal(offsets(env,[1,100,130,180,380,500]),[30,0,-50])

    def test_known_attacks(self):
        for r in synthetic():
            self.assertEqual((r['usable'],r['early'],r['late']),(100,0,0))

    def test_bad_source(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'wrong'
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                next(external(p))

    def test_audio_only(self):
        from voice_audio import features
        pcm = np.random.default_rng(7).normal(size=(32000,2))
        dim = features(pcm,16000).shape[1]
        paths,_ = infer(pcm,16000,{'m':(np.zeros(dim),np.ones(dim))})
        self.assertEqual(set(paths),{'m_sparse','m','flux'})
        for pool,picks in paths.values():
            self.assertEqual(len(picks),6)
            self.assertTrue(set(picks)<=set(pool))
            self.assertTrue(np.all(np.diff(picks)>=100))
