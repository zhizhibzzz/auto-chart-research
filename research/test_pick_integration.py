import unittest

import numpy as np

from pick_audio import active_seconds, preview, select
from pick_study import nearest
from reproduce import read_csv


class SelectionIntegration(unittest.TestCase):
    def test_rests_clip_and_merge(self):
        self.assertAlmostEqual(active_seconds(4000,1000,[(3000,6000),(500,2000),(0,1000)]),1.)
        rows = select([(0,'lead',1),(100,'lead',1),(200,'ch',.3)],{'lead':.5,'ch':.2},
                      3,rests=[(0,200)])
        self.assertEqual([r['evidence'] for r in rows],['rest','rest','selected'])

    def test_empty(self):
        self.assertEqual(select([],{}, 20), [])
        rows = select([(100,'lead',.4)],{'lead':.2},0)
        self.assertEqual(rows[0]['selection'],0)

    def test_preview_is_bounded_and_time_aligned(self):
        pcm = np.full((16000,2),.1)
        out = preview(pcm,16000,[dict(onset_ms=200,selection=1),dict(onset_ms=999,selection=1)])
        self.assertEqual(out.shape,pcm.shape)
        self.assertTrue(np.all(out[:3200]==pcm[:3200]))
        self.assertTrue(np.any(out[3200:3300]!=pcm[3200:3300]))
        self.assertLessEqual(np.abs(out).max(),1)

    def test_nearest_boundary(self):
        self.assertEqual(nearest([50,90],70),50)
        self.assertEqual(nearest([50,90],71),90)
        self.assertEqual(nearest([50,90],115),90)
        self.assertIsNone(nearest([50,90],116))

    def test_score_bounds(self):
        rows = read_csv('picks.csv')
        self.assertEqual(len({(r['chart'],r['density'],r['mode']) for r in rows}),81)
        for r in rows:
            self.assertEqual(int(r['selected']),96*int(r['density']))
            self.assertTrue(int(r['family_hits'])<=int(r['alternatives_hit'])<=int(r['time_hits'])<=int(r['selected']))
            self.assertLessEqual(int(r['family_hits']),int(r['covered']))
