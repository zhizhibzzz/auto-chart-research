import unittest
from collections import Counter
from rerank import MODES, MODEL, load_weights as read_weights, rerank

def load_weights():
    # The anchor and spacing checks do not depend on a trained ranking vector.
    return read_weights() if MODEL.exists() else [0.0] * 7

from reproduce import read_csv


def event(t,name,selected=False,rest=False):
    return dict(onset_ms=t,family=name,selection=int(selected),strength=1.,
                evidence='rest' if rest else 'selected' if selected else 'spacing')


class RerankTests(unittest.TestCase):
    def test_immutable_anchor_and_rest_exclusion(self):
        rows=[event(0,'lead',rest=True),event(10,'kick',True),event(35,'bass'),
              event(36,'piano'),event(70,'ch',True)]
        for mode in MODES:
            picks=rerank(rows,load_weights(),mode)
            self.assertEqual([r['onset_ms'] for r in picks],[10,70])
            self.assertEqual([r['choices'] for r in picks],[2,1])
            self.assertNotIn('lead',picks[0]['candidates'])
        tonal=rerank(rows,load_weights(),'tonal')
        self.assertEqual(tonal[0]['family'],'bass')
        self.assertEqual(tonal[0]['detected_ms'],35)

    def test_no_picks(self):
        self.assertEqual(rerank([event(10,'lead')],load_weights()),[])

    def test_metrics(self):
        rows=read_csv('rerank_eval.csv')
        self.assertEqual(len(rows),27*len(MODES))
        self.assertEqual(len({(r['chart'],r['density'],r['mode']) for r in rows}),len(rows))
        for r in rows:
            self.assertEqual(int(r['net']),int(r['fixed'])-int(r['lost']))
            self.assertEqual(int(r['hits']),int(r['baseline'])+int(r['net']))
            self.assertLessEqual(int(r['hits']),int(r['available']))
            if r['mode']=='original':
                self.assertEqual(int(r['changed']),0)

    def test_case_breakdown(self):
        rows=[r for r in read_csv('rerank_cases.csv') if r['mode']=='original']
        self.assertEqual(len(rows),48)
        self.assertEqual(sum(r['original']=='oh' and r['reference']=='piano' for r in rows),26)
        self.assertEqual(Counter((int(r['bar'])-1)//8 for r in rows),{0:1,1:8,3:19,4:13,5:7})
