import unittest

from difficulty import align_recoveries
from reproduce import read_csv


class AlignmentTests(unittest.TestCase):
    def test_align_only_preexisting_spans(self):
        sections = [dict(start_ms=0,end_ms=5000,level_db=-9),
                    dict(start_ms=5000,end_ms=12000,level_db=-12)]
        self.assertEqual(align_recoveries([],sections),[])
        for t,expected in ((5000,5000),(7000,5000),(7001,7001),(12000,12000)):
            proposed = [dict(start_ms=t,end_ms=14000)]
            got = align_recoveries(proposed,sections)[0]
            self.assertEqual(got['start_ms'],expected)
            self.assertEqual(got['proposed_ms'],t)
            self.assertEqual(proposed[0]['start_ms'],t)
        sections[1]['level_db']=-10
        self.assertEqual(align_recoveries([dict(start_ms=5500,end_ms=7000)],sections)[0]['start_ms'],5500)

    def test_no_overlap(self):
        sections=[dict(start_ms=0,end_ms=3000,level_db=-3),
                  dict(start_ms=3000,end_ms=10000,level_db=-10)]
        spans=[dict(start_ms=2000,end_ms=4000),dict(start_ms=4500,end_ms=8000)]
        self.assertEqual(align_recoveries(spans,sections)[1]['start_ms'],4500)

    def test_baseline(self):
        previous={(r['chart'],r['mode']):r for r in read_csv('difficulty.csv') if r['profile']=='standard'}
        for r in read_csv('structure_scores.csv'):
            if r['method']=='aligned':
                continue
            old=previous[r['chart'],'spacing' if r['method']=='base' else 'recovery']
            for k in ('selected','time_hits','family_hits','tail_selected','tail_hits'):
                self.assertEqual(r[k],old[k])

    def test_no_extra_trigger(self):
        for r in read_csv('structure_context.csv'):
            self.assertEqual(bool(r['window_ms']),bool(r['aligned_ms']))
            if r['window_ms']:
                self.assertTrue(0<=int(r['window_ms'])-int(r['aligned_ms'])<=2000)

    def test_control_grid(self):
        for name in ('structure_control.csv','structure_contrast.csv','structure_later.csv'):
            rows=read_csv(name)
            self.assertEqual(len({(r['first'],r['middle']) for r in rows}),111)
            for r in rows:
                self.assertLessEqual(int(r['hits']),min(int(r['predicted']),int(r['reference'])))
                if r['kind']=='return':
                    self.assertNotEqual(r['first'].split('/')[0],r['middle'].split('/')[0])
                self.assertEqual(bool(r['returns']),r['clean']=='1')

