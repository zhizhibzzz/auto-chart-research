import unittest
from groove_data import EXTRA_TRAIN, EXTRA_TEST, TRAIN, TEST
from reproduce import read_csv
from voice_runs import annotate, link_quality, runs


class RunTests(unittest.TestCase):
    def test_interleaving_and_exact_boundary(self):
        rows = annotate([(600,'a',1), (200,'b',2), (100,'a',1), (1101,'a',.4)])
        self.assertEqual([r['run_id'] for r in rows], [1,2,1,3])
        self.assertEqual([r['length'] for r in rows], [2,1,2,1])
        self.assertEqual(rows[2]['position'], 2)

    def test_empty(self):
        self.assertEqual(runs([]), [])
        self.assertEqual(link_quality([], []), (0,0,0))

    def test_skipped_event_is_not_a_link(self):
        self.assertEqual(link_quality([100, 300], [100, 200, 300]), (2,1,0))
        self.assertEqual(link_quality([100, 200, 300], [100, 300]), (1,2,0))
        self.assertEqual(link_quality([75, 225], [100, 200]), (1,1,1))
        self.assertEqual(link_quality([75, 226], [100, 200]), (1,1,0))

    def test_disjoint_drummers(self):
        train = {r.split('/')[0] for r in TRAIN+EXTRA_TRAIN}
        test = {r.split('/')[0] for r in TEST+EXTRA_TEST}
        self.assertFalse(train & test)
        self.assertEqual(len(set(TRAIN+EXTRA_TRAIN+TEST+EXTRA_TEST)), 21)

    def test_reference_counts(self):
        rows = read_csv('hat_eval.csv')
        self.assertEqual(len(rows), 72)
        for method in ('joint','adapted','cautious'):
            for group, total in [('previous',14),('extra',72),('original',159)]:
                subset = [r for r in rows if r['method']==method and r['group']==group and r['tolerance_ms']=='25']
                self.assertEqual(sum(int(r['reference']) for r in subset), total)
                for r in subset:
                    self.assertEqual(int(r['false_positive']),int(r['predicted'])-int(r['hits']))

    def test_baseline_agrees(self):
        old = {(r['track'],r['tolerance_ms']):r for r in read_csv('groove_eval.csv')
               if r['method']=='joint' and r['family']=='oh'}
        for r in read_csv('hat_eval.csv'):
            if r['group']!='extra' and r['method']=='joint':
                for field in ('reference','predicted','hits'):
                    self.assertEqual(r[field],old[r['track'],r['tolerance_ms']][field])
