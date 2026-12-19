import unittest

from groove_data import TEST, TRAIN
from groove_summary import summary
from reproduce import read_csv


class GrooveStudy(unittest.TestCase):
    def test_manifest_split(self):
        manifest = read_csv('groove_sources.csv')
        self.assertEqual([r['id'] for r in manifest], list(TRAIN+TEST))
        for field in ('audio_filename_sha256', 'midi_filename_sha256'):
            self.assertEqual(len({r[field] for r in manifest}), 12)

    def test_grid_and_reference_counts(self):
        rows = read_csv('groove_eval.csv')
        tracks = set(TEST) | {'overlay/'+x for x in TEST} | {'FirstTime7KA'}
        self.assertEqual(len(rows), len(tracks)*3*7*2)
        self.assertEqual({r['track'] for r in rows}, tracks)
        seen = set()
        refs = {}
        for r in rows:
            key = (r['track'], r['family'], r['method'], r['tolerance_ms'])
            self.assertNotIn(key, seen)
            seen.add(key)
            n, p, h = (int(r[k]) for k in ('reference','predicted','hits'))
            self.assertEqual(refs.setdefault(key[:2], n), n)
            self.assertTrue(0 <= h <= min(n,p))
            self.assertEqual(p-h, int(r['false_positive']))
        for source, method, family, n, p, h, f1 in summary(rows):
            if source == 'drums' and family == 'tonal':
                self.assertEqual((n,h), (0,0))
            if source == 'overlay' and family == 'tonal':
                self.assertEqual(n,708)

    def test_original_model_matches_previous_study(self):
        old = {(r['family'], r['tolerance_ms']): r for r in read_csv('first_time_voices.csv')
               if r['bank']=='all' and r['mix']=='clean'}
        for r in read_csv('groove_eval.csv'):
            if r['track']=='FirstTime7KA' and r['method']=='frozen':
                expected = old[r['family'],r['tolerance_ms']]
                for k in ('reference','predicted','hits'):
                    self.assertEqual(r[k], expected[k])
