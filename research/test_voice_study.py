"""Audit generated evaluation tables independently of training."""
import unittest

from reproduce import read_csv


class StudyTests(unittest.TestCase):
    def test_reference_and_matching(self):
        counts = dict(bass=87, piano=237, lead=384, kick=143, snare=65, oh=159, ch=508)
        rows = read_csv('first_time_voices.csv')
        keys = {(r['bank'], r['mix'], r['family'], r['tolerance_ms']) for r in rows}
        self.assertEqual(len(keys), 84)
        self.assertEqual(len(rows), len(keys))
        for row in rows:
            n, p, h = (int(row[k]) for k in ('reference', 'predicted', 'hits'))
            self.assertEqual(n, counts[row['family']])
            self.assertTrue(0 <= h <= min(n, p))
            self.assertEqual(round(2*h/(n+p), 5), float(row['f1']))

    def test_intervention_grid(self):
        rows = read_csv('voice_probe.csv')
        self.assertEqual(len(rows), 330)
        for key, families, n in [('7KN', {'lead','oh','ch'}, 6), ('7KA', {'piano','bass'}, 43)]:
            grid = [r for r in rows if r['chart'] == key]
            times = {r['time_ms'] for r in grid}
            self.assertEqual(len(times), n)
            self.assertEqual({(r['time_ms'], r['removed'], r['family']) for r in grid},
                             {(t, a, b) for t in times for a in families | {'none'} for b in families})
            for r in grid:
                self.assertEqual(int(r['present']), r['removed'] != r['family'])
                self.assertEqual(int(r['detected']), r['family'] in r['nearby'].split())
