import unittest
import numpy as np

from difficulty import arrange, recoveries, thin
from reproduce import read_csv


class RecoveryTests(unittest.TestCase):
    def test_energy_drop_and_load_required(self):
        pcm = np.ones((8000,2))
        events = [dict(onset_ms=t, family='lead', selection=1, evidence='selected')
                  for t in range(0,8000,200)]
        self.assertFalse(recoveries(pcm,1000,events,3))
        pcm[3000:] *= .35
        spans = recoveries(pcm,1000,events,3)
        self.assertEqual([(s['start_ms'],s['end_ms']) for s in spans],[(3000,8000)])
        self.assertFalse(recoveries(pcm,1000,events,6))
        self.assertFalse(recoveries(pcm,1000,[],3))

    def test_preserve_original_and_boundaries(self):
        events = [dict(onset_ms=t, family='lead', selection=1, evidence='selected')
                  for t in (0,200,300,2100,2200,2300,2400)]
        out = thin(events,[dict(start_ms=200,end_ms=2400)])
        self.assertEqual([r['onset_ms'] for r in out if r['selection']],[0,200,2200,2400])
        self.assertTrue(all(r['selection']==1 for r in events))
        self.assertEqual(out[2]['evidence'],'recovery')

    def test_manual_rest_beats_automatic(self):
        pcm = np.ones((8000,1))
        events = [(t,'kick',.5) for t in range(0,8000,100)]
        before,after,_ = arrange(pcm,1000,events,{'kick':.3},'light',[(1000,3000)])
        for rows in (before,after):
            times=[r['onset_ms'] for r in rows if r['selection']]
            self.assertEqual(len(times),12)
            self.assertTrue(all(not 1000<=t<3000 for t in times))
            self.assertTrue(all(b-a>=180 for a,b in zip(times,times[1:])))

    def test_previous_baseline_unchanged(self):
        previous = {(r['chart'],r['density']):r for r in read_csv('picks.csv') if r['mode']=='context'}
        results = read_csv('difficulty.csv')
        self.assertEqual(len(results),81)
        for r in results:
            self.assertGreaterEqual(int(r['min_gap']),int(r['spacing']))
            if r['mode']=='density':
                old = previous[r['chart'],r['density']]
                for k in ('time_hits','family_hits','tail_hits','tail_selected','selected'):
                    self.assertEqual(r[k],old[k])

    def test_fewer_notes_cannot_create_new_hits(self):
        data = {(r['chart'],r['profile'],r['mode']):r for r in read_csv('difficulty.csv')}
        for (key,profile,mode),r in data.items():
            if mode=='recovery':
                base = data[key,profile,'spacing']
                for k in ('time_hits','family_hits','selected'):
                    self.assertLessEqual(int(r[k]),int(base[k]))
