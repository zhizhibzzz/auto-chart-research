import unittest

from focus import policies as run_policies, STRATEGIES
from rerank import MODEL
from unittest.mock import patch

def policies(rows):
    if MODEL.is_file():
        return run_policies(rows)
    # Original/tonal selection ignores the transfer score.
    with patch('focus.load_weights', return_value=[0.0] * 7):
        return run_policies(rows)

from reproduce import read_csv


def event(t, f, selected=True, rest=False):
    return dict(onset_ms=t, family=f, strength=1, selection=int(selected),
                evidence='rest' if rest else 'selected' if selected else 'spacing')


class FocusIntegration(unittest.TestCase):
    def test_rest_is_boundary(self):
        rows = [event(0,'lead'),event(100,'lead'),event(200,'lead',False,True),
                event(300,'kick'),event(300,'lead',False)]
        for picks in policies(rows).values():
            self.assertEqual([x['onset_ms'] for x in picks],[0,100,300])
            self.assertEqual([x['support'] for x in picks],[1,1,0])
            self.assertNotEqual(picks[1]['segment'],picks[2]['segment'])

    def test_sustained_vs_isolated(self):
        rows=[event(0,'kick'),event(0,'piano',False)]
        for i in range(6):
            rows.extend([event(2000+i*100,'kick'),event(2000+i*100,'piano',False)])
        plans = policies(rows)
        self.assertEqual([x['family'] for x in plans['dynamic']],['kick']+6*['piano'])
        self.assertTrue(all(x['family']=='kick' for x in plans['original']))

    def test_all_blocked(self):
        plans=policies([event(40,'piano',False,True)])
        self.assertEqual(plans,{k:[] for k in STRATEGIES})

    def test_section_totals_and_changes(self):
        for source in ('focus','focus_joint'):
            rows=read_csv(source+'.csv')
            parts=read_csv(source+'_sections.csv')
            self.assertEqual(len(rows),108)
            self.assertEqual(len(parts),756)
            for row in rows:
                chunk=[r for r in parts if all(r[k]==row[k] for k in ('chart','mode','density'))]
                self.assertEqual(len(chunk),7)
                for k in ('selected','time_hits','baseline','hits','fixed','lost','switches','net'):
                    self.assertEqual(int(row[k]),sum(int(x[k]) for x in chunk))
                self.assertEqual(int(row['net']),int(row['fixed'])-int(row['lost']))
                self.assertEqual(int(row['net']),int(row['hits'])-int(row['baseline']))

    def test_drum_control(self):
        rows=read_csv('focus_control.csv')
        self.assertEqual(len(rows),88)
        for r in rows:
            self.assertLessEqual(int(r['tonal_errors']),int(r['selected']))
            if r['mode']=='original':
                self.assertEqual(int(r['changed']),0)
