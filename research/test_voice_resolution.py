import unittest

from voice_path import resolve
from voice_path_study import compare


def row(t,name,value,selected=0,reason='budget'):
    return dict(onset_ms=str(t),family=name,strength=str(value),
                selection=str(selected),evidence=reason)


class VoiceResolution(unittest.TestCase):
    def test_continuity_and_anchor(self):
        rows = [row(100,'kick',1,1),row(175,'kick',.9),row(200,'lead',1,1)]
        self.assertEqual(resolve(rows,0)[1]['family'],'lead')
        choice = resolve(rows)[1]
        self.assertEqual((choice['family'],choice['onset_ms'],choice['detected_ms']),
                         ('kick',200,175))
        rows[1]['onset_ms']='174'
        self.assertEqual(resolve(rows)[1]['family'],'lead')

    def test_rest_breaks_continuity_and_cannot_supply_candidates(self):
        rows = [row(100,'kick',1,1),row(180,'bass',10,reason='rest'),
                row(200,'lead',1,1),row(210,'kick',.9)]
        choice = resolve(rows)[1]
        self.assertEqual((choice['family'],choice['choices']),('lead',2))

    def test_no_anchors(self):
        self.assertEqual(resolve([row(100,'kick',1)]),[])

    def test_reference_time_attribution(self):
        ref = {100:['oh'],200:['lead','bass'],300:['kick'],400:['piano'],500:['snare']}
        before = {90:'oh',200:'kick',300:'kick',480:'snare'}
        after = {110:'lead',220:'bass',400:'piano',520:'snare'}
        self.assertEqual(compare(ref,before,after),dict(time_hits=4,family_hits=3,
            previous_hits=3,gained_times=1,lost_times=1,added_correct=1,removed_correct=1,
            corrected=1,spoiled=1))

class SnapshotIntegrity(unittest.TestCase):
    def test_previous_baselines_and_decomposition(self):
        from reproduce import read_csv
        for suffix,source,key,n in [('', 'pulse_picks.csv','chart',9),
                                    ('_drums','pulse_drums.csv','track',11)]:
            old = {(r[key],r['profile'],r['mode']):r for r in read_csv(source)}
            rows = read_csv('voice_path'+suffix+'.csv')
            index = {(r[key],r['profile'],r['mode'],r['method']):r for r in rows}
            self.assertEqual(len(index),len(rows))
            self.assertEqual(len(rows),n*3*2*4)
            for (track,p,m,method),r in index.items():
                prior = old[track,p,m]
                self.assertEqual(r['selected'],prior['selected'])
                if method=='context':
                    self.assertEqual(r['family_hits'],prior['family_hits'])
                if key=='chart':
                    base = old[track,p,'base']
                    self.assertEqual(r['previous_hits'],base['family_hits'])
                    self.assertEqual(int(r['time_hits'])-int(base['time_hits']),
                                     int(r['gained_times'])-int(r['lost_times']))
                    self.assertEqual(int(r['family_hits'])-int(r['previous_hits']),
                                     int(r['added_correct'])-int(r['removed_correct'])
                                     +int(r['corrected'])-int(r['spoiled']))
                    partner = 'context' if method in ('fixed','context') else 'relative'
                    self.assertEqual(r['time_hits'],index[track,p,m,partner]['time_hits'])
