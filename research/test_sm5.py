import unittest

from sm5_data import charts,timeline
from reproduce import read_csv


class Timing(unittest.TestCase):
    def test_override_and_segments(self):
        text = """#OFFSET:0;#BPMS:0=60;
        #NOTEDATA:;#STEPSTYPE:dance-double;#NOTES:11111111;
        #NOTEDATA:;#STEPSTYPE:dance-single;#DIFFICULTY:Hard;
        #OFFSET:-0.1;#BPMS:0=120
        ,2=60;#NOTES:
        1100 // chord
        200M
        3000
        M004
        ,1003;"""
        self.assertEqual(list(charts(text)),[('Hard','',[100.,600.,2100.,3100.])])

    def test_fractional_beat(self):
        ms = timeline(dict(OFFSET='0.125',BPMS='0=120,1.5=60'))
        self.assertEqual(ms(0),-125.)
        self.assertEqual(ms(2),1125.)

    def test_reject_unsupported(self):
        for change in [dict(STOPS='5=1'),dict(WARPS='4=5'),dict(DELAYS='2=1'),
                       dict(BPMS='0=0'),dict(BPMS='0=120,1=90,1=100')]:
            with self.assertRaises(ValueError):
                timeline(dict({'BPMS':'0=120','OFFSET':'0'},**change))

    def test_snapshot(self):
        rows = read_csv('sm5_timing.csv')
        self.assertEqual(len(rows),45)
        for song in ('under','mecha','spring'):
            for method in ('context','flux','pulse'):
                group = [r for r in rows if r['song']==song and r['method']==method]
                self.assertEqual(len({r['difficulty'] for r in group}),5)
                self.assertEqual(len({r['selected'] for r in group}),1)
                for r in group:
                    self.assertEqual(r['split'],'test')
                    self.assertLessEqual(int(r['hits25']),int(r['hits50']))
                    self.assertLessEqual(int(r['hits50']),min(int(r['selected']),int(r['reference'])))
                    for tol in ('25','50'):
                        self.assertAlmostEqual(float(r['f1_'+tol]),2*int(r['hits'+tol])/
                                               (int(r['selected'])+int(r['reference'])),places=5)
