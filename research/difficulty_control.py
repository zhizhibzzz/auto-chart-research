"""Evaluate false recovery triggers on the independent Groove test recordings."""
import argparse
from pathlib import Path

import numpy as np

from difficulty import arrange
from groove_data import verify
from groove_eval import recording
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, predict


def control(root,detector):
    with np.load(detector,allow_pickle=False) as f:
        model = dict(f)
    thresholds = dict(zip(NAMES,model['thresholds']))
    out = []
    for r in verify(root,True):
        if r['split']!='test':
            continue
        pcm,rate,ref = recording(root,r)
        events = predict(pcm,rate,model)
        base,after,spans = arrange(pcm,rate,events,thresholds,'standard')
        def count(rows):
            return sum(matches([x['onset_ms'] for x in rows if x['selection'] and x['family']==name],
                               times,25) for name,times in ref.items())
        out.append(dict(track=r['id'],intervals=len(spans),before=sum(x['selection'] for x in base),
                        after=sum(x['selection'] for x in after),hits_before=count(base),
                        hits_after=count(after)))
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for field in ('root','detector','output'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    write_csv(args.output,control(args.root,args.detector))
