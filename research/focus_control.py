"""Negative control: pure drums contain no tonal target families."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from focus import policies
from groove_data import verify
from pick_audio import analyze
from reproduce import write_csv
from rerank import TONAL


def control(root, detectors):
    records = verify(root,True)
    totals = []
    for detector in detectors:
        with np.load(detector,allow_pickle=False) as f:
            model = dict(f)
        for r in records:
            if r['split']!='test':
                continue
            pcm,rate = sf.read(root/r['audio_filename'],always_2d=True)
            rows = analyze(pcm,rate,model,3,'context')
            for mode,picks in policies(rows).items():
                totals.append(dict(model=detector.stem,track=r['id'],mode=mode,selected=len(picks),
                                   tonal_errors=sum(p['family'] in TONAL for p in picks),
                                   changed=sum(p['changed'] for p in picks)))
    return totals


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('models',type=Path,nargs='+')
    args = parser.parse_args()
    write_csv(args.output,control(args.root,args.models))
