"""Compare recovery proposals for nested excerpts ending at the same point."""
import argparse
from pathlib import Path

import numpy as np

from difficulty import arrange, recoveries
from listening import BAR, RATE, load_archive, render
from reproduce import write_csv
from voice_audio import NAMES, predict


def evaluate(archive, detector):
    chart,sounds = load_archive(archive)
    full = render(chart['7KA'],sounds,57*BAR)[BAR:]
    with np.load(detector,allow_pickle=False) as f:
        model = dict(f)
    thresholds = dict(zip(NAMES,model['thresholds']))
    full_events = predict(full,RATE,model)
    full_rows,_,_ = arrange(full,RATE,full_events,thresholds,'standard')
    out = []
    for bars in (10,12,14,16,24,32,56):
        pcm = full[-bars*BAR:]
        events = predict(pcm,RATE,model)
        base,reduced,spans = arrange(pcm,RATE,events,thresholds,'standard')
        offset=(56-bars)*BAR*1000/RATE
        tail=(bars-8)*BAR*1000/RATE-25
        def count(rows):
            return sum(r['selection'] for r in rows if r['onset_ms']>=tail)
        # Reuse full-track selected rows, then remove only earlier context.
        fixed = [dict(r,onset_ms=round(r['onset_ms']-offset)) for r in full_rows if r['onset_ms']>=offset]
        locked = recoveries(pcm,RATE,fixed,3)
        fixed_events = [(round(t-offset),f,s) for t,f,s in full_events if t>=offset]
        _,_,reselected = arrange(pcm,RATE,fixed_events,thresholds,'standard')
        def starts(proposals):
            return ' '.join(str(round(offset+s['start_ms'])) for s in proposals)
        out.append(dict(bars=bars,seconds=round(len(pcm)/RATE,3),before=count(base),after=count(reduced),
                        start_ms=starts(spans),fixed_events_ms=starts(reselected),fixed_picks_ms=starts(locked)))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('archive','detector','output'):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    write_csv(args.output,evaluate(args.archive,args.detector))
