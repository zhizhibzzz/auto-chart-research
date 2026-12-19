"""Matched tests for spacing constraints and optional automatic recovery."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from difficulty import PRESETS, arrange
from listening import BAR, RATE, load_archive, render
from pick_audio import preview, save, select
from pick_study import measure
from reproduce import write_csv
from voice_audio import NAMES, predict


def evaluate(archive, detector, listen=None):
    charts,sounds = load_archive(archive)
    with np.load(detector,allow_pickle=False) as z:
        model = dict(z)
    if tuple(model['names']) != NAMES:
        raise ValueError('Unexpected detector')
    thresholds = dict(zip(NAMES,model['thresholds']))
    cache = {}
    results = []
    for name,chart in charts.items():
        signature = tuple((t,f) for t,f,_ in chart)
        if signature not in cache:
            pcm = render(chart,sounds,57*BAR)[BAR:]
            events = predict(pcm,RATE,model)
            plans = {}
            for profile,(density,gap) in PRESETS.items():
                base,reduced,spans = arrange(pcm,RATE,events,thresholds,profile)
                raw = select(events,thresholds,density*96) if gap!=60 else base
                plans[profile] = (raw,base,reduced,spans)
            cache[signature] = plans
        else:
            plans = cache[signature]
        for profile,(raw,base,reduced,spans) in plans.items():
            density,gap = PRESETS[profile]
            for mode,rows in [('density',raw),('spacing',base),('recovery',reduced)]:
                m = measure(chart,rows)
                times = [r['onset_ms'] for r in rows if r['selection']]
                min_gap = min(np.diff(times)) if len(times)>1 else None
                spacing = 60 if mode=='density' else gap
                if min_gap is not None and min_gap<spacing:
                    raise ValueError('Spacing violation')
                n = m['selected']+m['reference']
                results.append(dict(chart=name,profile=profile,mode=mode,density=density,
                                    spacing=spacing,min_gap=min_gap,selected=m['selected'],
                                    reference=m['reference'],time_hits=m['time_hits'],
                                    family_hits=m['family_hits'],f1=round(2*m['family_hits']/n,6),
                                    tail_selected=m['tail_selected'],tail_hits=m['tail_hits'],
                                    intervals=' '.join(str(s['start_ms'])+'-'+str(s['end_ms'])
                                                       for s in spans) if mode=='recovery' else ''))
        if name=='7KA' and listen:
            listen.mkdir(parents=True,exist_ok=True)
            # Always use the current chart, regardless of the cache insertion order.
            full = render(chart,sounds,57*BAR)[BAR:]
            full *= .65/np.max(np.abs(full))
            sf.write(listen/'mix.wav',full[-24*RATE:],RATE)
            for profile,(_,base,reduced,_) in plans.items():
                for label,rows in [('spacing',base),('recovery',reduced)]:
                    key = profile+'-'+label
                    save(listen/(key+'.csv'),rows)
                    sf.write(listen/(key+'.wav'),preview(full,RATE,rows)[-24*RATE:],RATE)
    return results


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    for field in ('archive','detector','output'):
        cli.add_argument(field,type=Path)
    cli.add_argument('--listen',type=Path)
    args=cli.parse_args()
    write_csv(args.output,evaluate(args.archive,args.detector,args.listen))
