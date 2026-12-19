"""Audit texture boundaries independently of the decision to reduce selections."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from difficulty import align_recoveries, arrange, thin
from listening import BAR, RATE, load_archive, render
from pick_audio import preview
from pick_study import measure
from reproduce import write_csv
from structure import sections
from voice_audio import NAMES, predict


def analyze(pcm, model):
    parts = sections(pcm,RATE)
    events = predict(pcm,RATE,model)
    base,reduced,spans = arrange(pcm,RATE,events,dict(zip(NAMES,model['thresholds'])),'standard')
    adjusted = align_recoveries(spans,parts)
    return parts, spans, adjusted, dict(base=base,window=reduced,aligned=thin(base,adjusted))


def evaluate(archive,detector,out,listen):
    charts,sounds = load_archive(archive)
    with np.load(detector,allow_pickle=False) as z:
        model = dict(z)
    if tuple(model['names'])!=NAMES:
        raise ValueError('Unexpected detector')
    cache = {}
    blocks,metrics,contexts = [],[],[]
    for key,chart in charts.items():
        sig = tuple((t,f) for t,f,_ in chart)
        if sig not in cache:
            cache[sig] = analyze(render(chart,sounds,57*BAR)[BAR:],model)
        parts,spans,adjusted,plans = cache[sig]
        blocks.extend(dict(chart=key,**r) for r in parts)
        for method,rows in plans.items():
            m = measure(chart,rows)
            metrics.append(dict(chart=key,method=method,selected=m['selected'],
                                time_hits=m['time_hits'],family_hits=m['family_hits'],
                                tail_selected=m['tail_selected'],tail_hits=m['tail_hits']))
    full = render(charts['7KA'],sounds,57*BAR)[BAR:]
    for bars in (10,12,14,16,24,32,56):
        pcm = full[-bars*BAR:]
        parts,spans,adjusted,plans = analyze(pcm,model)
        offset = (56-bars)*BAR*1000/RATE
        target = 48*BAR*1000/RATE
        def closest(items):
            options = [round(x['start_ms']+offset) for x in items
                       if abs(x['start_ms']+offset-target)<=2000]
            return min(options,key=lambda t:abs(t-target)) if options else ''
        boundary = closest(parts[1:])
        contexts.append(dict(bars=bars,boundary_ms=boundary,
                             error_ms=round(boundary-target,2) if boundary!='' else '',
                             window_ms=closest(spans),aligned_ms=closest(adjusted)))
        if bars==56 and listen:
            listen.mkdir(exist_ok=True,parents=True)
            normalized = full*.65/np.max(np.abs(full))
            for name,rows in plans.items():
                sf.write(listen/(name+'.wav'),preview(normalized,RATE,rows)[-24*RATE:],RATE)
    write_csv(out/'structure.csv',blocks)
    write_csv(out/'structure_scores.csv',metrics)
    write_csv(out/'structure_context.csv',contexts)


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    for key in ('archive','detector','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--listen',type=Path)
    args=cli.parse_args()
    evaluate(args.archive,args.detector,args.out,args.listen)
