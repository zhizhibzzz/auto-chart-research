"""Compare time-only and joint time/family agreement without chart inputs to selection."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

from listening import BAR, RATE, load_archive, render
from pick_audio import select
from reproduce import write_csv
from voice_audio import NAMES, predict
from voice_study import family


def reference(chart):
    ref = defaultdict(list)
    for t,f,p in chart:
        if p:
            ref[(t-BAR)*1000/RATE].append(family(f))
    return ref


def nearest(times, at):
    i = bisect_left(times,at)
    candidates = times[max(0,i-1):i+1]
    if candidates:
        t = min(candidates,key=lambda v: abs(v-at))
        if abs(t-at)<=25:
            return t
    return None


def measure(chart, rows):
    ref = reference(chart)
    times = sorted(ref)
    picks = [r for r in rows if r['selection']]
    tail = 48*BAR*1000/RATE
    results = dict(reference=len(times),covered=sum(bool(set(names)&set(NAMES)) for names in ref.values()),
                   selected=len(picks), time_hits=0, family_hits=0, single_trials=0, single_hits=0,
                   alternatives_hit=0, continued=0, tail_selected=0, tail_hits=0)
    seen = set()
    for r in picks:
        at = r['onset_ms']
        results['continued'] += r['continuation']
        results['tail_selected'] += int(at>=tail-25)
        t = nearest(times, at)
        if t is None:
            continue
        if t in seen:
            raise ValueError('Selections must be at least 60 ms apart')
        seen.add(t)
        hit = r['family'] in ref[t]
        options = {x['family'] for x in rows if abs(x['onset_ms']-at)<=25
                   and abs(x['onset_ms']-t)<=25}
        results['time_hits'] += 1
        results['family_hits'] += int(hit)
        results['alternatives_hit'] += int(bool(options.intersection(ref[t])))
        results['tail_hits'] += int(hit and t>=tail)
        if len(ref[t])==1:
            results['single_trials'] += 1
            results['single_hits'] += int(hit)
    return results


def evaluate(archive, path):
    charts, sounds = load_archive(archive)
    with np.load(path,allow_pickle=False) as z:
        model = dict(z)
    if tuple(model['names']) != NAMES:
        raise ValueError('Unexpected model classes')
    thresholds = dict(zip(NAMES,model['thresholds']))
    cache = {}
    out = []
    for key,chart in charts.items():
        signature = tuple((t,f) for t,f,_ in chart)
        if signature not in cache:
            audio = render(chart,sounds,57*BAR)[BAR:]
            events = predict(audio,RATE,model)
            cache[signature] = {(density,mode):select(events,thresholds,density*96,mode)
                                for density in (2,3,5) for mode in ('raw','relative','context')}
        for (density, mode),rows in cache[signature].items():
            out.append(dict(chart=key,density=density,mode=mode,**measure(chart,rows)))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('archive','model','output'):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    write_csv(args.output,evaluate(args.archive,args.model))
