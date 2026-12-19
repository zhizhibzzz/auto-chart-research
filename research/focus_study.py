"""Paired diagnostics for fixed timestamps. No reference enters the selection path."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from focus import policies
from listening import BAR, RATE, load_archive, render
from pick_audio import select
from pick_study import nearest, reference
from reproduce import read_csv, write_csv
from voice_audio import NAMES, predict


def compare(picks, ref):
    times = sorted(ref)
    counts = [Counter() for _ in range(7)]
    for i,r in enumerate(picks):
        at = r['onset_ms']
        t = nearest(times,at)
        # Reference measure only for reporting, never used in inference.
        frame = round((t if t is not None else at)*RATE/1000)
        c = counts[min(6,frame//(8*BAR))]
        c['selected'] += 1
        c['changed'] += r['changed']
        c['tonal'] += r['policy']=='tonal'
        c['switches'] += int(i>0 and at-picks[i-1]['onset_ms']<=1000 and r['policy']!=picks[i-1]['policy'])
        if t is None:
            continue
        old = r['original'] in ref[t]
        new = r['family'] in ref[t] and abs(r['detected_ms']-t)<=25
        c['time_hits'] += 1
        c['baseline'] += old
        c['hits'] += new
        c['fixed'] += new and not old
        c['lost'] += old and not new
    return counts


def evaluate(archive, model_path, check_previous=True):
    charts,sounds = load_archive(archive)
    with np.load(model_path,allow_pickle=False) as f:
        model = dict(f)
    if tuple(model['names'])!=NAMES:
        raise ValueError('Unexpected detector')
    thresholds = dict(zip(NAMES,model['thresholds']))
    previous = {(r['chart'],int(r['density']),r['mode']):r for r in read_csv('rerank_eval.csv')}
    cache = {}
    totals, sections = [], []
    for key,chart in charts.items():
        sig = tuple((t,f) for t,f,_ in chart)
        if sig not in cache:
            events = predict(render(chart,sounds,57*BAR)[BAR:],RATE,model)
            cache[sig] = {}
            for d in (2,3,5):
                rows = select(events,thresholds,96*d)
                anchors = [r['onset_ms'] for r in rows if r['selection']]
                for mode,picks in policies(rows).items():
                    if [r['onset_ms'] for r in picks]!=anchors:
                        raise ValueError('Timing changed')
                    cache[sig][d,mode] = picks
        ref = reference(chart)
        for (d,mode),picks in cache[sig].items():
            counts = compare(picks,ref)
            for i,c in enumerate(counts+[sum(counts,Counter())]):
                row = dict(chart=key,density=d,mode=mode)
                for col in 'selected time_hits baseline hits fixed lost changed tonal switches'.split():
                    row[col] = c[col]
                row['net'] = c['hits']-c['baseline']
                if i<7:
                    sections.append(dict(start=1+8*i,**row))
                else:
                    if check_previous and mode in ('original','tonal'):
                        prior = previous[key,d,mode]
                        if any(row[k]!=int(prior[k]) for k in row.keys() & prior.keys() - {'density','chart','mode'}):
                            raise ValueError((row,prior))
                    totals.append(row)
    return totals,sections


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('archive','model','totals','sections'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--new-detector',action='store_true')
    args = parser.parse_args()
    full,parts = evaluate(args.archive,args.model,not args.new_detector)
    write_csv(args.totals,full)
    write_csv(args.sections,parts)
