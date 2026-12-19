"""Fixed-timing ablation. Chart data only enters reference matching."""
import argparse
from pathlib import Path

import numpy as np

from listening import BAR, RATE, load_archive, render
from pick_audio import select
from pick_study import nearest, reference
from reproduce import write_csv, read_csv
from rerank import MODES, load_weights, rerank
from voice_audio import NAMES, predict


def evaluate(archive, detector):
    charts, sounds = load_archive(archive)
    with np.load(detector,allow_pickle=False) as f:
        model = dict(f)
    if tuple(model['names']) != NAMES:
        raise ValueError('Unexpected model')
    weights = load_weights()
    thresholds = dict(zip(NAMES,model['thresholds']))
    prior = {(r['chart'],int(r['density'])):r for r in read_csv('picks.csv') if r['mode']=='context'}
    cache = {}
    scores, cases = [], []
    for key, chart in charts.items():
        signature = tuple((t,f) for t,f,_ in chart)
        if signature not in cache:
            events = predict(render(chart,sounds,57*BAR)[BAR:],RATE,model)
            paths = {}
            for density in (2,3,5):
                rows = select(events,thresholds,96*density)
                anchors = [r['onset_ms'] for r in rows if r['selection']]
                for mode in MODES:
                    picks = rerank(rows,weights,mode)
                    if [r['onset_ms'] for r in picks] != anchors:
                        raise ValueError('Timing changed')
                    paths[density,mode] = picks
            cache[signature] = paths
        ref = reference(chart)
        times = sorted(ref)
        for (density,mode),picks in cache[signature].items():
            baseline = prior[key,density]
            hits = fixed = lost = changed = before = timing = available = 0
            for r in picks:
                changed += r['changed']
                at = r['onset_ms']
                t = nearest(times,at)
                if t is None:
                    continue
                timing += 1
                old = r['original'] in ref[t]
                new = r['family'] in ref[t] and abs(t-r['detected_ms'])<=25
                options = [s.split('@') for s in r['candidates'].split()]
                possible = any(f in ref[t] and abs(int(u)-t)<=25 for f,u in options)
                available += possible
                before += old
                hits += new
                fixed += new and not old
                lost += old and not new
                if key=='7KN' and density==3 and possible and not old:
                    cases.append(dict(mode=mode,bar=int(t*RATE/1000/BAR+.000001)+1,
                                      reference=' '.join(ref[t]),fixed=int(new),**r))
            if (timing,before,available)!=tuple(int(baseline[k]) for k in
                                               ('time_hits','family_hits','alternatives_hit')):
                raise ValueError((key,density,timing,before,available))
            scores.append(dict(chart=key,density=density,mode=mode,selected=len(picks),
                               time_hits=timing,available=available,baseline=before,hits=hits,
                               changed=changed,fixed=fixed,lost=lost,net=hits-before))
    return scores,cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('archive','detector','output','cases'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    scores,cases = evaluate(args.archive,args.detector)
    write_csv(args.output,scores)
    write_csv(args.cases,cases)
