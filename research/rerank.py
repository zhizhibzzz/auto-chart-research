"""Rerank detected alternatives without moving any chosen timestamp."""
import argparse
import csv
import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name('data') / 'rerank.json'
MODES = ('original','strength','transfer','blend','tonal','drums')
TONAL = frozenset(('piano','lead','bass'))
FIELDS = ('onset_ms','original','family','detected_ms','changed','choices','strength',
          'transfer_score','ranking_score','candidates')


def load_weights(path=MODEL):
    model = json.loads(path.read_text(encoding='utf8'))
    w = np.asarray(model['weights'],dtype=float)
    if model['version'] != 1 or w.shape != (7,) or not np.isfinite(w).all():
        raise ValueError('Unexpected ranker')
    return w


def assemble(rows):
    # Assign detections to selected anchors first, then cluster residual detections.
    # An explicit rest may not donate an alternative to an adjacent active window.
    usable = [r for r in rows if r['evidence']!='rest']
    anchors = sorted(int(r['onset_ms']) for r in usable if int(r['selection']))
    if any(b-a < 60 for a,b in zip(anchors,anchors[1:])):
        raise ValueError('Expected pick_audio selections at least 60 ms apart')
    groups = defaultdict(dict)
    original = {}
    residual = None
    for row in sorted(usable,key=lambda r:int(r['onset_ms'])):
        t = int(row['onset_ms'])
        j = bisect_left(anchors,t)
        close = [u for u in anchors[max(0,j-1):j+1] if abs(t-u)<=25]
        if close:
            key = close[0]
        else:
            if residual is None or t-residual > 25:
                residual = t
            key = residual
        name = row['family']
        if int(row['selection']):
            original[t] = name
        quality = (float(row['strength']),-abs(t-key),-t)
        if name not in groups[key] or quality > groups[key][name][0]:
            groups[key][name] = (quality,t)
    return anchors, groups, original


def rerank(rows, weights, mode='original'):
    if mode not in MODES:
        raise ValueError(mode)
    anchors, groups, original = assemble(rows)
    if not anchors:
        return []
    selected = set(anchors)
    files = defaultdict(list)
    for t, group in groups.items():
        for name in group:
            files[name].append(t)
    counts = {f:sum(t in selected for t in ts) for f,ts in files.items()}
    rate = len(anchors)/len(groups)
    result = []
    for i,t in enumerate(anchors):
        adjacent = [anchors[j] for j in (i-1,i+1) if 0<=j<len(anchors)]
        pool = []
        for f, (quality, detected) in groups[t].items():
            n = len(files[f])-1
            prior = (counts[f]-1+4*rate)/(n+4)
            # Fixed time scales approximate two measures and an eighth measure at 120 BPM.
            near = [u for u in files[f] if u!=t and abs(u-t)<=4000]
            local = (sum(u in selected for u in near)+2*prior)/(len(near)+2)
            repeated = [u for u in adjacent if f in groups[u]]
            x = [prior,local,math.log1p(n),math.log1p(len(near)),len(repeated),
                 sum(len(groups[u])==1 for u in repeated),sum(abs(u-t)<=250 for u in repeated)]
            transfer = float(np.dot(weights,x))
            strength = quality[0]
            if mode in ('original','tonal','drums'):
                # A user-specified family preference only breaks decisions among
                # detected alternatives. Keep the existing pick within the preferred class.
                preferred = (mode == 'tonal' and f in TONAL) or (mode == 'drums' and f not in TONAL)
                score = int(preferred)*2 + int(f==original[t]) + strength/(1+strength)
            else:
                score = {'transfer':transfer,'strength':strength,'blend':strength+transfer}[mode]
            pool.append((score,f==original[t],f,detected,strength,transfer))
        pool.sort(reverse=True)
        score,_,f,detected,strength,transfer = pool[0]
        result.append(dict(onset_ms=t,original=original[t],family=f,detected_ms=detected,
                           changed=int(f!=original[t]),choices=len(pool),strength=strength,
                           transfer_score=round(transfer,6),ranking_score=round(score,6),
                           candidates=' '.join(f'{p[2]}@{p[3]}' for p in pool)))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--mode',choices=MODES,default='original')
    args = cli.parse_args()
    if args.output.resolve() in (args.input.resolve(), MODEL.resolve()):
        cli.error('Choose a separate output file')
    with args.input.open(encoding='utf-8-sig') as f:
        ranked = rerank(list(csv.DictReader(f)),load_weights(),args.mode)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ranked)
    print(len(ranked),'anchors,',sum(r['changed'] for r in ranked),'changes')
