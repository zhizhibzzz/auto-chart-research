"""Offline two-state selection on the output of pick_audio.py."""
import argparse
import csv
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

from rerank import FIELDS, TONAL, assemble, load_weights, rerank

EXTRA = ('policy','support','evidence','segment')
STRATEGIES = ('original','tonal','isolated','dynamic')


def states(times, evidence, cost):
    """Maximize total active-state evidence minus local switch costs."""
    if len(times)!=len(evidence) or cost<0 or not math.isfinite(cost):
        raise ValueError('Invalid state inputs')
    if not len(times):
        return []
    scores = [0.,0.]
    links = []
    for i,(at, value) in enumerate(zip(times,evidence)):
        if not math.isfinite(value) or (i and at <= times[i-1]):
            raise ValueError('Expected finite evidence and increasing times')
        penalty = cost if i and at-times[i-1]<=1000 else 0.
        previous = [int(scores[1]-penalty > scores[0]), int(scores[1] > scores[0]-penalty)]
        scores = [scores[j]-penalty*(s!=j)+s*value for s,j in enumerate(previous)]
        links.append(previous)
    current = int(scores[1]>scores[0])
    path = []
    for previous in reversed(links):
        path.append(current)
        current = previous[current]
    return path[::-1]


def policies(rows):
    times,groups,original = assemble(rows)
    weights = load_weights()
    base = rerank(rows,weights,'original')
    tonal = rerank(rows,weights,'tonal')
    blocked = sorted(int(r['onset_ms']) for r in rows if r['evidence']=='rest')
    occurrence = defaultdict(list)
    for at in sorted(groups):
        for name in groups[at]:
            occurrence[name].append(at)
    evidence, support = [], []
    for at, choice in zip(times,tonal):
        name = choice['family']
        if name not in TONAL:
            evidence.append(-1.)
            support.append(0)
            continue
        stamps = occurrence[name]
        j = bisect_left(blocked,at)
        left = max(at-800,blocked[j-1]+1) if j else at-800
        right = min(at+800,blocked[j]-1) if j<len(blocked) else at+800
        n = bisect_right(stamps,right)-bisect_left(stamps,left)-1
        ratio = choice['strength']/max(groups[at][original[at]][0][0],1e-8)
        # Require repeated nearby attacks as well as comparable detector strength.
        evidence.append(min(1.,n/4)+min(1.,ratio)-1.55)
        support.append(n)
    # A blocked candidate signals an explicit rest. Do not charge for a transition across it.
    reset = [False]+[bisect_left(blocked,b)>bisect_right(blocked,a) for a,b in zip(times,times[1:])]
    offset = 0
    clock = []
    for i,t in enumerate(times):
        offset += 1001*int(reset[i])
        clock.append(t+offset)
    paths = dict(original=[0]*len(times),tonal=[1]*len(times),
                 isolated=states(clock,evidence,0.),dynamic=states(clock,evidence,.8))
    result = {}
    for mode,path in paths.items():
        segment = 0
        picks = []
        for i,active in enumerate(path):
            if not i or active!=path[i-1] or clock[i]-clock[i-1]>1000:
                segment += 1
            row = (tonal if active else base)[i]
            picks.append(dict(row,policy='tonal' if active else 'original',support=support[i],
                              evidence=round(evidence[i],6),segment=segment))
        result[mode] = picks
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--mode',choices=STRATEGIES,default='dynamic')
    args = cli.parse_args()
    if args.input.resolve()==args.output.resolve():
        cli.error('Choose a separate output')
    with args.input.open(encoding='utf-8-sig') as f:
        picks = policies(list(csv.DictReader(f)))[args.mode]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS+EXTRA)
        writer.writeheader()
        writer.writerows(picks)
    print(len(picks),'anchors,',sum(r['changed'] for r in picks),'changed')
