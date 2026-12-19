"""Choose one detected voice per fixed anchor, without beat or chart features."""
import argparse
import csv
import math
from bisect import bisect_right
from pathlib import Path

from rerank import assemble

FIELDS = ('onset_ms','original','family','detected_ms','strength','changed','choices')


def best_path(times,pools,bonus=.15):
    if len(times)!=len(pools) or not math.isfinite(bonus) or bonus<0:
        raise ValueError('Invalid path parameters')
    scores = {None:0.}
    links = []
    for i,(t,pool) in enumerate(zip(times,pools)):
        if not pool or not math.isfinite(t) or (i and times[i-1]>=t):
            raise ValueError('Expected increasing times and nonempty pools')
        reward = bonus if i and t-times[i-1]<=500 else 0.
        best = max(scores,key=scores.get)
        following,prev = {},{}
        for name,value in pool.items():
            if not math.isfinite(value):
                raise ValueError('Invalid strength')
            stay = name in scores and scores[name]+reward>=scores[best]
            prev[name] = name if stay else best
            following[name] = value+(scores[name]+reward if stay else scores[best])
        links.append(prev)
        scores = following
    name = max(scores,key=scores.get)
    path = []
    for prev in reversed(links):
        path.append(name)
        name = prev[name]
    return path[::-1]


def resolve(rows,bonus=.15):
    anchors,groups,original = assemble(rows)
    blocked = sorted(int(r['onset_ms']) for r in rows if r['evidence']=='rest')
    # A marked rest breaks continuity even when the surrounding picks are close.
    clock = [t+501*bisect_right(blocked,t) for t in anchors]
    pools = [{f:q[0] for f,(q,_) in groups[t].items()} for t in anchors]
    names = best_path(clock,pools,bonus)
    return [dict(onset_ms=t,original=original[t],family=f,detected_ms=groups[t][f][1],
                 strength=p[f],changed=int(f!=original[t]),choices=len(p))
            for t,f,p in zip(anchors,names,pools)]


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--bonus',type=float,default=.15)
    args = cli.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!='.csv':
        cli.error('Use a separate CSV output')
    with args.input.open(encoding='utf-8-sig') as file:
        result = resolve(list(csv.DictReader(file)),args.bonus)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(result)
    print(len(result),'anchors,',sum(r['changed'] for r in result),'changes')
