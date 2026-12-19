"""Reconstruct all directed references by intersecting pairs of four-beat sets."""
from build132 import HERE,checked,LOCK,charts,libraries
from bisect import bisect_left,bisect_right
from collections import defaultdict
from math import floor
from itertools import combinations
from fractions import Fraction as F
import csv,json,statistics

root=HERE/'run1/frozen'
ev=HERE/'run1/evaluation'
st,_=libraries()
lock=json.loads(checked(root/'lock.json','dba167a2f5119f34a6d35b87cb6129d94379275a1ad0526618cce06bfee46008'))
items={(r['song'],r['pair']):r for r in lock['entries']}
stored={(r['song'],int(r['pair']),int(r['g'])):r for r in csv.DictReader((ev/'groups.csv').read_text().splitlines()) if r['mode']=='main'}
stats=defaultdict(list)
queries=0
total=0
edges=0
for rec,midi in charts(LOCK['songs']):
    s=rec['meta']
    name=s['song']
    seq=list(dict.fromkeys(tuple(v) for v in st.chart_times(midi,s['duration_ms']).values()))
    for p,(low,high) in enumerate(zip(seq,seq[1:])):
        r=items.pop((name,p))
        raw=json.loads(checked(root/r['file'],r['sha256']))
        grid=defaultdict(dict)
        reject=set()
        taken=set()
        y=[]
        for i,t in enumerate(high):
            T=s['period_ms']
            phase=s['pulse_phase_ms']
            n=floor((t-phase)/(T/12)+.5)
            g=n//48
            a=n-48*g
            if a in grid[g] or phase+g*T*4<0 or phase+(g+1)*T*4>s['duration_ms']: reject.add(g)
            grid[g][a]=i
            l=bisect_left(low,t-25)
            u=bisect_right(low,t+25)
            assert u-l<=1
            if l!=u:
                assert l not in taken
                taken.add(l)
            y.append(u-l)
        cells={g:z for g,z in grid.items() if g not in reject and len(z)>1}
        assert len(cells)==raw['counts']['usable']
        ix={(g,i,j):(a,b,c) for g,i,j,a,b,c in raw['records']}
        assert len(ix)==len(raw['records'])
        total+=len(ix)
        grouped=[]
        for g,z in cells.items():
            others=[(h,w) for h,w in cells.items() if abs(h-g)>=4]
            matches={(i,j):[[],[],[]] for i,j in combinations(z.values(),2)}
            for h,w in others:
                common=sorted(set(z)&set(w))
                same=len(common)==len(z)==len(w)
                for a,b in combinations(common,2):
                    dest=matches[z[a],z[b]]
                    dst=[w[a],w[b]]
                    dest[0 if same else 1].append(dst)
                    if not same and len(z)==len(w): dest[2].append(dst)
            active=[]
            for (i,j),refs in matches.items():
                assert ix.pop((g,i,j))==tuple(refs)
                edges+=len(refs[0])+len(refs[1])
                diff=y[i]-y[j]
                if not diff: continue
                q=[]
                for pairs in refs[:2]:
                    signed=[y[a]-y[b] for a,b in pairs]
                    n=sum(map(abs,signed))
                    if n: q.append((1+F(diff*sum(signed),n))/2)
                if len(q)==2: active.append(q)
            if active:
                queries+=len(active)
                r=stored.pop((name,p,g))
                assert len(active)==int(r['n'])
                x,b=map(statistics.mean,zip(*active))
                assert (x,b,x-b)==tuple(F(r[k]) for k in ('same','control','gap'))
                grouped.append((x,b))
        assert not ix
        if grouped: stats[name].append(tuple(map(statistics.mean,zip(*grouped))))
assert not items and not stored
summary=json.loads((ev/'summary.json').read_bytes())['main']
by_song=[tuple(map(statistics.mean,zip(*rows))) for rows in stats.values()]
x,y=map(statistics.mean,zip(*by_song))
assert (x,y,x-y)==tuple(F(summary['macro'][k]) for k in ('same','control','gap'))
def snapshot(f): return {r.name:r.read_bytes() for r in f.iterdir()}
assert snapshot(ev)==snapshot(HERE/'recalc')
print('directed edges',edges,'queries',total,'eligible',queries,'songs',len(stats),'main',float(x),float(y),float(x-y),'identical files',len(snapshot(ev)))
