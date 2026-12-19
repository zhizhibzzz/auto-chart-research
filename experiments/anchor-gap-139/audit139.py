"""Reverse DP with scalar lexicographic costs and independent MIDI decoding path."""
from pathlib import Path
import json,sys,csv,math,hashlib,statistics,io
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from collections import defaultdict
import numpy as np
d=Path(__file__).resolve().parent
up=d.parent/'masked-phrase-131'
sys.path.insert(0,str(up))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((up/name).read_bytes()).hexdigest()==h
from build131 import read
from score131 import charts,libraries
st,_=libraries()
src=d.parent/'stream-skeleton-138/run1/frozen'
ev=d/'run1/evaluation'
lock=json.loads(read(src/'lock.json','642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'))
meta=json.loads(read(up/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
items={x['song']:x for x in lock['songs']}
rows={(x['song'],int(x['level']),x['method']):x for x in csv.DictReader((ev/'tiers.csv').read_text().splitlines())}
stats=defaultdict(list)
summary=json.loads((ev/'summary.json').read_bytes())
def match(y,times,w,spacing):
    # Last feasible candidate for last possible reference, scanning backwards.
    best=0
    i=len(times)-1
    for t in reversed(y):
        while i>=0 and times[i]>t+w: i-=1
        if i>=0 and times[i]>=t-w:
            bound=times[i]-spacing
            best+=1
            i-=1
            while i>=0 and times[i]>bound: i-=1
    return best

def reverse(y,ts,path):
    valid=set()
    for v in y:
        valid.update(ts[bisect_left(ts,v-25):bisect_right(ts,v+25)])
    n=len(path)
    factor=45*n+1
    unit=(n+1)*factor
    cost={math.inf:0}
    for a in reversed(path):
        table={}
        for t in ts[bisect_right(ts,a-46):bisect_left(ts,a+46)]:
            following=[v for u,v in cost.items() if u>=t+100]
            if following:
                table[t]=min(following)+unit*(t not in valid)+factor*(t!=a)+abs(t-a)
        cost=table
    missed,r=divmod(min(cost.values()),unit)
    changed,delta=divmod(r,factor)
    return n-missed,changed,delta
n=0
for entry,midi in charts(meta['songs']):
    s=entry['meta']
    name=s['song']
    r=items[name]
    with np.load(io.BytesIO(read(src/r['file'],r['sha256'])),allow_pickle=False) as z: grid=dict(z)
    ts=grid['times'].tolist()
    for i,y in enumerate(dict.fromkeys(tuple(a) for a in st.chart_times(midi,s['duration_ms']).values())):
        a=min(r['budget'],match(y,ts,25,100))
        for m in ['link','F','H','U','clock']:
            row=rows.pop((name,i,m))
            path=grid[m].tolist()
            l,c,diff=reverse(y,ts,path)
            h=match(y,path,25,0)
            assert [h,l,a,c,diff,match(y,path,50,0)]==[int(row[k]) for k in ('original','L','A','changed','abs_ms','H50')]
            if a!=h: stats[m,name].append(F(l-h,a-h))
            n+=1
assert not rows
for m in ['link','F','H','U','clock']:
    scores=[statistics.mean(v) for (tag,s),v in stats.items() if tag==m]
    assert statistics.mean(scores)==F(summary[m]['macro']['ratio'])
def files(p): return {f.name:f.read_bytes() for f in p.iterdir()}
assert files(ev)==files(d/'recalc')
print('checked',n,'case-methods, matched reverse objectives and bounds; identical files',len(files(ev)))
