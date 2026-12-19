"""Sort positions independently and count wins by rank and bisect."""
import csv,sys,json,hashlib,math,statistics
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from bisect import bisect_left,bisect_right
from itertools import product
d=Path(__file__).resolve().parent
up=d.parent/'masked-phrase-131'
sys.path.insert(0,str(up))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((up/name).read_bytes()).hexdigest()==h
from score131 import charts,libraries
from build131 import read
st,_=libraries()
meta=json.loads(read(up/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
source=json.loads(read(d.parent/'audio-consensus-135/run1/frozen/scores.json','657c9a5745ac516443e54782f0faf5e05507c876d3465f5686ecafcfbba5640d'))['data']
data=json.loads(read(d/'run1/frozen/grid.json','b669967c798793ce4e65cf90f2b948b562ad1c741ef09fd062642d31cba0a9eb'))['data']
ev=d/'run1/evaluation'
rows={(r['subset'],r['song'],int(r['pair']),int(r['g'])):r for r in csv.DictReader((ev/'groups.csv').read_text().splitlines())}
report=json.loads((ev/'summary.json').read_bytes())
fields=('local','hard','soft','hard_local','soft_local')
total=0
aggregate=defaultdict(list)
n=0
for r,midi in charts(meta['songs']):
    s=r['meta']
    name=s['song']
    period=s['period_ms']
    lookup={}
    for g,grid in source[name].items():
        options=[]
        for k,item in enumerate(grid):
            x=item['local']
            h=item['meter']
            dist=abs(math.remainder(k,12))*period/12
            z=.15*math.exp(-dist**2/1800)+.075*math.exp(-(period/2-dist)**2/1800)
            a,b,c=data[name][g][k]
            assert (a,b)==(x,h) and abs(z-c)<1e-12
            options.append((x,h,z,item['meter_local'],(z,x)))
            n+=1
        lookup[int(g)]=[[bisect_left(sorted(column),v) for v in column] for column in zip(*options)]
    seq=list(dict.fromkeys(tuple(x) for x in st.chart_times(midi,s['duration_ms']).values()))
    for p,(low,high) in enumerate(zip(seq,seq[1:])):
        positions=defaultdict(lambda:[[],[]])
        used=set()
        for t in high:
            i=math.floor((t-s['pulse_phase_ms'])/(period/12)+.5)
            l=bisect_left(low,t-25)
            u=bisect_right(low,t+25)
            assert u-l<=1
            if l!=u:
                assert l not in used
                used.add(l)
            positions[i//48][u-l].append(i%48)
        for g,(drop,keep) in positions.items():
            if g not in lookup or len(set(drop+keep))!=len(drop+keep): continue
            ranks=lookup[g]
            groups=defaultdict(list)
            for u,v in product(keep,drop):
                groups['all'].append((u,v))
                groups['equal' if ranks[1][u]==ranks[1][v] else 'different'].append((u,v))
            for part,qs in groups.items():
                row=rows.pop((part,name,p,g))
                assert len(qs)==int(row['n'])
                for tag,order in zip(fields,ranks):
                    q=F(sum(1+(order[u]>order[v])-(order[u]<order[v]) for u,v in qs),2*len(qs))
                    assert q==F(row[tag])
                    aggregate[part,tag,name,p].append(q)
                for tag,order in zip(('hard_tie','soft_tie'),ranks[1:3]):
                    assert F(sum(order[u]==order[v] for u,v in qs),len(qs))==F(row[tag])
                total+=1
assert not rows
for tag in fields:
    for part in ('all','equal','different'):
        by_song=defaultdict(list)
        for (c,m,s,p),values in aggregate.items():
            if (c,m)==(part,tag): by_song[s].append(statistics.mean(values))
        assert statistics.mean(statistics.mean(v) for v in by_song.values())==F(report[part]['macro'][tag])
def snapshot(folder): return {p.name:p.read_bytes() for p in folder.iterdir()}
assert snapshot(ev)==snapshot(d/'recalc')
print('positions',n,'groups including strata',total,'matched files',len(snapshot(ev)))
