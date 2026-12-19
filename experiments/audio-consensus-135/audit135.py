"""Check all acoustic priorities and all evaluated groups with direct comparisons."""
import csv,io,json,sys,hashlib,math,statistics
from fractions import Fraction as F
from collections import defaultdict,Counter
from pathlib import Path
from bisect import bisect_left,bisect_right
from itertools import product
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
ev=d/'run1/evaluation'
s=json.loads(read(d/'run1/frozen/scores.json','657c9a5745ac516443e54782f0faf5e05507c876d3465f5686ecafcfbba5640d'))['data']
ranking=json.loads(read(d.parent/'phrase-retrieval-133/run1/frozen/rankings.json','a565110a688f77a4fdcc7d5701b9b95522bbf7825d33a93d9e902f4fd2dfbc02'))['data']
raw=up/'run1/frozen'
locked=json.loads(read(raw/'lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))['songs']
records={(r['subset'],r['song'],int(r['pair']),int(r['g'])):r for r in csv.DictReader((ev/'groups.csv').read_text().splitlines())}
summary=json.loads((ev/'summary.json').read_bytes())
meter=[3,0,0,1,0,0,2,0,0,1,0,0]*4
checks=groups=queries=0
macro=defaultdict(list)
for r,midi in charts(locked):
    meta=r['meta']
    song=meta['song']
    T,phase=meta['period_ms'],meta['pulse_phase_ms']
    grid=np.load(io.BytesIO(read(raw/r['file'],r['sha256'])),allow_pickle=False)
    x={int(v[0]):v[1] for v in grid}
    ranks={}
    for k in ranking[song]:
        values=[x[math.floor((phase+T*((int(k)*48+i)/12))/5+.5)] for i in range(48)]
        a=sorted(values)
        ranks[k]=[bisect_left(a,v)+bisect_right(a,v) for v in values]
    for k,v in ranks.items():
        remote,near=[ranks[str(ranking[song][k][m][0])] for m in ['context','near']]
        for u,w in enumerate(v):
            h=meter[u]
            q=dict(local=w,remote=remote[u],consensus=w+remote[u],near=w+near[u],
                   meter=h,meter_local=h*200+w,meter_consensus=h*200+w+remote[u])
            assert q==s[song][k][u]
            checks+=1
    seq=list(dict.fromkeys(tuple(a) for a in st.chart_times(midi,meta['duration_ms']).values()))
    levels=Counter()
    for p,(low,high) in enumerate(zip(seq,seq[1:])):
        positions=defaultdict(lambda:[[],[]])
        used=set()
        for t in high:
            i=math.floor((t-phase)/(T/12)+.5)
            left=bisect_left(low,t-25)
            right=bisect_right(low,t+25)
            assert right-left<=1
            if right>left:
                assert left not in used
                used.add(left)
            positions[i//48][right-left].append(i%48)
        for g,(drop,keep) in positions.items():
            if str(g) not in ranks or len(set(drop+keep))!=len(drop+keep): continue
            z=s[song][str(g)]
            by=defaultdict(list)
            for i,j in product(keep,drop):
                levels[meter[i],meter[j]]+=1
                result={field:F((z[i][field]>=z[j][field])+(z[i][field]>z[j][field]),2) for field in z[i]}
                by['all'].append(result)
                by['equal' if meter[i]==meter[j] else 'different'].append(result)
                queries+=1
            for cond,items in by.items():
                row=records.pop((cond,song,p,g))
                groups+=1
                assert len(items)==int(row['n'])
                for field in items[0]:
                    value=statistics.mean(r[field] for r in items)
                    assert value==F(row[field])
                    macro[cond,field,song,p].append(value)
    print(song,'meter pair counts',dict(sorted(levels.items())))
assert not records
for cond,field in {(c,f) for c,f,song,p in macro}:
    songs=defaultdict(list)
    for (c,f,song,p),scores in macro.items():
        if c==cond and f==field: songs[song].append(statistics.mean(scores))
    assert statistics.mean(statistics.mean(x) for x in songs.values())==F(summary[cond]['macro'][field])
def blobs(folder): return {f.name:f.read_bytes() for f in folder.iterdir()}
assert blobs(ev)==blobs(d/'recalc')
print('scores',checks,'group rows',groups,'queries',queries,'files',len(blobs(ev)))
