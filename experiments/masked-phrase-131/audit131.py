"""Independent scalar checks of masked retrieval; bisect/rank audit of all strata."""
from collections import defaultdict
import json,csv,math,io,statistics
from fractions import Fraction as Q
from bisect import bisect_left,bisect_right
import numpy as np
from score131 import charts,libraries
from build131 import read,HERE,ANCHOR,SRC

folder=HERE/'run1/frozen'
ev=HERE/'run1/evaluation'
lock=json.loads(read(folder/'lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
meta=json.loads(read(SRC/'frozen_manifest.json',ANCHOR))['artifacts']
layers={(r['song'],int(r['pair']),int(r['block']),int(r['phase_bin'])):r
        for r in csv.DictReader((ev/'layers.csv').read_text().splitlines())}
sectoid,_=libraries()
checks=0
count=0
maximum=0
sums=defaultdict(list)
for rec,midi in charts(lock['songs']):
    s=rec['meta']
    f=s['score_file']
    raw=read(SRC/f,meta[f]['sha256'])
    vals=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    x=[float(r['mix_flux_sum']) for r in vals]
    allowed={i for i,r in enumerate(vals) if r['main_layer_ok']=='1'}
    grid=np.load(io.BytesIO(read(folder/rec['file'],rec['sha256'])),allow_pickle=False)
    lut={int(r[0]):r for r in grid}
    assert set(lut)==allowed
    count+=len(lut)
    T=s['period_ms']
    def profile(i):
        data=[x[i+direction*math.floor(q*T/20+.5)] for direction in [-1,1] for q in range(3,17)]
        center=statistics.fmean(data)
        return [v-center for v in data]
    for index in np.linspace(0,len(grid)-1,num=15,dtype=int):
        row=grid[index]
        i=int(row[0])
        query=profile(i)
        candidates=[]
        for k in range(4,math.ceil(len(x)*5/(4*T))+1):
            off=math.floor(k*T*4/5+.5)
            for j in [i-off,i+off]:
                if j not in allowed: continue
                vector=profile(j)
                denom=math.hypot(*vector)*math.hypot(*query)
                score=math.fsum(a*b for a,b in zip(query,vector))/denom if denom else 0.
                candidates.append((-score,j))
        candidates.sort()
        best=[j for _,j in candidates[:3]]
        assert list(row[7:])==best and row[6]==len(candidates)
        expected=[x[i],statistics.fmean(x[j] for j in best),statistics.fmean(x[j] for _,j in candidates),
                  -candidates[0][0],x[best[0]]]
        for a,b in zip(row[1:6],expected):
            maximum=max(maximum,abs(a-b))
            assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10)
        checks+=1
    charts_by_time=list(dict.fromkeys(tuple(v) for v in sectoid.chart_times(midi,s['duration_ms']).values()))
    for p,(low,high) in enumerate(zip(charts_by_time,charts_by_time[1:])):
        groups=defaultdict(lambda:[[],[]])
        used=set()
        for t in high:
            left=bisect_left(low,t-25)
            right=bisect_right(low,t+25)
            assert right-left<=1
            if left!=right:
                assert left not in used
                used.add(left)
            i=math.floor(t/5+.5)
            if i not in lut: continue
            frac=(t-s['pulse_phase_ms'])/T
            dist=abs(frac-round(frac))
            b=int(dist>=.125)+int(dist>=.375)
            groups[int(t//8000),b][right-left].append(lut[i][1:6])
        for b in range(s['n_blocks_8s']):
            for phase in range(3):
                r=layers.pop((s['song'],p,b,phase))
                no,yes=groups[b,phase]
                assert (len(no),len(yes))==(int(r['drop']),int(r['keep']))
                if no and yes:
                    for field,a,neg in zip(('local','remote','phase','sim','top1'),zip(*yes),zip(*no)):
                        y=sorted(neg)
                        w=sum(bisect_left(y,v) for v in a)
                        wt=sum(bisect_right(y,v) for v in a)
                        score=Q(w+wt,2*len(y)*len(a))
                        assert score==Q(r[field])
                        assert (w,wt-w,len(y)*len(a)-wt)==tuple(int(r[field+c]) for c in 'WTL')
                        sums[field,s['song'],p].append(score)
    print(s['song'],'OK')
assert not layers
report=json.loads((ev/'summary.json').read_bytes())
for field,value in report['macro'].items():
    by_song=defaultdict(list)
    for (f,s,p),data in sums.items():
        if f==field: by_song[s].append(statistics.mean(data))
    assert statistics.mean([statistics.mean(z) for z in by_song.values()])==Q(value)
def snapshot(folder):
    return {f.name:f.read_bytes() for f in folder.iterdir()}
assert snapshot(ev)==snapshot(HERE/'recalc')
print('cells',count,'samples',checks,'max_abs_error',maximum,'layer scores',sum(map(len,sums.values())),'identical files',len(snapshot(ev)))
