"""Scalar retrieval and recomputed rank positions, independent of the scoring module."""
from retrieve133 import UP,D,verify,RAW,LOCK,np,json,io
import math,csv,statistics
from fractions import Fraction as F
from collections import defaultdict
verify(UP/'score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7')
from score131 import charts,libraries
st,_=libraries()
ev=D/'run1/evaluation'
raw=verify(D/'run1/frozen/rankings.json','a565110a688f77a4fdcc7d5701b9b95522bbf7825d33a93d9e902f4fd2dfbc02')
rankings=json.loads(raw)['data']
rows={(q['song'],int(q['group'])):q for q in csv.DictReader((ev/'queries.csv').read_text().splitlines())}
songs=list(csv.DictReader((ev/'songs.csv').read_text().splitlines()))
summ=json.loads((ev/'summary.json').read_bytes())
checks=0
n=0
for rec,midi in charts(LOCK['songs']):
    s=rec['meta']
    name=s['song']
    grid=np.load(io.BytesIO(verify(RAW/rec['file'],rec['sha256'])),allow_pickle=False)
    v={int(r[0]):float(r[1]) for r in grid}
    phase,T=s['pulse_phase_ms'],s['period_ms']
    profiles={}
    g=0
    def unit(y):
        centered=[a-statistics.fmean(y) for a in y]
        norm=math.hypot(*centered)
        return [a/(norm or 1) for a in centered]
    while phase+(g+1)*4*T<=s['duration_ms']:
        mid=math.floor((phase+(4*g+2)*T)/5+.5)
        cells=[mid+direction*math.floor(j*T/20+.5) for direction in [-1,1] for j in range(3,17)]
        if all(i in v for i in cells):
            short=[v[math.floor((phase+(4*g+j/4)*T)/5+.5)] for j in range(16)]
            profiles[g]={'context':unit([v[i] for i in cells]),'inside':unit(short)}
        g+=1
    d=rankings[name]
    assert profiles.keys()=={int(k) for k in d}
    for g in list(profiles)[::max(1,len(profiles)//12)]:
        for method in ['context','inside']:
            cosine=lambda h:math.fsum(x*y for x,y in zip(profiles[g][method],profiles[h][method]))
            result=sorted((h for h in profiles if abs(g-h)>=4),key=lambda h:(-cosine(h),h))
            assert result==d[str(g)][method]
            checks+=1
    times=st.chart_times(midi,s['duration_ms'])
    patterns=defaultdict(list)
    for t in times[max(times)]:
        i=math.floor((t-phase)/(T/12)+.5)
        patterns[i//48].append(i%48)
    aggregate=defaultdict(list)
    for g in profiles:
        if len(set(patterns[g]))<2 or len(set(patterns[g]))!=len(patterns[g]): continue
        r=rows.pop((name,g))
        n+=1
        pool=[h for h in profiles if abs(h-g)>3]
        candidates=[h for h in pool if patterns[g]==patterns[h]]
        assert F(r['chance'])==F(len(candidates),len(pool))
        assert bool(candidates)==int(r['reachable'])
        assert d[str(g)]['near']==sorted(pool,key=lambda h:abs(g-h))
        for tag,lst in d[str(g)].items():
            first=min((lst.index(h)+1 for h in candidates),default=len(pool)+1)
            assert (first if candidates else 0)==int(r[tag+'_rank'] or 0)
            assert (first==1)==int(r[tag]) and (first<=3)==int(r[tag+'3'])
        for field in summ['macro']: aggregate[field].append(F(r[field]))
    summary=next(q for q in songs if q['song']==name)
    for tag,values in aggregate.items(): assert statistics.mean(values)==F(summary[tag])
assert not rows
for tag,value in summ['macro'].items(): assert statistics.mean([F(q[tag]) for q in songs])==F(value)
def blobs(folder): return {f.name:f.read_bytes() for f in folder.iterdir()}
assert blobs(ev)==blobs(D/'recalc')
print('scalar rankings',checks,'queries',n,'songs',len(songs),'metrics',len(summ['macro']),'files',len(blobs(ev)))
