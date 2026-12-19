"""Recreate position maps and scores without the 132 graph or matching DP."""
import statistics,math,csv,json,sys,hashlib
from bisect import bisect_left,bisect_right
from fractions import Fraction as F
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
D=Path(__file__).resolve().parent
UP=D.parent/'masked-phrase-131'
sys.path.insert(0,str(UP))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((UP/name).read_bytes()).hexdigest()==h
from score131 import charts,libraries
from build131 import read
st,_=libraries()
records=json.loads(read(UP/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))['songs']
order=json.loads(read(D.parent/'phrase-retrieval-133/run1/frozen/rankings.json',
                      'a565110a688f77a4fdcc7d5701b9b95522bbf7825d33a93d9e902f4fd2dfbc02'))['data']
ev=D/'evaluation'
prev={(r['song'],int(r['pair']),int(r['g'])):r for r in csv.DictReader((ev/'groups.csv').read_text().splitlines())}
report=json.loads((ev/'summary.json').read_bytes())
grouped=defaultdict(list)
total=0
for rec,midi in charts(records):
    s=rec['meta']
    name=s['song']
    seq=list(dict.fromkeys(tuple(x) for x in st.chart_times(midi,s['duration_ms']).values()))
    for p,(low,high) in enumerate(zip(seq,seq[1:])):
        assignment=defaultdict(dict)
        used=set()
        bad=set()
        for t in high:
            k=bisect_left(low,t-25)
            z=bisect_right(low,t+25)
            assert z-k<=1
            if z!=k:
                assert k not in used
                used.add(k)
            i=math.floor((t-s['pulse_phase_ms'])/(s['period_ms']/12)+.5)
            g=i//48
            if i%48 in assignment[g]: bad.add(g)
            assignment[g][i%48]=z-k
        for g in bad: del assignment[g]
        for gs,ranking in order[name].items():
            g=int(gs)
            query=assignment.get(g,{})
            counters=defaultdict(Counter)
            n=0
            parts=Counter()
            for i,j in combinations(query,2):
                sign=query[i]-query[j]
                if sign==0: continue
                n+=1
                value={}
                for h in ranking['near']:
                    ref=assignment.get(h,{})
                    if i not in ref or j not in ref: v='missing'
                    else: v={0:'tie',1:'same',-1:'reverse'}[sign*(ref[i]-ref[j])]
                    counters['all'][v]+=1
                    value[h]=v
                for m in ('context','inside','near'): counters[m][value[ranking[m][0]]]+=1
                a,b=[{'same':1,'reverse':-1}.get(value[ranking[m][0]],0) for m in ('context','near')]
                parts['both' if a*b else 'only_context' if a else 'only_near']+=a-b
            if not n: continue
            total+=n
            r=prev.pop((name,p,g))
            assert int(r['n'])==n
            scores={}
            for m,c in counters.items():
                for category in ('missing','same','reverse','tie'):
                    assert F(r[m+'_'+category])==F(c[category],sum(c.values()))
                scores[m]=(1+F(c['same']-c['reverse'],sum(c.values())))/2
                assert F(r[m])==scores[m]
            for label in ('both','only_context','only_near'):
                scores[label]=F(parts[label],2*n)
                assert F(r[label])==scores[label]
            for field,val in scores.items(): grouped[field,name,p].append(val)
assert not prev and total==report['queries']
for field in ('context','inside','near','all','both','only_context','only_near'):
    by_song=defaultdict(list)
    for (k,s,p),data in grouped.items():
        if field==k: by_song[s].append(statistics.mean(data))
    val=statistics.mean([statistics.mean(xs) for xs in by_song.values()])
    assert val==F(report['macro'][field])
    print(field,float(val))
def blobs(d): return {x.name:x.read_bytes() for x in d.iterdir()}
assert blobs(ev)==blobs(D/'recalc')
print('queries',total,'groups',sum(len(v) for (k,s,p),v in grouped.items() if k=='context'),'files',len(blobs(ev)))
