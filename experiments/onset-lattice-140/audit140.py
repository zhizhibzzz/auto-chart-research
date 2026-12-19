"""Reverse traversal independent of the selection and evaluation modules."""
import io,csv,json,hashlib,sys,statistics
from fractions import Fraction as F
from pathlib import Path
from bisect import bisect_left,bisect_right
import numpy as np
D=Path(__file__).resolve().parent
up=D.parent/'masked-phrase-131'
sys.path.insert(0,str(up))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((up/name).read_bytes()).hexdigest()==h
from score131 import charts,libraries
from build131 import read
st,_=libraries()
root=D/'run1/frozen'
prior=D.parent/'stream-skeleton-138/run1/frozen'
ev=D/'run1/evaluation'
lock=json.loads(read(root/'lock.json',sys.argv[1]))
sheets=json.loads(read(up/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
orig=json.loads(read(prior/'lock.json','642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'))
rows={(r['song'],int(r['level'])):r for r in csv.DictReader((ev/'tiers.csv').read_text().splitlines())}
report=json.loads((ev/'summary.json').read_bytes())
def lookup(folder,manifest,name):
    r=next(x for x in manifest['songs'] if x['song']==name)
    with np.load(io.BytesIO(read(folder/r['file'],r['sha256'])),allow_pickle=False) as f: return dict(f)
def backward(anchors,ts,w):
    # Greedy lexicographic walk using exact scores of all suffixes.
    info=[]
    for t,values,a in reversed(list(zip(ts,w,anchors))):
        row={}
        for x,v in zip(t,values):
            suffix=max((r for y,r in info[-1].items() if y-x>=100),default=None) if info else (0,0,0)
            if suffix is not None:
                row[x]=(int(v)+suffix[0],suffix[1]-int(a!=x),suffix[2]-abs(x-a))
        info.append(row)
    best=max(info[-1].values())
    path=[]
    for row in reversed(info):
        choices=[k for k in row if not path or k>=path[-1]+100]
        path.append(max(choices,key=lambda k:(row[k],-k)))
    return best[0],path
def match(path,y,w):
    i=len(path)
    hits=0
    for t in reversed(y):
        i=bisect_right(path,t+w,0,i)
        if i and path[i-1]>=t-w:
            hits+=1
            i-=1
    return hits

totals={k:[] for k in report['macro']}
scans=0
for rec,midi in charts(sheets['songs']):
    s=rec['meta']
    name=s['song']
    z=lookup(root,lock,name)
    base=lookup(prior,orig,name)['link'].tolist()
    assert base==z['base'].tolist()
    ts=[[x for x in range(a-45,a+46,5) if 0<=x<s['duration_ms']] for a in base]
    assert z['times'].tolist()==[t for block in ts for t in block]
    assert z['lengths'].tolist()==list(map(len,ts))
    splits=np.cumsum(z['lengths'])[:-1]
    for idx,m in enumerate(['sustained','edge','hold']):
        _,path=backward(base,ts,np.split(z['scores'][:,idx],splits))
        assert path==z[m].tolist()
    scores={k:[] for k in totals}
    for i,y in enumerate(dict.fromkeys(tuple(v) for v in st.chart_times(midi,s['duration_ms']).values())):
        r=rows.pop((name,i))
        coverage=np.zeros(len(z['times']),dtype=int)
        for v in y:
            coverage[bisect_left(z['times'],v-25):bisect_right(z['times'],v+25)]=1
        q,_=backward(base,ts,np.split(coverage,splits))
        assert q==int(r['Q'])
        for m in ['sustained','edge','hold','base']:
            for w in [25,50]:
                hits=match(z[m].tolist(),y,w)
                assert hits==int(r[m+str(w)])
                scores[m+('_wide' if w==50 else '')].append(F(2*hits,len(base)+len(y)))
                scans+=1
        scores['Q_F1'].append(F(2*q,len(base)+len(y)))
        a,l=int(r['A']),int(r['L'])
        if a>l: scores['fraction'].append(min(F(1),F(q-l,a-l)))
    for k in scores:
        if scores[k]: totals[k].append(statistics.mean(scores[k]))
assert not rows
for k,v in totals.items(): assert statistics.mean(v)==F(report['macro'][k])
def snapshot(d):return {x.name:x.read_bytes() for x in d.iterdir()}
assert snapshot(ev)==snapshot(D/'recalc')
print('audio paths',len(lock['songs'])*3,'verified matches',scans,'macro metrics',len(totals),'identical files',len(snapshot(ev)))
