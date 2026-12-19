"""Independent suffix optimization and reverse matching from raw charts."""
import hashlib,json,sys,csv,io,statistics
from pathlib import Path
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
import numpy as np
d=Path(__file__).resolve().parent
up=d.parent/'masked-phrase-131'
sys.path.insert(0,str(up))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((up/name).read_bytes()).hexdigest()==h
from score131 import charts,libraries
from build131 import read
from statistics import mean
st,_=libraries()
ev=d/'run1/evaluation'
sheets=json.loads(read(up/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
orig=d.parent/'stream-skeleton-138/run1/frozen'
r0=json.loads(read(orig/'lock.json','642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'))
inputs={x['song']:x for x in r0['songs']}
lock=json.loads(read(d/'run1/frozen/paths.json',sys.argv[1]))
paths={x['song']:x['paths'] for x in lock['songs']}
tiers={(r['song'],r['method'],r['profile'],int(r['w']),int(r['level'])):r for r in csv.DictReader((ev/'all_tiers.csv').read_text().splitlines())}
report=json.loads((ev/'summary.json').read_bytes())
rows={(r['song'],r['method']):r for r in csv.DictReader((ev/'songs.csv').read_text().splitlines())}
def count(path,y,tol):
    j=len(y)
    hits=0
    for t in reversed(path):
        j=bisect_right(y,t+tol,0,j)
        if j>0 and y[j-1]>=t-tol:
            hits+=1
            j-=1
    return hits
def objective(pool,values,path,spacing):
    assert set(path)<=set(pool) and np.all(np.diff(path)>=spacing)
    x=np.array(pool)
    next_i=x.searchsorted(x+spacing)
    s=np.array([values[v] for v in x])
    tail=np.zeros(len(x)+1)
    for _ in path:
        tail[:-1]=np.maximum.accumulate((s+tail[next_i])[::-1])[::-1]
        tail[-1]=-np.inf
    assert abs(tail[0]-sum(values[t] for t in path))<1e-8

profiles={'light':(2,180),'standard':(3,100),'dense':(5,60)}
totals={}
n=0
for rec,mid in charts(sheets['songs']):
    s=rec['meta']
    name=s['song']
    f=inputs[name]
    with np.load(io.BytesIO(read(orig/f['file'],f['sha256'])),allow_pickle=False) as z:
        u=dict(zip(z['times'].tolist(),z['U_score']+z['R'][:,0]/2))
        fixed=z['link'].tolist()
    seq=list(dict.fromkeys(tuple(a) for a in st.chart_times(mid,s['duration_ms']).values()))
    hi,lo=seq[-1],seq[0]
    keep=[]
    js=set()
    for v in hi:
        a,b=bisect_left(lo,v-25),bisect_right(lo,v+25)
        assert b-a<=1
        if b>a:
            assert a not in js
            js.add(a)
            keep.append(v)
    for m,v in {**paths[name],'fixed':{pf:fixed for pf in profiles}}.items():
        if m=='independent': assert v['standard']==fixed
        per={25:[],50:[]}
        for pf,(rate,gap) in profiles.items():
            path=v[pf]
            if m!='fixed':
                domain=list(u)
                if m=='nested' and pf!='dense': domain=v['standard' if pf=='light' else 'dense']
                assert len(path)==s['n_samples']*rate//s['rate']
                objective(domain,u,path,gap)
                n+=1
            for w in per:
                vals=[]
                for i,y in enumerate(seq):
                    h=count(path,y,w)
                    r=tiers.pop((name,m,pf,w,i))
                    assert int(r['hits'])==h and F(r['F1'])==F(2*h,len(y)+len(path))
                    vals.append(F(r['F1']))
                if pf=='standard': per[w].append(mean(vals[1:-1] or vals))
                else: per[w].append(vals[0 if pf=='light' else -1])
        row=rows.pop((name,m))
        h=count(v['light'],keep,25)
        assert len(keep)==int(row['common']) and int(row['low_only'])==len(lo)-len(keep)
        results=dict(mapped25=mean(per[25]),mapped50=mean(per[50]),retention=F(2*h,len(keep)+len(v['light'])),recall=F(h,len(keep)))
        for a,b,k in [('light','standard','light_std'),('light','dense','light_dense'),('standard','dense','std_dense')]:
            results[k]=F(count(v[a],v[b],0),len(v[a]))
        assert all(F(row[k])==value for k,value in results.items())
        if len(seq)>1: totals.setdefault(m,{})[name]=results
assert not tiers and not rows
for m,t in totals.items():
    for k,x in report[m]['macro'].items(): assert mean(r[k] for r in t.values())==F(x)
a,b,c=[totals[m] for m in ('nested','independent','fixed')]
delta=lambda s:a[s]['retention']-b[s]['retention']
tests=dict(noninferior=mean(a[s]['mapped25']-b[s]['mapped25'] for s in a)>=F(-1,100),
           fixed=mean(a[s]['mapped25']-c[s]['mapped25'] for s in a)>0,
           retention=sum(delta(s) for s in a)>0,
           authors=all(sum(delta(s) for s in a if s.startswith(x))>=0 for x in ['sectoid','muldjord']),
           wins=sum(delta(s)>0 for s in a)>=5,structure=n==48)
assert tests==report['tests'] and all(tests.values())==report['primary_supported']
def snapshot(p): return {f.name:f.read_bytes() for f in p.iterdir()}
assert snapshot(ev)==snapshot(d/'recalc')
print('paths',n,'verified criteria',tests,'identical files',len(snapshot(ev)))
