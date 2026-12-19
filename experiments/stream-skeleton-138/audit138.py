"""Independent support, selection objectives, and evaluation from locked predictions."""
import csv,io,json,sys,hashlib,math,statistics
from bisect import bisect_left,bisect_right
from pathlib import Path
from fractions import Fraction as F
import numpy as np

D=Path(__file__).resolve().parent
UP=D.parent/'masked-phrase-131'
sys.path.insert(0,str(UP))
for name,h in [('score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7'),
               ('build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')]:
    assert hashlib.sha256((UP/name).read_bytes()).hexdigest()==h
from score131 import libraries,charts
from build131 import read
root=D/'run1/frozen'
ev=D/'run1/evaluation'

def possible(candidates,y,tolerance,spacing=0):
    # Match the earliest feasible pair. Exchange with the first pair of
    # any optimal chain leaves all later pairs feasible.
    n=0
    idx=0
    for ref in y:
        i=bisect_left(candidates,ref-tolerance,idx)
        if i<len(candidates) and candidates[i]<=ref+tolerance:
            n+=1
            idx=bisect_left(candidates,candidates[i]+spacing,i+1)
    return n

def optimum(ts,scores,k):
    # Suffix maxima with a dummy terminal state; exact k selections.
    successor=np.searchsorted(ts,ts+100)
    v=np.zeros(len(ts)+1)
    for _ in range(k):
        v[:-1]=np.maximum.accumulate((scores+v[successor])[::-1])[::-1]
        v[-1]=-np.inf
    return v[0]

def audit_features(z,T):
    times=z['times'].tolist()
    raw=z['raw']
    u=np.zeros(len(times))
    for x in raw.T:
        y=sorted(v for v in x if v>0)
        for i,v in enumerate(x):
            if v>0: u[i]=max(u[i],(bisect_left(y,v)+bisect_right(y,v))/(2*len(y)))
    assert np.array_equal(u,z['U_score'])
    color=z['vectors'].tolist()
    lengths=[math.hypot(*a) for a in color]
    diff=0
    for i,t in enumerate(times):
        link=clock=0.
        if T:
            for b in [-2,-1,-.5,.5,1,2]:
                center=t+b*T
                a=bisect_left(times,center-25)
                h=bisect_right(times,center+25)
                if h==a: continue
                clock+=max(u[a:h])
                link+=max(u[j]*math.fsum(x*y for x,y in zip(color[i],color[j]))/(lengths[i]*lengths[j] or 1)
                          for j in range(a,h))
        diff=max(diff,abs(link/6-z['R'][i,0]),abs(clock/6-z['R'][i,1]))
    assert diff<1e-12
    return diff

def main(anchor):
    lock=json.loads(read(root/'lock.json',anchor))
    inputs={r['song']:r for r in lock['songs']}
    songs=json.loads(read(UP/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))['songs']
    st,_=libraries()
    detail={(r['song'],int(r['level']),int(r['tolerance']),r['method']):r for r in csv.DictReader((ev/'tiers.csv').read_text().splitlines())}
    report=json.loads((ev/'summary.json').read_bytes())
    stats={}
    count=matches=paths=0
    error=0
    for meta,midi in charts(songs):
        s=meta['meta']
        name=s['song']
        r=inputs.pop(name)
        with np.load(io.BytesIO(read(root/r['file'],r['sha256'])),allow_pickle=False) as z: z=dict(z)
        error=max(error,audit_features(z,r['period']))
        ts=z['times']
        count+=len(ts)
        x=z['U_score']
        charts_unique=list(dict.fromkeys(tuple(a) for a in st.chart_times(midi,s['duration_ms']).values()))
        for m,v in [('F',z['raw'][:,0]),('H',z['raw'][:,1]),('U',x),('link',x+z['R'][:,0]/2),('clock',x+z['R'][:,1]/2)]:
            t=ts[v>0]
            vals=v[v>0]
            selected=z[m]
            assert len(selected)==int(s['duration_ms']*.003) and all(np.diff(selected)>=100)
            assert set(selected)<=set(t)
            actual=math.fsum(vals[np.searchsorted(t,selected)])
            assert math.isclose(actual,optimum(t,vals,len(selected)),rel_tol=1e-11)
            paths+=1
            for w in (25,50):
                values=[]
                for i,y in enumerate(charts_unique):
                    q=detail.pop((name,i,w,m))
                    c=possible(t.tolist(),y,w)
                    a=min(len(selected),possible(t.tolist(),y,w,100))
                    h=possible(selected.tolist(),y,w)
                    assert [int(q[k]) for k in ('coverage','bound','hits','missing','constrained','ranking')]==[c,a,h,len(y)-c,c-a,a-h]
                    values.append(F(2*h,len(selected)+len(y)))
                    assert values[-1]==F(q['f1'])
                    matches+=1
                stats.setdefault((m,w),[]).append(statistics.mean(values))
    assert not inputs and not detail
    for (m,w),scores in stats.items():
        assert statistics.mean(scores)==F(report[str(w)]['macro'][m])
    def snapshot(p): return {f.name:f.read_bytes() for f in p.iterdir()}
    assert snapshot(ev)==snapshot(D/'recalc')
    print('candidates',count,'support_error',error,'paths',paths,'scores',matches,'identical',len(snapshot(ev)))

if __name__=='__main__': main(sys.argv[1])
