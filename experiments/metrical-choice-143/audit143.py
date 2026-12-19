"""Independent scalar neighborhood sums, suffix values, reverse matches, macro checks."""
import sys,math,csv,json,hashlib,io
from bisect import bisect_left,bisect_right
from pathlib import Path
from statistics import mean
from fractions import Fraction as F
from collections import Counter
import numpy as np
if not __debug__: raise RuntimeError('assertions required')
D=Path(__file__).resolve().parent
root=D/'run1/frozen'
ev=D/'run1/evaluation'
def snapshot(folder):return {f.name:f.read_bytes() for f in folder.iterdir()}
assert snapshot(ev)==snapshot(D/'recalc')
def read(p,h):
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==h
    return data
b=D.parent/'masked-phrase-131'
sys.path.insert(0,str(b))
read(b/'score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7')
read(b/'build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')
from score131 import charts,libraries
st,_=libraries()
meta=json.loads(read(b/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
refs={}
for r,mid in charts(meta['songs']):
    s=r['meta']
    seqs=st.chart_times(mid,s['duration_ms'])
    refs[s['song']]=list(dict.fromkeys(tuple(x) for x in seqs.values()))
file=D.parents[1]/'research/sm5_data.py'
read(file,'c986013b7253a530f8954b8adc901e36eb4e636251b9b4ddbccf8ae83102586b')
sys.path.insert(0,str(file.parent))
import sm5_data
levels=['Beginner','Easy','Medium','Hard','Challenge']
for k,item in sm5_data.SONGS.items():
    v={l:r for l,_,r in sm5_data.charts(read(D.parent/'sm5'/(k+'.ssc'),item[-1]).decode('utf-8-sig'))}
    refs[k]=[v[l] for l in levels]
def context(t,x,period):
    def point(j,delta):
        center=t[j]+delta
        return max((x[k] for k in range(bisect_left(t,center-25),bisect_right(t,center+25)) if k!=j),default=0.)
    return np.array([[math.fsum(point(j,a*period) for a in offsets)/8 for j in range(len(t))]
                     for offsets in ((-4,-3,-2,-1,1,2,3,4),(-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5))])
def opt(t,w,path,gap):
    x=np.asarray(t)
    ix=np.searchsorted(x,path)
    assert x[ix].tolist()==path and min(np.diff(path))>=gap
    successor=x.searchsorted(x+gap)
    dp=np.zeros(len(x)+1)
    for _ in path:
        dp[:-1]=np.maximum.accumulate((w+dp[successor])[::-1])[::-1]
        dp[-1]=-np.inf
    assert abs(dp[0]-math.fsum(w[ix]))<1e-7
def hit(path,r,w):
    j=len(path)
    count=0
    for t in reversed(r):
        j=bisect_right(path,t+w,0,j)
        if j and path[j-1]>=t-w:count+=1;j-=1
    return count
def forward(path,r):
    i=0; a=set()
    for j,t in enumerate(r):
        while i<len(path) and path[i]<t-25:i+=1
        if i<len(path) and path[i]<=t+25:i+=1;a.add(j)
    return a
def upstream():
    for name,h in [('stream-skeleton-138','642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'),
                   ('natural-skeleton-142','0c1951492f9a65ff3c0af856d651557aa2474ef4eb0342c1155975c15aa2878a')]:
        base=D.parent/name/'run1/frozen'
        songs=json.loads(read(base/'lock.json',h))['songs']
        if isinstance(songs,list):songs={r['song']:r for r in songs}
        for k,r in songs.items():
            with np.load(io.BytesIO(read(base/r.get('file',k+'.npz'),r['sha256'])),allow_pickle=False) as z:
                idx=z['raw'][:,0]>0
                yield k,r,z['times'][idx].tolist(),z['raw'][idx,0].tolist(),z['F'].tolist()
lock=json.loads(read(root/'lock.json','0c86797c2810668b62168668bca0818c62964e468080c1d32085a31f2c147816'))
report=json.loads((ev/'summary.json').read_bytes())
rows={(a['song'],a['method'],a['profile'],a['level']):a for a in csv.DictReader((ev/'tiers.csv').read_text().splitlines())}
n=0; total=0; stats={}; blank=Counter()
for k,s,t,x,base in upstream():
    rec=lock['songs'].pop(k)
    seqs=refs.pop(k)
    group='sm5' if k in sm5_data.SONGS else 'fof'
    ns=s['ns'] if group=='sm5' else s['shape'][0]
    T=s['period']
    assert rec['T']==T and ns==rec['ns'] and rec['sr']==s['sr'] and rec['group']==group
    assert rec['paths']['flux']['standard']==base
    if group=='sm5': assert s['paths']['flux']==rec['paths']['flux']
    levels_here=levels if group=='sm5' else list(map(str,range(len(seqs))))
    with np.load(io.BytesIO(read(root/rec['file'],rec['sha256'])),allow_pickle=False) as zz:
        z={a:zz[a] for a in zz.files}
    assert z['t'].tolist()==t and z['x'].tolist()==x
    cache={}
    for pr,d,g,idx in [('light',2,180,[0]),('standard',3,100,list(range(1,len(seqs)-1)) or list(range(len(seqs)))),('dense',5,60,[len(seqs)-1])]:
        L=min((T*2**a for a in range(-5,6)),key=lambda v:(max(v*d/1000,1000/(v*d)),-v))
        assert L==rec['periods'][pr]
        for p,pf in [(L,pr),(T,'global')]:
            if p not in cache:cache[p]=context(t,x,p)
            np.testing.assert_allclose(cache[p],z[pf],rtol=1e-13,atol=1e-13)
        a,b=cache[L];u,v=cache[T];y=np.array(x)
        for m,w in dict(flux=y,contrast=y+a-b,support=y+a,shift=y+b,beat=y+u-v).items():
            path=rec['paths'][m][pr]
            assert len(path)==ns*d//s['sr']
            opt(t,w,path,g); n+=1
            scores=[]
            for j in idx:
                r=seqs[j]
                row=rows.pop((k,m,pr,levels_here[j]))
                got=forward(path,r)
                before=forward(rec['paths']['flux'][pr],r)
                assert len(got-before)==int(row['gain']) and len(before-got)==int(row['loss'])
                cnt=[hit(path,r,tau) for tau in (25,50)]
                assert cnt[0]==len(got) and cnt==[int(row['hits25']),int(row['hits50'])]
                scores.append([F(2*h,len(r)+len(path)) for h in cnt])
                assert scores[-1]==[F(row['f25']),F(row['f50'])]
                occupied={int(t0//4000) for t0 in r}
                gap=sum(t0//4000 not in occupied and t0//4000<ns//(s['sr']*4) for t0 in path)
                assert gap==int(row['blank'])
                total+=1
                if len(seqs)>1: blank[group,m]+=gap
            if len(seqs)>1:
                stats.setdefault((group,m),{}).setdefault(k,{})[pr]=list(map(mean,zip(*scores)))
assert not rows and not refs and not lock['songs']
def macro(g,m,i=0,key=None):
    return {k:mean(w[i] for p,w in vals.items() if key is None or p==key) for k,vals in stats[g,m].items()}
for (g,m) in stats:
    r=report['groups'][g][m]
    assert r['blank']==blank[g,m]
    for col,j,pf in [('f25',0,None),('f50',1,None),('light',0,'light'),('standard',0,'standard'),('dense',0,'dense')]:
        assert mean(macro(g,m,j,pf).values())==F(r[col])
def diff(g,m='flux',idx=0,p=None):
    a=macro(g,'contrast',idx,p);b=macro(g,m,idx,p)
    return [a[k]-b[k] for k in a]
def both(m='flux',p=None):return (mean(diff('sm5',m,0,p))+mean(diff('fof',m,0,p)))/2
checks=dict(overall=both()>=F(1,100),light=both(p='light')>0,dense=both(p='dense')>=F(-1,100),
            blank=blank['sm5','contrast']<=blank['sm5','flux'],budget=n==165)
for g in ['fof','sm5']:
    checks[g]=sum(diff(g))>0
    wins=sum(u>0 for u in diff(g))
    assert wins==report['wins'][g]
    checks['win_'+g]=wins*2>=len(diff(g))
    checks['wide_'+g]=mean(diff(g,idx=1))>=F(-1,100)
    gains={k:float(v-macro(g,'flux')[k]) for k,v in macro(g,'support').items()}
    print('secondary support minus flux',g,gains)
for m in ['support','beat','shift']: checks[m]=both(m)>0
assert checks==report['criteria'] and all(checks.values())==report['primary_supported']
print('verified',n,'paths',total,'mapped references',len(snapshot(ev)),'identical files',checks)
