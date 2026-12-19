"""Separate SSC reconstruction, reverse matching and rank audit. No scoring code imports."""
import math,re,hashlib,sys,json,csv,statistics
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
from bisect import bisect_right
import numpy as np
if not __debug__: raise RuntimeError('no -O')
d=Path(__file__).resolve().parent
root=d/'run1/frozen'
ev=d/'run1/evaluation'
def lock(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b
def rows(name): return list(csv.DictReader((ev/(name+'.csv')).read_text(encoding='utf8').splitlines()))
def snapshot(p): return {f.name:f.read_bytes() for f in p.iterdir()}
assert snapshot(ev)==snapshot(d/'recalc')
sheets={'under':'d29fa1147bb9018b04ab1bfdbb7ef867d70baa2a1f4d748b54af7c00c377dac5',
        'mecha':'a594bd13b0728ecb2e9eb8e56ddb0e1744c0d2eef80466a42ea299703615e426',
        'spring':'df30022b90bd1f70d21ae4aca03e1f1236916a35aebc0f7147d82616022b2882'}
def parse(song):
    text=lock(d.parent/'sm5'/(song+'.ssc'),sheets[song]).decode('utf-8-sig')
    tags={}
    groups=[tags]
    for line in '\n'.join(t.split('//')[0] for t in text.splitlines()).split(';'):
        if not line.strip(): continue
        key,_,value=line.strip().partition(':')
        if key=='#NOTEDATA':
            tags={}
            groups.append(tags)
        else: tags[key]=value.strip()
    chart={}
    for block in groups[1:]:
        if block.get('#STEPSTYPE')!='dance-single': continue
        params=groups[0]|block
        tempos=[tuple(map(Q,seg.split('='))) for seg in params['#BPMS'].split(',')]
        assert tempos[0][0]==0 and all(not params.get(k) for k in ['#STOPS','#WARPS','#DELAYS','#FAKES'])
        pos=-Q(params['#OFFSET'])*1000
        start=0
        idx=0
        seq=[]
        for j,bar in enumerate(block['#NOTES'].split(',')):
            notes=bar.split()
            for i,note in enumerate(notes):
                if not any(c in '124' for c in note): continue
                beat=4*j+Q(i*4,len(notes))
                while idx+1<len(tempos) and tempos[idx+1][0]<=beat:
                    change=tempos[idx+1][0]
                    pos+=(change-start)*60000/tempos[idx][1]
                    start=change
                    idx+=1
                seq.append(float(pos+(beat-start)*60000/tempos[idx][1]))
        chart[block['#DIFFICULTY']]=seq
    assert len(chart)==5
    return chart
def hits(p,r,tol):
    j=len(p); n=0
    for x in r[::-1]:
        j=bisect_right(p,x+tol,0,j)
        if j and x-p[j-1]<=tol:
            j-=1
            n+=1
    return n
def rank(x):
    return [sum((a>b)-(a<b) for b in x) for a in x]
def rho(x,y):
    a,b=rank(x),rank(y)
    norm=math.sqrt(sum(i*i for i in a)*sum(i*i for i in b))
    return sum(i*j for i,j in zip(a,b))/norm if norm else 0.
def close(a,b): assert abs(float(a)-float(b))<1e-12,(a,b)
def bins(seq,n):
    hist=Counter(int(t//4000) for t in seq)
    return [hist[j] for j in range(n)]
def capacity(seq,g):
    last=-g; total=0
    for t in seq:
        if t-last>=g: total+=1; last=t
    return total
meta=json.loads(lock(root/'lock.json','0c1951492f9a65ff3c0af856d651557aa2474ef4eb0342c1155975c15aa2878a'))
ref={k:parse(k) for k in sheets}
report=json.loads((ev/'summary.json').read_bytes())
tiers={(x['song'],x['method'],x['level']):x for x in rows('tiers')}
windows={(x['song'],x['method'],x['level'],int(x['start'])):x for x in rows('windows')}
methods=['flux','nested','independent','fixed']
weight={'Beginner':3,'Easy':1,'Medium':1,'Hard':1,'Challenge':3}
metrics={m:{} for m in methods}
empty=Counter()
lost=[]
for k,refs in ref.items():
    item=meta['songs'][k]
    assert len(refs['Beginner'])-hits(refs['Challenge'],refs['Beginner'],25)==report['low_only'][k]
    lock(root/(k+'.npz'),item['sha256'])
    with np.load(root/(k+'.npz'),allow_pickle=False) as z:
        union=z['times'].tolist()
        flux=z['times'][z['raw'][:,0]>0].tolist()
        assert item['paths']['flux']['standard']==z['F'].tolist()
    n=item['ns']//(item['sr']*4)
    for m in methods:
        v=item['paths'][m]
        if m=='nested': assert set(v['light'])<=set(v['standard'])<=set(v['dense'])
        for pr,rate,g in [('light',2,180),('standard',3,100),('dense',5,60)]:
            if m=='fixed': rate,g=3,100
            seq=v[pr]
            assert min(np.diff(seq))>=g
            diff=item['ns']*rate//item['sr']-len(seq)
            assert diff>=0
            if diff:
                lost.append([k,m,pr,diff])
                assert m=='nested' and pr=='light' and capacity(v['standard'],g)==len(seq)
        agg=[Q(),Q(),0.,0.,Q(),Q()]
        for level,refseq in refs.items():
            pr={'Beginner':'light','Challenge':'dense'}.get(level,'standard')
            seq=v[pr]
            r=tiers.pop((k,m,level))
            pool=flux if m=='flux' else union
            assert set(seq)<=set(pool)
            x,y=bins(seq,n),bins(refseq,n)
            active=[j for j,c in enumerate(y) if c]
            corr=rho(x,y)
            corr2=rho([x[j] for j in active],[y[j] for j in active])
            close(corr,r['rho']);close(corr2,r['nonzero_rho'])
            for j,(a,b) in enumerate(zip(x,y)):
                w=windows.pop((k,m,level,j*4000))
                assert (a,b)==(int(w['pred']),int(w['ref']))
                if not b:
                    area='inner' if min(active)<j and refseq[-1]>=(j+1)*4000 else 'edge'
                    assert w['area']==area
                    empty[m,area]+=1
                    empty[m,'points']+=a
                    empty[m,'filled']+=int(a>0)
            f=[]
            for tau in (25,50):
                t=hits(seq,refseq,tau)
                assert t==int(r['hits'+str(tau)]) and hits(pool,refseq,tau)==int(r['pool_hits'+str(tau)])
                f.append(Q(2*t,len(seq)+len(refseq)))
                assert f[-1]==Q(r['f1'+str(tau)])
                if tau==25: precision,recall=Q(t,len(seq)),Q(t,len(refseq))
            agg=[a+b*weight[level]/9 for a,b in zip(agg,[*f,corr,corr2,precision,recall])]
        metrics[m][k]=agg
assert not tiers and not windows and lost==report['deficits']
total={}
for m in methods:
    total[m]=list(map(statistics.mean,zip(*metrics[m].values())))
    for v,key in zip(total[m],['f125','f150','rho','nonzero_rho','precision25','recall25']):
        a=report['macro'][m][key]
        if isinstance(v,Q): assert v==Q(a)
        else: close(v,a)
    r=next(x for x in rows('blank') if x['method']==m and x['area']=='all')
    assert (empty[m,'points'],empty[m,'filled'],empty[m,'inner']+empty[m,'edge'])==tuple(int(r[t]) for t in ('points','violations','total'))
f,a,i,c=[total[m] for m in methods]
verdict=dict(flux=a[0]>f[0],wins=sum(metrics['nested'][k][0]>metrics['flux'][k][0] for k in sheets)>=2,
             fixed=a[0]>c[0],independent=a[0]-i[0]>=Q(-1,100),wide=a[1]>=f[1],density=a[2]>f[2],
             blank=bool(empty['nested','inner']+empty['nested','edge']) and empty['nested','points']<=empty['flux','points'],full=not lost)
assert verdict==report['criteria'] and all(verdict.values())==report['primary_supported']
print('identical files',len(snapshot(ev)),'independent verdicts',verdict,'shortfall verified',lost)
print(empty)
