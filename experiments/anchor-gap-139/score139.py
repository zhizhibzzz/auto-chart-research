"""Privileged local replacement bounds, no corrected path serialization."""
import io,json,csv,sys,hashlib
from fractions import Fraction as F
from collections import Counter
from bisect import bisect_left,bisect_right
from pathlib import Path
from statistics import mean
import numpy as np
D=Path(__file__).resolve().parent
UP=D.parent/'stream-skeleton-138/run1'
PLAN='64bd2b3a98cbea847fdd7da5a0a694dd3297375dcf821da9e467d79c695f15ee'
LOCK='642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'
TIERS='baa4bad13e00e7cf8e26c6ce1df8f5cd91e47c82f130310886987bae28e6598b'
METHODS=('link','clock','F','H','U')

def read(p,h):
    x=p.read_bytes()
    if hashlib.sha256(x).hexdigest()!=h: raise ValueError(p)
    return x

def check(test,msg):
    if not test: raise ValueError(msg)

def choices(anchors,pool):
    check(all(t-s>=100 for s,t in zip(anchors,anchors[1:])),'spacing')
    return [[i for i in range(bisect_left(pool,t-45),bisect_right(pool,t+45))] for t in anchors]

def solve(ts,pool,options,hit,masks):
    prev={}; counts=Counter()
    for t,ids in zip(ts,options):
        j=bisect_left(pool,t)
        check(j in ids and pool[j]==t,'anchor')
        possible=[i for i in ids if hit[i]]
        if hit[j]: counts['original']+=1
        elif not possible: counts['empty']+=1
        elif any(masks[i]&masks[j] for i in possible): counts['overlap']+=1
        else: counts['different']+=1
        cur={}
        for i in ids:
            z=pool[i]
            a=max((v for u,v in prev.items() if z-u>=100),default=None) if prev else (0,0,0)
            if a is not None:
                cur[z]=(a[0]+hit[i],a[1]-(z!=t),a[2]-abs(z-t))
        prev=cur
    best,n,d=max(prev.values(),default=(0,0,0))
    return dict(L=best,changed=-n,abs_ms=-d,loose=len(ts)-counts['empty'],
                **{k:counts[k] for k in ('original','empty','overlap','different')})

def ratio(h,l,a): return F(l-h,a-h) if a>h else None

def avg(rows):
    def value(k):
        xs=[r[k] for r in rows if r[k] is not None]
        return mean(xs) if xs else None
    return {k:value(k) for k in ('ratio','F1','local_F1')}

def table(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()

def evaluate():
    read(D/'plan.md',PLAN)
    check((D/'plan.sha256').read_text().strip()==PLAN,'lock')
    root=D.parent/'phrase-choice-132'
    read(root/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(root))
    from build132 import inputs
    old={(r['song'],int(r['level']),r['method'],int(r['tolerance'])):r for r in csv.DictReader(
        io.StringIO(read(UP/'evaluation/tiers.csv',TIERS).decode()))}
    files={r['song']:r for r in json.loads(read(UP/'frozen/lock.json',LOCK))['songs']}
    out=[]; songs=[]; summary={}
    for meta,tiers in inputs():
        name=meta['song']
        f=files[name]
        raw=read(UP/'frozen'/f['file'],f['sha256'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as z: vals=dict(z)
        pool=vals['times'].tolist()
        masks=((vals['raw'][:,0]>0).astype(int)+2*(vals['raw'][:,1]>0)).tolist()
        for method in METHODS:
            ts=vals[method].tolist()
            opts=choices(ts,pool)
            for p,y in enumerate(tiers):
                hit=[int(bisect_right(y,t+25)>bisect_left(y,t-25)) for t in pool]
                stats=solve(ts,pool,opts,hit,masks)
                h=stats['original']
                a=int(old[name,p,'U',25]['bound'])
                l=stats['L']
                h50=int(old[name,p,method,50]['hits'])
                check(h==int(old[name,p,method,25]['hits']) and h<=l<=a and l<=stats['loose'],'bounds')
                check(stats['changed']>=l-h and stats['abs_ms']<=45*stats['changed'],'changes')
                record=dict(song=name,level=p,highest=int(p==len(tiers)-1),method=method,**stats,
                    ref=len(y),n=len(ts),A=a,H50=h50,L_minus_H50=l-h50,local_gain=l-h,residual=a-l,
                    ratio=ratio(h,l,a),F1=F(2*h,len(y)+len(ts)),local_F1=F(2*l,len(y)+len(ts)))
                out.append(record)
            songs.append(dict(song=name,method=method,**avg(out[-len(tiers):])))
    check(len(out)==125,'size')
    for m in METHODS:
        sub=[r for r in out if r['method']==m]
        each=[r for r in songs if r['method']==m]
        totals={k:sum(r[k] for r in sub) for k in ('original','L','A','H50','changed','loose','empty','overlap','different','local_gain','residual')}
        authors={a:avg([r for r in each if r['song'].startswith(a+':')]) for a in ('sectoid','muldjord')}
        q=dict(macro=avg(each),highest=avg([r for r in sub if r['highest']]),authors=authors,
               totals=totals,pooled=ratio(totals['original'],totals['L'],totals['A']),
               wins=sum(r['ratio'] is not None and r['ratio']>F(1,2) for r in each))
        summary[m]=q
        print(m,*(round(float(x['ratio']),6) for x in (q['macro'],*authors.values(),q['highest'])),q['wins'],round(float(q['pooled']),6))
    primary=summary['link']
    passes=lambda x:x is not None and x>F(1,2)
    tests=dict(half=passes(primary['macro']['ratio']),authors=all(passes(x['ratio']) for x in primary['authors'].values()),
               songs=primary['wins']>=6,pooled=passes(primary['pooled']))
    summary.update(tests=tests,primary_supported=all(tests.values()))
    print(tests,primary['totals'])
    return {'summary.json':json.dumps(summary,indent=2,default=str).encode(),'tiers.csv':table(out),
            'songs.csv':table(songs),'failures.csv':table([r for r in out if not passes(r['ratio'])])}
if __name__=='__main__':
    dest=Path(sys.argv[1])
    check(not dest.exists(),'exists')
    payload=evaluate()
    dest.mkdir(exist_ok=False)
    for name,raw in payload.items():
        with (dest/name).open('xb') as f: f.write(raw)
        read(dest/name,hashlib.sha256(raw).hexdigest())
