"""Evaluate locked acoustic paths and a dense, label-privileged bound."""
from build140 import D,PLAN,read,write,verify,grid,solve,METHODS,np,json,sys,io,Path
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from statistics import mean
import csv
BASE=D.parent/'anchor-gap-139/run1/evaluation/tiers.csv'
HASH='c28ae4e7892f883ce350a6f0a9c2cc11db0861400b5486702e981262d02088c9'
ALL=('base',*METHODS)
def need(ok,msg):
    if not ok: raise ValueError(msg)

def match(path,y,w):
    i=h=0
    for t in path:
        i=bisect_left(y,t-w,i)
        if i<len(y) and y[i]<=t+w:
            i+=1
            h+=1
    return h

def table(rows):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return b.getvalue().encode()

def avg(rows):
    result={}
    for m in [*ALL,'Q_F1','fraction']:
        values=[r[m] for r in rows if r[m] is not None]
        result[m]=mean(values) if values else None
    return result

def run(lock):
    old=D.parent/'phrase-choice-132'
    read(old/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(old))
    from build132 import inputs
    refs={(r['song'],int(r['level'])):r for r in csv.DictReader(io.StringIO(read(BASE,HASH).decode())) if r['method']=='link'}
    records={f['song']:f for f in lock['songs']}
    observations=[]; results=[]; changes=[]; aggregate={}
    for s,tiers in inputs():
        name=s['song']
        r=records.pop(name)
        with np.load(io.BytesIO(read(D/'run1/frozen'/r['file'],r['sha256'])),allow_pickle=False) as f: z=dict(f)
        paths={m:z[m].tolist() for m in ALL}
        a=paths['base']
        times=[grid(t,r['duration']) for t in a]
        for m,seq in paths.items():
            need(len(seq)==len(a) and all(y-x>=100 for x,y in zip(seq,seq[1:])) and
                 all(x in t for x,t in zip(seq,times)),'path')
            changes.append(dict(song=name,method=m,n=len(a),changed=sum(u!=v for u,v in zip(a,seq)),
                                abs_ms=sum(abs(u-v) for u,v in zip(a,seq))))
        for p,y in enumerate(tiers):
            prev=refs.pop((name,p))
            scores=[[int(bisect_right(y,t+25)>bisect_left(y,t-25)) for t in ts] for ts in times]
            q=-solve(a,times,scores)[0]
            h,l,b,h50=[int(prev[k]) for k in ('original','L','A','H50')]
            need(q>=l>=h and b>=l,'bound')
            den=len(y)+len(a)
            row=dict(song=name,level=p,n=len(a),ref=len(y),H=h,H50=h50,L=l,A=b,Q=q,Q_L=q-l,Q_H=q-h,
                     A_Q=b-q,Q_H50=q-h50,Q_F1=F(2*q,den),fraction=F(min(q,b)-l,b-l) if b!=l else None)
            for w in (25,50):
                for m,v in paths.items():
                    hits=match(v,y,w)
                    need(w!=25 or hits<=q,'Q')
                    if m=='base': need(hits==(h if w==25 else h50),'anchored match')
                    row[m+str(w)]=hits
                    row[m if w==25 else m+'_wide']=F(2*hits,den)
            observations.append(row)
        sub=observations[-len(tiers):]
        results.append(dict(song=name,**avg(sub),**{m+'_wide':mean(r[m+'_wide'] for r in sub) for m in ALL}))
    need(not refs and not records and len(observations)==25,'dataset')
    def describe(rows):
        return dict(**avg(rows),**{m+'_wide':mean(r[m+'_wide'] for r in rows) for m in ALL})
    macro=describe(results)
    authors={a:describe([r for r in results if r['song'].startswith(a+':')]) for a in ('sectoid','muldjord')}
    wins=sum(r['sustained']>r['base'] for r in results)
    tests=dict(improvement=macro['sustained']-macro['base']>=F(1,50),edge=macro['sustained']>macro['edge'],
               hold=macro['sustained']>macro['hold'],authors=all(r['sustained']>r['base'] for r in authors.values()),
               songs=wins>=6,wide=macro['sustained_wide']-macro['base_wide']>=-F(1,50),
               valid=len(changes)==len(results)*len(ALL))
    totals={k:sum(r[k] for r in observations) for k in ('H','H50','L','A','Q','Q_L','Q_H','A_Q','Q_H50')}
    totals['fraction']=F(sum(min(r['Q'],r['A'])-r['L'] for r in observations),totals['A']-totals['L'])
    aggregate.update(macro=macro,authors=authors,wins=wins,tests=tests,primary_supported=all(tests.values()),totals=totals)
    for tag,x in [('all',macro),*authors.items()]:
        print(tag,{k:round(float(v),5) if v is not None else None for k,v in x.items()})
    print(tests,wins,totals)
    return {'summary.json':json.dumps(aggregate,default=str,indent=2).encode(),
            'tiers.csv':table(observations),'songs.csv':table(results),'changes.csv':table(changes),
            'failures.csv':table([r for r in observations if r['sustained']<=max(r['base'],r['hold'],r['edge'])])}
if __name__=='__main__':
    verify()
    dest=Path(sys.argv[2])
    need(not dest.exists(),'exists')
    lock=json.loads(read(D/'run1/frozen/lock.json',sys.argv[1]))
    read(D/'build140.py',lock['code'])
    need(lock['plan']==PLAN,'plan')
    out=run(lock)
    dest.mkdir(exist_ok=False)
    for name,v in out.items(): write(dest/name,v)
