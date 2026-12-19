import io,json,sys
from pathlib import Path
from fractions import Fraction as F
from statistics import mean
from bisect import bisect_left
from hashlib import sha256
import numpy as np
D=Path(__file__).resolve().parent
A='0c86797c2810668b62168668bca0818c62964e468080c1d32085a31f2c147816'
P='8fb29bc8d33ae84d97ad08f63aff4ade119158c03be7587c4abaa243486072c7'
M=['flux','contrast','support','shift','beat']
PROFILES={'light':(2,180),'standard':(3,100),'dense':(5,60)}
def read(p,h):
    raw=p.read_bytes()
    if sha256(raw).hexdigest()!=h:raise ValueError(p)
    return raw
for src,file,h in [('natural-skeleton-142','score142.py','4e063497186652223a171a26e8569cda3bbb2e0bfef5c509d6a83f015e1b2838'),
                   ('phrase-choice-132','build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')]:
    folder=D.parent/src
    read(folder/file,h)
    sys.path.insert(0,str(folder))
from score142 import references,LEVELS,windows,rho,save,csvbytes
def refs():
    from build132 import inputs
    for s,tiers in inputs():
        n=len(tiers)
        indices=[[0],list(range(1,n-1)) or list(range(n)),[n-1]]
        yield s['song'],n>1,{k:{str(i):tiers[i] for i in ii} for k,ii in zip(PROFILES,indices)}
    for k,r in references():
        yield k,True,{p:{a:r[a] for a in aa} for p,aa in LEVELS.items()}
def match(p,r,w):
    i=0; used=set()
    for t in p:
        i=bisect_left(r,t-w,i)
        if i<len(r) and r[i]<=t+w:
            used.add(i)
            i+=1
    return used
def evaluate():
    root=D/'run1/frozen'
    lock=json.loads(read(root/'lock.json',A))
    if lock['plan']!=P:raise ValueError('plan')
    read(D/'plan.md',P)
    read(D/'freeze143.py',lock['code'])
    details=[]; paths=[]; songs=[]; swaps=[]
    for k,main,sets in refs():
        s=lock['songs'].pop(k)
        g=s['group']
        with np.load(io.BytesIO(read(root/s['file'],s['sha256'])),allow_pickle=False) as z:
            pool=set(z['t'].tolist())
        for m in M:
            res={}
            for pf,(rate,gap) in PROFILES.items():
                seq=s['paths'][m][pf]
                target=s['ns']*rate//s['sr']
                if not set(seq)<=pool or min(np.diff(seq))<gap or len(seq)>target: raise ValueError(k)
                key=dict(song=k,main=int(main),group=g,method=m,profile=pf)
                paths.append(dict(**key,count=len(seq),target=target,min_gap=int(min(np.diff(seq)))))
                part=[]
                for level,r in sets[pf].items():
                    ref=match(s['paths']['flux'][pf],r,25)
                    hit=match(seq,r,25)
                    wide=match(seq,r,50)
                    f=F(2,len(seq)+len(r))
                    w=windows(seq,r,s['ns']*1000/s['sr'])
                    row=dict(**key,level=level,n=len(r),hits25=len(hit),hits50=len(wide),gain=len(hit-ref),loss=len(ref-hit),
                             f25=f*len(hit),f50=f*len(wide),blank=sum(x['pred'] for x in w if not x['ref']),
                             rho=rho([x['pred'] for x in w],[x['ref'] for x in w]))
                    if m=='contrast':
                        for i in sorted(hit^ref):
                            swaps.append(dict(**key,level=level,index=i,time=r[i],change='gain' if i in hit else 'loss'))
                    details.append(row);part.append(row)
                res[pf]={q:mean(v[q] for v in part) for q in ['f25','f50','rho']}
            songs.append(dict(song=k,main=int(main),group=g,method=m,
                           **{q:mean(rec[q] for rec in res.values()) for q in ['f25','f50','rho']},
                           **{pf:res[pf]['f25'] for pf in PROFILES}))
    if lock['songs']:raise ValueError('omitted')
    stats={}; changes=[]
    for g,n in [('fof',7),('sm5',3)]:
        stats[g]={}
        for m in M:
            rows=[r for r in songs if r['group']==g and r['main'] and r['method']==m]
            if len(rows)!=n:raise ValueError('group')
            sub=[r for r in details if r['group']==g and r['main'] and r['method']==m]
            z={q:mean(r[q] for r in rows) for q in ['f25','f50','rho',*PROFILES]}
            z.update({q:sum(r[q] for r in sub) for q in ['gain','loss','blank']})
            stats[g][m]=z
            print(g,m,*[round(float(x),6) for x in z.values()])
        for row in songs:
            if row['method']!='contrast' or row['group']!=g:continue
            k=row['song']
            b=next(r for r in songs if r['method']=='flux' and r['song']==k)
            changes.append(dict(song=k,main=row['main'],group=g,**{q:row[q]-b[q] for q in ['f25','f50','rho',*PROFILES]}))
            print(k,*[round(float(changes[-1][q]),5) for q in ['f25','light','standard','dense']])
    def delta(g,q='f25',base='flux'):return stats[g]['contrast'][q]-stats[g][base][q]
    def both(q='f25',base='flux'):return mean(delta(g,q,base) for g in stats)
    wins={g:sum(r['main'] and r['group']==g and r['f25']>0 for r in changes) for g in stats}
    checks={g:delta(g)>0 for g in stats}
    checks.update(overall=both()>=F(1,100),win_fof=wins['fof']>=4,win_sm5=wins['sm5']>=2,
                  **{'wide_'+g:delta(g,'f50')>=F(-1,100) for g in stats},
                  **{m:both(base=m)>0 for m in M[2:]},light=both('light')>0,dense=both('dense')>=F(-1,100),
                  blank=delta('sm5','blank')<=0,budget=all(r['count']==r['target'] for r in paths))
    print('wins',wins,'delta',float(both()),'criteria',checks)
    summary=dict(groups=stats,wins=wins,delta=both(),criteria=checks,primary_supported=all(checks.values()))
    return {'summary.json':json.dumps(summary,default=str,indent=2,allow_nan=False).encode(),
            **{f+'.csv':csvbytes(a) for f,a in dict(tiers=details,changes=changes,songs=songs,budgets=paths,
               switches=swaps,failures=[r for r in changes if any(r[q]<0 for q in ['f25','f50',*PROFILES])]).items() if a}}
if __name__=='__main__':
    dest=Path(sys.argv[1])
    if dest.exists(): raise FileExistsError(dest)
    save(dest,evaluate())
