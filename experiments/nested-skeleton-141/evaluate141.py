"""Prespecified mapping from difficulty ranks to profiles, no tuning."""
from skeleton import D,PLAN,LOCK,PROFILES,locked,describe,save,as_csv,Path,json,sys
from statistics import mean
from fractions import Fraction as F
from bisect import bisect_left
from collections import Counter

def hits(path,y,w):
    i=n=0
    for t in path:
        i=bisect_left(y,t-w,i)
        if i<len(y) and y[i]<=t+w:
            i+=1
            n+=1
    return n

def subset(x,y):
    return F(len(set(x)&set(y)),len(x))

def aggregate(rows):
    return {k:mean(r[k] for r in rows) for k in ('mapped25','mapped50','retention','recall','light_std','std_dense','light_dense')}

def evaluate(lock):
    base=D.parent/'phrase-choice-132'
    locked(base/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(base))
    from build132 import inputs,libraries,check
    _,er=libraries()
    entries={r['song']:r for r in lock['songs']}
    scores=[]; details=[]; bysong=[]; budgets=[]
    for s,tiers in inputs():
        name=s['song']
        entry=entries.pop(name)
        paths=entry['paths']
        counts=describe(paths,s['n_samples'],s['rate'])
        check(counts==entry['counts'],'counts')
        for m,ps in counts.items():
            for pf,q in ps.items(): budgets.append(dict(song=name,method=m,profile=pf,**q))
        lo,hi=tiers[0],tiers[-1]
        keep=er.match_points(hi,lo)
        target=[t for t,ok in zip(hi,keep['labels']) if ok]
        mids=list(range(1,len(tiers)-1)) or list(range(len(tiers)))
        mapping={'light':[0],'standard':mids,'dense':[len(tiers)-1]}
        fixed={p:paths['independent']['standard'] for p in PROFILES}
        for m,v in {**paths,'fixed':fixed}.items():
            avg={}
            for w in (25,50):
                for profile,pred in v.items():
                    chosen=[]
                    for idx,y in enumerate(tiers):
                        n=hits(pred,y,w)
                        f1=F(2*n,len(y)+len(pred))
                        selected=idx in mapping[profile]
                        if selected: chosen.append(f1)
                        details.append(dict(song=name,method=m,profile=profile,w=w,level=idx,mapped=int(selected),
                                            truth=len(y),n=len(pred),hits=n,F1=f1))
                    avg[profile,w]=mean(chosen)
                    scores.append(dict(song=name,method=m,profile=profile,w=w,F1=avg[profile,w]))
            light,std,dense=[v[p] for p in PROFILES]
            match=hits(light,target,25)
            bysong.append(dict(song=name,method=m,applicable=int(len(tiers)>1),levels=len(tiers),
                               low=len(lo),high=len(hi),common=len(target),low_only=len(lo)-len(target),
                               retained=F(len(target),len(lo)),matched=match,
                               mapped25=mean(avg[p,25] for p in PROFILES),mapped50=mean(avg[p,50] for p in PROFILES),
                               retention=F(2*match,len(light)+len(target)),recall=F(match,len(target)),
                               light_std=subset(light,std),std_dense=subset(std,dense),light_dense=subset(light,dense)))
    check(not entries and len(details)==450,'scope')
    main=[r for r in bysong if r['applicable']]
    check(len(main)==21,'multi')
    report={}
    for method in ('independent','nested','fixed'):
        sub=[r for r in main if r['method']==method]
        report[method]=dict(macro=aggregate(sub),authors={a:aggregate([r for r in sub if r['song'].startswith(a+':')])
                                                         for a in ('sectoid','muldjord')})
        print(method,{k:round(float(v),6) for k,v in report[method]['macro'].items()})
    diff=[]
    for song in sorted({r['song'] for r in main}):
        ref={r['method']:r for r in main if r['song']==song}
        a,b=ref['nested'],ref['independent']
        diff.append(dict(song=song,delta25=a['mapped25']-b['mapped25'],delta50=a['mapped50']-b['mapped50'],
                         delta_retained=a['retention']-b['retention'],delta_fixed=a['mapped25']-ref['fixed']['mapped25']))
    wins=sum(r['delta_retained']>0 for r in diff)
    n,i,f=[report[m]['macro'] for m in ('nested','independent','fixed')]
    tests=dict(noninferior=n['mapped25']-i['mapped25']>=-F(1,100),fixed=n['mapped25']>f['mapped25'],
               retention=n['retention']>i['retention'],
               authors=all(report['nested']['authors'][a]['retention']>=report['independent']['authors'][a]['retention']
                           for a in ('sectoid','muldjord')),wins=wins>=5,
               structure=all(r['shortfall']==0 for r in budgets) and n['light_dense']==1)
    print(tests,wins)
    report.update(tests=tests,wins=wins,primary_supported=all(tests.values()))
    return {'summary.json':json.dumps(report,indent=2,default=str).encode(),'songs.csv':as_csv(bysong),
            'profiles.csv':as_csv(scores),'all_tiers.csv':as_csv(details),'budgets.csv':as_csv(budgets),
            'deltas.csv':as_csv(diff),'failures.csv':as_csv([r for r in diff if r['delta_retained']<=0 or r['delta25']<0])}

if __name__=='__main__':
    dest=Path(sys.argv[2])
    if dest.exists(): raise FileExistsError(dest)
    lock=json.loads(locked(D/'run1/frozen/paths.json',sys.argv[1]))
    if lock['plan']!=PLAN or lock['source']!=LOCK: raise ValueError('protocol')
    locked(D/'skeleton.py',lock['code'])
    locked(D/'freeze141.py',lock['freeze'])
    save(dest,evaluate(lock))
