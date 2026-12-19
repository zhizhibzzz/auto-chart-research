"""Timing evaluation against each unique chart. No influence on inference."""
from build138 import D,LOCAL,PLAN,RESEARCH,read,require,verify,write,np,io,sys,json,Path
from bisect import bisect_left,bisect_right
from collections import deque
from fractions import Fraction as F
from statistics import mean
import csv

HISTORY={'validation':'f07ede984b1e721daf4ee3e9a82874370f5d54ce24b8a9369e2c7ee9226cfe45',
         'test':'3898009eb78e9ed336e75f76bc4cd4ab25cc8f95644035c03144d10762d9fc03'}
METHODS=('F','H','U','link','clock')

def matched(pool,ref,w):
    j=hits=0
    for t in pool:
        while j<len(ref) and ref[j]<t-w: j+=1
        if j<len(ref) and ref[j]<=t+w:
            hits+=1
            j+=1
    return hits

def attainable(pool,ref,w,budget,spacing=100):
    # Insert chains only when their last candidate is old enough.
    tree=[0]*(len(ref)+1)
    pending=deque()
    best=0
    for t in pool:
        while pending and pending[0][0]<=t-spacing:
            _,i,k=pending.popleft()
            while i<len(tree):
                tree[i]=max(tree[i],k)
                i+=i&-i
        for j in range(bisect_left(ref,t-w),bisect_right(ref,t+w)):
            i=j
            val=0
            while i:
                val=max(val,tree[i])
                i-=i&-i
            pending.append((t,j+1,val+1))
            best=max(best,val+1)
    return min(budget,best)

def table(rows):
    o=io.StringIO(newline='')
    w=csv.DictWriter(o,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return o.getvalue().encode()

def mean_scores(rows):
    return {m:mean(r[m] for r in rows) for m in METHODS}

def score(lock):
    old=LOCAL/'phrase-choice-132'
    read(old/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(old))
    from build132 import inputs
    oldrows=[]
    for split,h in HISTORY.items():
        blob=read(RESEARCH/'data'/('sectoid_'+split+'.csv'),h)
        oldrows.extend(r for r in csv.DictReader(io.StringIO(blob.decode('utf-8-sig'))) if r['method']=='mix')
    outputs={r['song']:r for r in lock['songs']}
    metrics=[]; detail=[]; hist=[]; engineering=[]
    for meta,tiers in inputs():
        name=meta['song']
        r=outputs.pop(name)
        require(meta['duration_ms']==r['duration'],'duration')
        raw=read(D/'run1/frozen'/r['file'],r['sha256'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as f:
            data=dict(f)
        ts=data['times']
        pools={'F':ts[data['raw'][:,0]>0].tolist(),'H':ts[data['raw'][:,1]>0].tolist(),'U':ts.tolist()}
        for m in METHODS:
            pick=data[m].tolist()
            require(set(pick)<=set(pools.get(m,pools['U'])) and all(b-a>=100 for a,b in zip(pick,pick[1:])),'path')
            engineering.append(dict(song=name,method=m,n=len(pick),budget=r['budget'],gap=min(np.diff(pick),default=None)))
        for level,y in enumerate(tiers):
            for w in (25,50):
                results={}
                for src,pool in pools.items():
                    results[src]=(matched(pool,y,w),attainable(pool,y,w,r['budget']))
                q=dict(song=name,level=level,highest=int(level==len(tiers)-1),tolerance=w)
                for method in METHODS:
                    src=method if method in pools else 'U'
                    coverage,bound=results[src]
                    pick=data[method].tolist()
                    hits=matched(pick,y,w)
                    require(0<=hits<=bound<=coverage<=len(y),'count')
                    f1=F(2*hits,len(pick)+len(y))
                    q[method]=f1
                    detail.append(dict(**{k:q[k] for k in ('song','level','highest','tolerance')},
                        method=method,truth=len(y),budget=r['budget'],pool=len(pools[src]),selected=len(pick),
                        coverage=coverage,bound=bound,missing=len(y)-coverage,constrained=coverage-bound,
                        ranking=bound-hits,hits=hits,f1=f1))
                    if method=='F':
                        for rec in oldrows:
                            if rec['song']==meta['title'] and int(rec['reference'])==len(y):
                                require(int(rec['hits'+str(w)])==hits and int(rec['selected'])==len(pick) and
                                        int(rec['candidates'])==len(pools['F']) and (w!=25 or int(rec['covered25'])==coverage),'study 19')
                                hist.append(dict(song=name,base=rec['base'],w=w,selected=len(pick),hits=hits))
                metrics.append(q)
    require(not outputs and len(metrics)==50 and len(hist)==len(oldrows)*2==12,'closure')
    songs=[]; report={}
    for tol in (25,50):
        sub=[x for x in metrics if x['tolerance']==tol]
        each=[dict(song=name,tolerance=tol,**mean_scores([q for q in sub if q['song']==name])) for name in sorted({r['song'] for r in sub})]
        songs+=each
        report[str(tol)]=dict(macro=mean_scores(each),
            authors={a:mean_scores([x for x in each if x['song'].startswith(a+':')]) for a in ('sectoid','muldjord')},
            highest=mean_scores([x for x in sub if x['highest']]),lowest=mean_scores([x for x in sub if x['level']==0]),
            excluding={x['song']:mean_scores([y for y in each if y!=x]) for x in each})
        print(tol,{m:round(float(v),6) for m,v in report[str(tol)]['macro'].items()})
    a=report['25']['macro']; b=report['50']['macro']
    wins=sum(r['link']>r['F'] for r in songs if r['tolerance']==25)
    tests=dict(improvement=a['link']-a['F']>=F(1,50),union=a['link']>a['U'],rhythm=a['link']>a['clock'],
        authors=all(z['link']>z['F'] for z in report['25']['authors'].values()),six=wins>=6,
        loose=b['link']-b['F']>=-F(1,50),budget=all(q['n']==q['budget'] for q in engineering))
    print(wins,tests)
    report.update(tests=tests,primary_supported=all(tests.values()),wins=wins)
    return {'summary.json':json.dumps(report,default=str,indent=2).encode(),'tiers.csv':table(detail),
        'songs.csv':table(songs),'paths.csv':table(engineering),'history.csv':table(hist),
        'failures.csv':table([r for r in metrics if r['link']<=max(r['F'],r['U'],r['clock'])])}

if __name__=='__main__':
    verify()
    lock=json.loads(read(D/'run1/frozen/lock.json',sys.argv[1]))
    require(lock['plan']==PLAN,'plan')
    read(D/'build138.py',lock['code'])
    dest=Path(sys.argv[2])
    require(not dest.exists(),'existing')
    out=score(lock)
    dest.mkdir(exist_ok=False)
    for p,b in out.items(): write(dest/p,b)
