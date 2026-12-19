from build135 import D,PLAN,read,write,verify,json,io,Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import combinations
import sys,csv

def outcome(keep,drop):
    return F((keep>drop)-(keep<drop)+1,2)

def trial(x,y):
    q={k:outcome(v,y[k]) for k,v in x.items()}
    a,b=q['local'],q['consensus']
    q.update(gain=max(b-a,0),loss=max(a-b,0),break_tie=int(a==F(1,2) and a!=b),
             create_tie=int(b==F(1,2) and a!=b),correct=int(b==1 and a==0),damage=int(a==1 and b==0))
    return q

def mean(rows):
    return {k:sum((x[k] for x in rows),F())/len(rows) for k in rows[0]} if rows else {}

def table(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()

def analyze(data):
    base=D.parent/'phrase-choice-132'
    read(base/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(base))
    from build132 import inputs,libraries,locate,check
    _,er=libraries()
    previously=read(D.parent/'retrieved-choice-134/evaluation/groups.csv','2a09f134c3efe12f254978404ba2253807bacbe250fe5db48f0645a9ac2febb1')
    closure={(r['song'],int(r['pair']),int(r['g'])):int(r['n']) for r in csv.DictReader(io.StringIO(previously.decode()))}
    store={m:defaultdict(list) for m in ('all','equal','different')}
    for s,tiers in inputs():
        name=s['song']
        for p,(low,high) in enumerate(zip(tiers,tiers[1:])):
            y=er.match_points(high,low)['labels']
            slots=defaultdict(list)
            for i,t in enumerate(high):
                g,u=locate(t,s['period_ms'],s['pulse_phase_ms'])
                if str(g) in data[name]: slots[g].append((u,y[i]))
            for g,events in slots.items():
                if len(events)!=len(dict(events)): continue
                grid=data[name][str(g)]
                for (u,a),(v,b) in combinations(events,2):
                    if a==b: continue
                    q=trial(grid[u],grid[v]) if a else trial(grid[v],grid[u])
                    store['all'][name,p,g].append(q)
                    store['equal' if grid[u]['meter']==grid[v]['meter'] else 'different'][name,p,g].append(q)
    check({k:len(v) for k,v in store['all'].items()}==closure,'group closure')
    report={}; group_rows=[]; song_rows=[]
    for cond,buckets in store.items():
        pairs=defaultdict(list)
        for (s,p,g),rows in buckets.items():
            q=mean(rows)
            check(q['gain']-q['loss']==q['consensus']-q['local'],'decomposition')
            group_rows.append(dict(subset=cond,song=s,pair=p,g=g,n=len(rows),**q))
            pairs[s,p].append(q)
        songs={s:mean([mean(rr) for (t,p),rr in pairs.items() if t==s]) for s in sorted({s for s,p in pairs})}
        size=Counter(s for s,p,g in buckets)
        song_rows.extend(dict(subset=cond,song=s,n=size[s],**q) for s,q in songs.items())
        macro=mean(list(songs.values()))
        report[cond]=dict(macro=macro,groups=len(buckets),counts=size,n=sum(map(len,buckets.values())),
                          authors={a:mean([v for s,v in songs.items() if s.startswith(a+':')]) for a in ('sectoid','muldjord')},
                          pooled=mean([r for v in buckets.values() for r in v]),
                          excluding={s:mean([q for t,q in songs.items() if t!=s]) for s in songs})
        print(cond,len(buckets),report[cond]['n'],{k:round(float(v),6) for k,v in macro.items()})
    m=report['all']['macro']
    e=report['equal']['macro']
    po=report['all']['pooled']
    tests=dict(half=m['consensus']>F(1,2),increment=m['consensus']-m['local']>=F(1,50),
               near=m['consensus']>m['near'],meter=m['consensus']>m['meter'],
               authors=all(x['consensus']>x['local'] for x in report['all']['authors'].values()),
               coverage=sum(n>=10 for n in report['equal']['counts'].values())>=5,
               equal_half=e['consensus']>F(1,2),equal_local=e['consensus']>e['local'],
               pooled=po['consensus']>=po['local'])
    print(tests)
    report.update(tests=tests,primary_supported=all(tests.values()))
    return {'summary.json':json.dumps(report,default=str,indent=2).encode(),
            'groups.csv':table(group_rows),'songs.csv':table(song_rows),
            'failures.csv':table([r for r in group_rows if r['consensus']<=r['local'] or r['consensus']<=F(1,2)])}

if __name__=='__main__':
    verify()
    dest=Path(sys.argv[2])
    if dest.exists(): raise FileExistsError(dest)
    frozen=json.loads(read(D/'run1/frozen/scores.json',sys.argv[1]))
    read(D/'build135.py',frozen['code'])
    if frozen['plan']!=PLAN: raise ValueError('plan')
    results=analyze(frozen['data'])
    dest.mkdir(exist_ok=False)
    for file,v in results.items(): write(dest/file,v)
