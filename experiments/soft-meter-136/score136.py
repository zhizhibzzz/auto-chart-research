from build136 import D,BASE,PLAN,verify,read,write,json,sys,Path
from fractions import Fraction as F
from collections import Counter,defaultdict
import io,csv,itertools

def win(a,b): return F(1+(a>b)-(a<b),2)
def compare(a,b):
    x,h,s=a
    y,k,t=b
    return dict(local=win(x,y),hard=win(h,k),soft=win(s,t),hard_local=win((h,x),(k,y)),
                soft_local=win((s,x),(t,y)),hard_tie=int(h==k),soft_tie=int(s==t))
def avg(rows):
    return {k:sum((r[k] for r in rows),F())/len(rows) for k in rows[0]} if rows else {}
def csvfile(rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()

def evaluate(data):
    base=D.parent/'phrase-choice-132'
    read(base/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
    sys.path.insert(0,str(base))
    from build132 import inputs,libraries,locate,check
    _,er=libraries()
    history=read(BASE/'evaluation/groups.csv','0bc9300ce3c1472e088d03f4297ec78fd91d9455e83904d8928024472e3bb132')
    old={(r['song'],int(r['pair']),int(r['g'])):r for r in csv.DictReader(io.StringIO(history.decode())) if r['subset']=='all'}
    bins={m:defaultdict(list) for m in ('all','equal','different')}
    mod=defaultdict(Counter)
    for meta,tiers in inputs():
        song=meta['song']
        for p,(low,high) in enumerate(zip(tiers,tiers[1:])):
            events=defaultdict(list)
            for t,y in zip(high,er.match_points(high,low)['labels']):
                g,u=locate(t,meta['period_ms'],meta['pulse_phase_ms'])
                if str(g) in data[song]: events[g].append((u,y))
            for g,e in events.items():
                if len(e)!=len(dict(e)): continue
                grid=data[song][str(g)]
                for (a,i),(b,j) in itertools.combinations(e,2):
                    if i==j: continue
                    u,v=(a,b) if i else (b,a)
                    mod[song][str(u%3)+','+str(v%3)]+=1
                    q=compare(grid[u],grid[v])
                    for tag in ('all','equal' if q['hard_tie'] else 'different'):
                        bins[tag][song,p,g].append(q)
    groups=[]; songs=[]; report={'mod3':mod}
    for subset,entries in bins.items():
        pairs=defaultdict(list)
        for (song,p,g),v in entries.items():
            m=avg(v)
            if subset=='all':
                r=old.pop((song,p,g))
                check(int(r['n'])==len(v) and all(m[k]==F(r[q]) for k,q in [('local','local'),('hard','meter'),('hard_local','meter_local')]),'closure')
            groups.append(dict(subset=subset,song=song,pair=p,g=g,n=len(v),**m))
            pairs[song,p].append(m)
        score={s:avg([avg(rs) for (name,p),rs in pairs.items() if name==s]) for s in sorted({s for s,p in pairs})}
        songs.extend(dict(subset=subset,song=s,**m) for s,m in score.items())
        report[subset]=dict(macro=avg(list(score.values())),pooled=avg([q for v in entries.values() for q in v]),
                authors={a:avg([m for s,m in score.items() if s.startswith(a+':')]) for a in ('sectoid','muldjord')})
        print(subset,*(round(float(f),6) for f in report[subset]['macro'].values()))
    check(not old,'missing groups')
    allq=report['all']
    def gap(m): return m['soft_local']-m['hard_local']
    a,b=[allq['authors'][k] for k in ('sectoid','muldjord')]
    tests=dict(improvement=gap(allq['macro'])>0,sectoid_margin=gap(a)>=F(3,100),
               sectoid_songs=sum(gap(x)>0 for x in songs if x['subset']=='all' and x['song'].startswith('sectoid:'))>=2,
               sectoid_half=a['soft']>F(1,2),muldjord=gap(b)>=-F(1,50),pooled=gap(allq['pooled'])>=0)
    report.update(tests=tests,primary_supported=all(tests.values()))
    print(tests)
    for x in (a,b,allq['pooled']): print({k:round(float(v),6) for k,v in x.items()})
    return {'summary.json':json.dumps(report,default=str,indent=2).encode(),'groups.csv':csvfile(groups),
            'songs.csv':csvfile(songs),'failed_groups.csv':csvfile([x for x in groups if gap(x)<=0])}
if __name__=='__main__':
    verify()
    dest=Path(sys.argv[2])
    if dest.exists(): raise FileExistsError(dest)
    lock=json.loads(read(D/'run1/frozen/grid.json',sys.argv[1]))
    read(D/'build136.py',lock['code'])
    if lock['plan']!=PLAN: raise ValueError('plan')
    payload=evaluate(lock['data'])
    dest.mkdir(exist_ok=False)
    for name,b in payload.items(): write(dest/name,b)
