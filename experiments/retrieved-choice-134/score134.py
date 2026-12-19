"""Retrieval-to-choice diagnostic using fixed, audio-only reference rankings."""
import sys,hashlib,io,csv,json,math
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
D=Path(__file__).resolve().parent
BASE=D.parent/'phrase-choice-132'
RANK=D.parent/'phrase-retrieval-133/run1/frozen/rankings.json'
def verify(p,h):
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=h: raise ValueError(p)
    return raw
PLAN='2bcc55bc3568f0be37e32ed7a3dede06f5cf6c73dc8418fa61472c37e0e27ce7'
verify(D/'plan.md',PLAN)
if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
verify(BASE/'build132.py','e644a729fcfc95609ec67340799a570c3c48eabcad3f55f06be2e169652574e2')
sys.path.insert(0,str(BASE))
from build132 import inputs,libraries,locate,write,check
MODES=('context','near','inside','all')
VALUES=('same','reverse','tie','missing')
SCORE=dict(same=F(1),reverse=F(),tie=F(1,2),missing=F(1,2))

def direction(query,a,b):
    return 'tie' if a==b else 'same' if a==query else 'reverse'

def mirror(g,order):
    k=2*g-order['context'][0]
    return k if k in order['near'] else None

def difference(a,b):
    dx=SCORE[a]-SCORE[b]
    x,y=SCORE[a]!=F(1,2),SCORE[b]!=F(1,2)
    return dict(both=dx if x and y else F(),only_context=dx if x and not y else F(),
                only_near=dx if not x and y else F())

def measures(g,order,choices):
    refs=order['near']
    counter=Counter(choices.get(h,'missing') for h in refs)
    out={}
    for m in MODES:
        c=counter if m=='all' else Counter([choices.get(order[m][0],'missing')])
        n=sum(c.values())
        out[m]=sum(SCORE[k]*v for k,v in c.items())/n
        for key in VALUES: out[m+'_'+key]=F(c[key],n)
    a,b=(choices.get(order[m][0],'missing') for m in ('context','near'))
    out.update(difference(a,b))
    h=mirror(g,order)
    return out,(None if h is None else dict(context=SCORE[a],mirror=SCORE[choices.get(h,'missing')]))

def avg(rows):
    return {k:sum((x[k] for x in rows),F())/len(rows) for k in rows[0]}

def interpret(q):
    z=q.copy()
    for m in MODES:
        n=q[m+'_same']+q[m+'_reverse']
        z[m+'_directed']=n
        z[m+'_conditional']=q[m+'_same']/n if n else None
        check(q[m]==q[m+'_same']+(1-n)/2,'partition')
    z['delta']=q['context']-q['near']
    check(z['delta']==q['both']+q['only_context']+q['only_near'],'delta')
    return z

def csvfile(rows):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()

def reduce_groups(groups):
    bypair=defaultdict(list)
    for (s,p,g),data in groups.items(): bypair[s,p].append(data)
    pairs={k:avg(v) for k,v in bypair.items()}
    songs={s:avg([q for (name,p),q in pairs.items() if name==s]) for s in sorted({s for s,p in pairs})}
    return pairs,songs

def main(dest):
    check(not dest.exists(),'exists')
    _,er=libraries()
    rankings=json.loads(verify(RANK,'a565110a688f77a4fdcc7d5701b9b95522bbf7825d33a93d9e902f4fd2dfbc02'))['data']
    root=BASE/'run1/frozen'
    entries=json.loads(verify(root/'lock.json','dba167a2f5119f34a6d35b87cb6129d94379275a1ad0526618cce06bfee46008'))['entries']
    ix={(r['song'],r['pair']):r for r in entries}
    queries=defaultdict(list)
    mirrored=defaultdict(list)
    excluded=Counter()
    for s,tiers in inputs():
        song=s['song']
        ranks=rankings[song]
        for p,(low,high) in enumerate(zip(tiers,tiers[1:])):
            labels=er.match_points(high,low)['labels']
            positions=[locate(t,s['period_ms'],s['pulse_phase_ms'])[0] for t in high]
            r=ix.pop((song,p))
            for g,i,j,a,b,_ in json.loads(verify(root/r['file'],r['sha256']))['records']:
                if str(g) not in ranks:
                    excluded['no_rank']+=1
                    continue
                if labels[i]==labels[j]:
                    excluded['no_choice']+=1
                    continue
                choices={positions[u]:direction(labels[i],labels[u],labels[v]) for u,v in a+b}
                check(len(choices)==len(a)+len(b),'one per ref')
                row,extra=measures(g,ranks[str(g)],choices)
                queries[song,p,g].append(row)
                if extra: mirrored[song,p,g].append(extra)
    check(not ix,'all pairs')
    groups={k:avg(rr) for k,rr in queries.items()}
    pairs,songs=reduce_groups(groups)
    group_rows=[dict(song=s,pair=p,g=g,n=len(queries[s,p,g]),**interpret(q)) for (s,p,g),q in groups.items()]
    pair_rows=[dict(song=s,pair=p,**interpret(q)) for (s,p),q in pairs.items()]
    size=Counter(s for s,p,g in groups)
    song_rows=[dict(song=s,n=size[s],**interpret(q)) for s,q in songs.items()]
    macro=interpret(avg(list(songs.values())))
    authors={a:interpret(avg([q for k,q in songs.items() if k.startswith(a+':')])) for a in ('sectoid','muldjord')}
    leave={s:interpret(avg([v for k,v in songs.items() if k!=s])) for s in songs}
    enough=Counter(s.split(':')[0] for s in songs if size[s]>=20)
    tests=dict(coverage=sum(enough.values())>=6 and all(enough[a]>=2 for a in authors),
               above_all=macro['context']>macro['all'],near=macro['delta']>=F(3,100),
               authors=min(q['delta'] for q in authors.values())>0,
               leave=min(q['delta'] for q in leave.values())>0,both=macro['both']>=0)
    _,alt=reduce_groups({k:avg(v) for k,v in mirrored.items()})
    allrows=[q for z in queries.values() for q in z]
    result=dict(excluded=excluded,queries=len(allrows),groups=len(groups),pairs=len(pairs),macro=macro,
                pooled=interpret(avg(allrows)),authors=authors,excluding=leave,tests=tests,primary_supported=all(tests.values()),
                mirror=dict(groups=len(mirrored),queries=sum(map(len,mirrored.values())),songs=alt,macro=avg(list(alt.values()))))
    dest.mkdir(exist_ok=False)
    for name,v in [('groups',group_rows),('pairs',pair_rows),('songs',song_rows),
                   ('failures',[x for x in group_rows if x['delta']<=0])]:
        write(dest/(name+'.csv'),csvfile(v))
    write(dest/'summary.json',json.dumps(result,indent=2,default=str).encode())
    print(tests,len(allrows),len(groups),len(pairs),size,excluded)
    for name,q in [('overall',macro),*authors.items(),('pooled',result['pooled'])]:
        print(name,*(round(float(q[f]),6) for f in (*MODES,'delta','both','only_context','only_near')))
    print('mirror',len(mirrored),*[float(x) for x in result['mirror']['macro'].values()])
if __name__=='__main__': main(Path(sys.argv[1]))
