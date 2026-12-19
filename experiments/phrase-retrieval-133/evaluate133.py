import csv,argparse,math
from fractions import Fraction as F
from collections import defaultdict
from retrieve133 import D,P,UP,verify,check,write,LOCK,Path,io,json

def patterns(seq,T,phase):
    m=defaultdict(list)
    for t in seq:
        g,b=divmod(math.floor(12*(t-phase)/T+.5),48)
        m[g].append(b)
    return {g:tuple(v) for g,v in m.items() if len(v)>=2 and len(set(v))==len(v)}

def score(g,order,pat):
    hit={j for j in order['near'] if pat.get(j)==pat[g]}
    q=dict(reachable=int(bool(hit)),chance=F(len(hit),len(order['near'])))
    for m,ls in order.items():
        rank=next((i for i,k in enumerate(ls,1) if k in hit),0)
        q[m]=int(rank==1)
        q[m+'3']=int(0<rank<=3)
        q[m+'_rank']=rank or ''
    return q

fields='reachable chance context context3 near near3 inside inside3'.split()
def macro(rows):
    return {f:sum((r[f] for r in rows),F())/len(rows) if rows else None for f in fields}

def csv_bytes(rows):
    o=io.StringIO(newline='')
    w=csv.DictWriter(o,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return o.getvalue().encode()

def run(data):
    verify(UP/'score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7')
    from score131 import charts,raw_csv,libraries
    st,er=libraries()
    known={(r['song'],int(r['tier_base'])):r['series_hash'] for r in raw_csv('tier_map.csv')}
    rows=[]; songs=[]; subset=[]
    for rec,raw in charts(LOCK['songs']):
        s=rec['meta']
        name=s['song']
        seq=st.chart_times(raw,s['duration_ms'])
        high=max(seq)
        check(high==max(k for n,k in known if n==name) and er.series_sha(seq[high])==known[name,high],'chart')
        pat=patterns(seq[high],s['period_ms'],s['pulse_phase_ms'])
        d=data[name]
        local=[]
        for g,ranks in d.items():
            g=int(g)
            eligible={int(k) for k in d if abs(g-int(k))>=4}
            check(all(set(ls)==eligible and len(ls)==len(eligible) for ls in ranks.values()),'ranks')
            if g in pat: local.append(dict(song=name,group=g,**score(g,ranks,pat)))
        rows.extend(local)
        can=[r for r in local if r['reachable']]
        songs.append(dict(song=name,base=high,available=len(d),queries=len(local),possible=len(can),**macro(local)))
        subset.append(dict(song=name,queries=len(can),**macro(can)))
    check(len(songs)==8 and all(r['queries'] for r in songs),'coverage')
    m=macro(songs)
    authors={a:macro([q for q in songs if q['song'].startswith(a+':')]) for a in ('sectoid','muldjord')}
    def win(r): return r['context']>max(r['near'],r['chance'])
    n=sum(map(win,songs))
    tests=dict(coverage=min(r['possible'] for r in songs)>=20,chance=m['context']-m['chance']>=F(15,100),
               near=m['context']>m['near'],authors=all(map(win,authors.values())),six=n>=6)
    report=dict(tests=tests,primary_supported=all(tests.values()),wins=n,macro=m,authors=authors,
                pooled=macro(rows),reachable_macro=macro([s for s in subset if s['queries']]))
    print(tests,n)
    for r in [*songs,dict(song='macro',**m),dict(song='reachable',**report['reachable_macro'])]:
        print(r['song'],r.get('queries'),r.get('possible'),*[round(float(r[k]),5) for k in fields])
    return {'queries.csv':csv_bytes(rows),'songs.csv':csv_bytes(songs),'reachable.csv':csv_bytes(subset),
            'failures.csv':csv_bytes([r for r in rows if not r['context']]),
            'summary.json':json.dumps(report,indent=2,default=str).encode()}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('anchor')
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    check(not args.out.exists(),'exists')
    frozen=json.loads(verify(D/'run1/frozen/rankings.json',args.anchor))
    check(frozen['plan']==P,'plan')
    verify(D/'retrieve133.py',frozen['code'])
    files=run(frozen['data'])
    args.out.mkdir(exist_ok=False)
    for name,v in files.items(): write(args.out/name,v)
