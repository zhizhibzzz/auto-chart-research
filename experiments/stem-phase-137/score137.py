from measure137 import PLAN,D,read,write,verify,Path,io,csv,json
from fractions import Fraction as F
from collections import Counter
from statistics import mean,median
import sys

def delta(a,b): return (a-b+.5)%1-.5
def vote(dg,db): return F(1,2) if abs(dg-db)<=1e-12 else F(int(db<dg))
def score(r):
    row={k:v for k,v in r.items() if k!='z'}
    row.update(status='boundary',offset_ms='',distance='',dg='',db='',B='')
    if r['z'] is None: return row
    if any(p is None for p in r['z']): return dict(row,status='silent')
    if min(z[2] for z in r['z'])<.05: return dict(row,status='weak')
    g,b,m=(z[3] for z in r['z'])
    d=delta(b,g)
    dg,db=abs(delta(m,g)),abs(delta(m,b))
    row.update(status='conflict' if abs(d)>=1/12 else 'close',offset_ms=d*r['T']/r['k'],
               distance=abs(d),dg=dg,db=db,B=vote(dg,db))
    return row

def tab(rows):
    o=io.StringIO(newline='')
    w=csv.DictWriter(o,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return o.getvalue().encode()

def average(x):
    x=list(x)
    return mean(x) if x else None

def summary(rows,k,strict):
    per=[]
    pool=[]
    selected=[r for r in rows if r['k']==k]
    for name in sorted({r['song'] for r in selected}):
        allrows=[r for r in selected if r['song']==name]
        counts=Counter(x['status'] for x in allrows)
        subset=[r for r in allrows if r['status']=='conflict' or (not strict and r['status']=='close')]
        pool+=subset
        offsets=[r['offset_ms'] for r in subset]
        per.append(dict(song=name,n=len(subset),status=counts,B=average(x['B'] for x in subset),
            median_ms=median(offsets) if offsets else None,positive=sum(v>0 for v in offsets),
            negative=sum(v<0 for v in offsets),wins=sum(r['B']==1 for r in subset),ties=sum(r['B']==F(1,2) for r in subset)))
    z={x['song']:x['B'] for x in per if x['n']}
    authors={a:average(v for s,v in z.items() if s.startswith(a+':')) for a in ('sectoid','muldjord')}
    leave={s:average(v for t,v in z.items() if s!=t) for s in z}
    return dict(k=k,strict=strict,songs=per,blocks=len(pool),B=average(z.values()),authors=authors,
                leave=leave,pooled=average(q['B'] for q in pool),status=Counter(x['status'] for x in selected))

def evaluate(raw):
    rows=list(map(score,raw))
    result={str(k)+('_conflict' if strict else '_all'):summary(rows,k,strict) for k in (1,2) for strict in (True,False)}
    for name,r in result.items():
        print(name,r['blocks'],r['status'],r['B'],r['authors'],r['pooled'])
    main=result['1_conflict']
    enough=Counter(x['song'].split(':')[0] for x in main['songs'] if x['n']>=5)
    tests=dict(coverage=sum(enough.values())>=6 and min(enough['sectoid'],enough['muldjord'])>=2,
        rate=main['B'] is not None and main['B']>=F(3,5),
        authors=all(v is not None and v>F(1,2) for v in main['authors'].values()),
        leave=bool(main['leave']) and all(v is not None and v>F(1,2) for v in main['leave'].values()))
    result.update(tests=tests,primary_supported=all(tests.values()))
    print(tests)
    return {'summary.json':json.dumps(result,indent=2,default=str).encode(),'blocks.csv':tab(rows),
            'failures.csv':tab([r for r in rows if r['status']!='conflict' or r['B']!=1])}

if __name__=='__main__':
    verify()
    dest=Path(sys.argv[2])
    if dest.exists(): raise FileExistsError(dest)
    lock=json.loads(read(D/'run1/frozen/phase.json',sys.argv[1]))
    if lock['plan']!=PLAN: raise ValueError('plan')
    read(D/'measure137.py',lock['code'])
    files=evaluate(lock['data'])
    dest.mkdir(exist_ok=False)
    for f,b in files.items(): write(dest/f,b)
