"""Choice agreement, after the high-tier reference graph has been fixed."""
import argparse,csv,io
from fractions import Fraction as F
from build132 import HERE,PLAN,checked,inputs,libraries,write,encode,Counter,defaultdict,Path,json,check

def mean(xs):
    values=list(xs)
    return sum(values,F())/len(values) if values else None

def compare(i,j,refs,label,neutral=False):
    if label[i]==label[j]: return None
    scores=[]
    for a,b in refs:
        if label[a]!=label[b]: scores.append(int(label[a]==label[i]))
        elif neutral: scores.append(F(1,2))
    return mean(scores)

def query(row,label,mode):
    g,i,j,a,b,c=row
    if label[i]==label[j]: return 'no_choice',None
    x=compare(i,j,a,label,mode=='neutral')
    y=compare(i,j,c if mode=='density' else b,label,mode=='neutral')
    if x is None or y is None:
        return ('neither' if x is y else 'no_same' if x is None else 'no_control'),None
    return 'ok',dict(same=x,control=y,gap=x-y)

def avg(rows):
    return {k:mean(r[k] for r in rows) for k in ['same','control','gap']}

def tocsv(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()

def analyze(entries):
    _,er=libraries()
    groups=[]; pairs=[]; songs=[]; failures=[]
    pooled=defaultdict(list)
    idx={(r['song'],r['pair']):r for r in entries}
    for s,tiers in inputs():
        song=s['song']
        for p,(low,high) in enumerate(zip(tiers,tiers[1:])):
            item=idx.pop((song,p))
            graph=json.loads(checked(HERE/'run1/frozen'/item['file'],item['sha256']))
            label=er.match_points(high,low)['labels']
            for mode in ('main','density','neutral'):
                bygroup=defaultdict(list)
                counts=Counter()
                for row in graph['records']:
                    state,q=query(row,label,mode)
                    counts[state]+=1
                    if q:
                        bygroup[row[0]].append(q)
                        pooled[mode].append(q)
                        if q['gap']<=0:
                            failures.append(dict(mode=mode,song=song,pair=p,g=row[0],i=row[1],j=row[2],**q))
                local=[]
                for g,z in bygroup.items():
                    local.append(dict(mode=mode,song=song,pair=p,g=g,n=len(z),**avg(z)))
                groups.extend(local)
                fields=['no_choice','neither','no_same','no_control','ok']
                pairs.append(dict(mode=mode,song=song,pair=p,groups=len(local),
                                  **{f:counts[f] for f in fields},**avg(local)))
        for mode in ('main','density','neutral'):
            sub=[r for r in pairs if r['song']==song and r['mode']==mode and r['groups']]
            songs.append(dict(mode=mode,song=song,pairs=len(sub),groups=sum(r['groups'] for r in sub),
                              queries=sum(r['ok'] for r in sub),**avg(sub)))
    check(not idx,'entries')
    summary={}
    for mode in ('main','density','neutral'):
        valid=[r for r in songs if r['mode']==mode and r['groups']]
        byauthor={a:[r for r in valid if r['song'].startswith(a+':')] for a in ['sectoid','muldjord']}
        eligible={a:sum(r['groups']>=10 for r in rr) for a,rr in byauthor.items()}
        authors={a:avg(rr) for a,rr in byauthor.items()}
        leave={r['song']:avg([x for x in valid if x!=r]) for r in valid}
        counts={k:sum(r[k] for r in pairs if r['mode']==mode)
                for k in ['no_choice','neither','no_same','no_control','ok','groups']}
        summary[mode]=dict(macro=avg(valid),pooled=avg(pooled[mode]),authors=authors,excluding=leave,
                           eligible=eligible,counts=counts)
    r=summary['main']
    eligible=r['eligible']
    m=r['macro']
    tests=dict(coverage=sum(eligible.values())>=5 and min(eligible.values())>=2,
               half=m['same'] is not None and m['same']>F(1,2),
               gain=m['gap'] is not None and m['gap']>=F(1,10),
               authors=all(x['gap'] is not None and x['gap']>0 for x in r['authors'].values()),
               leave=bool(r['excluding']) and all(x['gap'] is not None and x['gap']>0 for x in r['excluding'].values()))
    summary.update(tests=tests,primary_supported=all(tests.values()))
    print(tests)
    for mode in ('main','density','neutral'):
        z=summary[mode]
        print(mode,z['counts'],z['eligible'])
        for tag,a in [('all',z['macro']),*z['authors'].items(),('pooled',z['pooled'])]:
            print(tag,[None if x is None else round(float(x),6) for x in a.values()])
    return {'summary.json':json.dumps(summary,default=str,indent=2).encode(),
            'groups.csv':tocsv(groups),'songs.csv':tocsv(songs),'pairs.csv':tocsv(pairs),
            'failures.csv':tocsv(failures)}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('anchor')
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    check(not args.out.exists(),'exists')
    lock=json.loads(checked(HERE/'run1/frozen/lock.json',args.anchor))
    check(lock['plan']==PLAN,'plan')
    checked(HERE/'build132.py',lock['code'])
    files=analyze(lock['entries'])
    args.out.mkdir(exist_ok=False)
    for f,v in files.items(): write(args.out/f,v)
