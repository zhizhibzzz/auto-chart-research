"""Exact role-reversal evaluation. No adjustment of timings or scores."""
from freeze144 import D,P,I,M,read,save,table,csv,json,F,defaultdict,Path
from itertools import product
from collections import Counter
import sys
A='71b9f249874d6b039c3cd42f3dd6a79d5a0ff59fc09de370aa78adbf73113bdb'
PATHS={'match':('mix-choice-34/raw/matched_onsets.csv','2d47d5ef22276fe62fd4ac6b453f3efcb37571b060f0b446bfaddf04d0f1c77c'),
       'play':('chart-links-56/build/frozen_reference_times.csv','9a5ca7b3b893e17fdf9aaae2d9c0ac6b083bd0d41a9cabc9831664eba3e46c8e'),
       'all':('bms-unknown-68/build/reference_full_times.csv','475a8540231cf1fd94864f5b47eadc3b05fd1adb6228cd3423c328b8b1a83a02'),
       'votes':('mix-choice-34/raw/pair_votes.csv','87c76893acd5c9f611326fc99542f4b0a5c1b3fbc4d006a25337a18076401f43')}
KNOWN=set('kick snare oh ch bass lead piano'.split())
def parse(data):return csv.DictReader(data.decode('utf-8-sig').splitlines())
def src(name):
    p,h=PATHS[name]
    return parse(read(D.parent/p,h))
def events():
    d=D/'run1/frozen'
    meta=json.loads(read(d/'lock.json',A))
    read(D/'plan.md',P); read(D/'freeze144.py',meta['code'])
    if (meta['source'],meta['plan'])!=(I,P): raise ValueError('inputs')
    v={(r['group'],int(r['time']),r['family']):{m:F(r[m]) for m in M}
       for r in parse(read(d/'events.csv',meta['events']))}
    if len(v)!=meta['count']:raise ValueError('duplicate')
    return v
def votes(ev):
    lookup={}; used=set()
    for r in src('match'):
        if r['input']!='stereo':continue
        g,t,f=r['group_id'],int(r['frame_offset']),r['family']
        if (g,t,f) in lookup:raise ValueError('duplicated match row')
        lookup[g,t,f]=None
        if int(r['matched']):
            at=int(r['pred_time_ms']); key=g,at,f
            if abs(at*441-t*10)>25*441 or key in used:raise ValueError('match')
            lookup[g,t,f]=ev[key]; used.add(key)
    full={(r['group_id'],int(r['frame_offset'])):set(r['families'].split('|')) for r in src('all')}
    rows=[]; control=Counter()
    for r in src('play'):
        g,t,c=r['group_id'],int(r['frame_offset']),r['chart']
        active=set(r['families'].split('|'));all_f=full[g,t]
        if not active<=all_f or len(active)!=int(r['n_families']):raise ValueError('reference')
        for pos,neg in product(sorted(active&KNOWN),sorted((all_f-active)&KNOWN)):
            a,b=sorted((pos,neg))
            control[g,c,int(r['measure']),F(r['fraction']),a,b,pos]+=1
            x,y=lookup[g,t,a],lookup[g,t,b]
            z={m:x[m]-y[m] for m in M} if x and y else {}
            rows.append(dict(group=g,chart=c,frame=t,families='|'.join(sorted(all_f)),size=len(active),
                             a=a,b=b,side=int(pos==a),both=int(bool(z)),**{m:z.get(m,'') for m in M}))
    compare=Counter((r['group_id'],r['chart'],int(r['measure']),F(r['fraction']),*sorted((r['family_a'],r['family_b'])),r['direction'])
                    for r in src('votes') if r['direction']!='none')
    if compare!=control: raise ValueError(('votes',len(compare-control),len(control-compare)))
    return rows
def mean(values):
    v=list(values)
    return sum(v,F())/len(v) if v else None
def win(x):return F(1+(x>0)-(x<0),2)
def key(r,broad):
    return (r['group'],r['chart'],r['a'],r['b'])+(() if broad else (r['families'],r['size']))
def unique(r,t):
    return (r['group'],min(r['frame'],t['frame']),max(r['frame'],t['frame']),r['a'],r['b'])
def reversal(a,b,m):
    return win(a[m]-b[m]),int(a[m]==b[m]),int(a[m]>0>b[m])
def aggregate(rows,broad):
    groups=defaultdict(lambda:[[],[]])
    for r in rows:groups[key(r,broad)][r['side']].append(r)
    strata=[];examples=[];unique_rows=defaultdict(list)
    before=nr=0
    for k,(neg,pos) in sorted(groups.items()):
        if not neg or not pos:continue
        before+=1;nr+=len(neg)*len(pos)
        valid=[(a,b) for a,b in product(pos,neg) if a['both'] and b['both']]
        if not valid:continue
        layer=dict(group=k[0],chart=k[1],a=k[2],b=k[3],full='' if broad else k[4],size='' if broad else k[5],
                   all_pairs=len(neg)*len(pos),covered=len(valid))
        totals=defaultdict(list)
        for a,b in valid:
            v={}
            for m in M:
                for suffix,z in zip(['','_tie','_both'],reversal(a,b,m)):
                    v[m+suffix]=z
                    totals[m+suffix].append(z)
            unique_rows[unique(a,b)].append(v)
            examples.append(dict(**layer,frame_a=a['frame'],frame_b=b['frame'],**v))
        strata.append(dict(**layer,**{m:mean(seq) for m,seq in totals.items()}))
    charts=sorted({r['chart'] for r in strata})
    metrics=[]
    for m in M:
        metrics.append(dict(method=m,score=mean(r[m] for r in strata),tie=mean(r[m+'_tie'] for r in strata),
                            strict=mean(r[m+'_both'] for r in strata),
                            dedup=mean(mean(r[m] for r in ls) for ls in unique_rows.values()),
                            single=mean(win(r[m] if r['side'] else -r[m]) for r in rows if r['both'])))
    per=[dict(chart=c,layers=sum(r['chart']==c for r in strata),
              **{m:mean(r[m] for r in strata if r['chart']==c) for m in M}) for c in charts]
    return dict(before=before,possible=nr,after=len(strata),covered=len(examples),unique=len(unique_rows),
                charts=len(charts),metrics=metrics),dict(layers=strata,pairs=examples,charts=per,
                failures=[r for r in strata if r['bridge']<=max(F(1,2),r['strength'],r['density'])])
def evaluate():
    rows=votes(events())
    files={'votes.csv':table(rows)}
    result=dict(total=len(rows),both=sum(r['both'] for r in rows))
    for broad,mode in [(False,'main'),(True,'broad')]:
        z,evidence=aggregate(rows,broad)
        result[mode]=z
        print(mode,{k:v for k,v in z.items() if k!='metrics'})
        for r in z['metrics']:print(r['method'],*[round(float(r[q]),6) if r[q]!=None else None for q in ['score','tie','strict','dedup','single']])
        files.update({mode+'_'+k+'.csv':table(v) for k,v in evidence.items() if v})
        if z['covered'] and z['metrics'][-1]['score']!=F(1,2):raise ValueError('fixed')
    z=result['main']
    enough=z['after']>=10 and z['charts']>=3 and z['unique']>=20
    b,s,d,_,_,mix,_=z['metrics']
    checks={} if not z['after'] else dict(chance=b['score']>F(1,2),strength=b['score']>s['score'],
        density=b['score']>d['score'],unique_chance=b['dedup']>F(1,2),unique_strength=b['dedup']>s['dedup'],
        mix=mix['score']>s['score'],strict=b['strict']>=s['strict'])
    result.update(enough=enough,checks=checks,primary_supported=enough and all(checks.values()))
    print('votes',len(rows),result['both'],'enough',enough,checks)
    files['summary.json']=json.dumps(result,default=str,indent=2).encode()
    return files
if __name__=='__main__':
    dest=Path(sys.argv[1])
    if dest.exists():raise FileExistsError(dest)
    save(dest,evaluate())
