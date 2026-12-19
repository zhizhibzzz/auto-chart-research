"""Separate reconstruction using the independently audited 67 and 34/56/68 inputs."""
import hashlib,json,csv,runpy,itertools
from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
if not __debug__:raise RuntimeError('asserts required')
d=Path(__file__).resolve().parent
p=d.parent/'family-reversal-144/audit144_v2.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='87a58df143d59816e4b3d26b55795e3713b29399c1c60aaa1434189f6d1adff1'
u=runpy.run_path(str(p))
lock=u['lock'];snap=u['snapshot']
ev=d/'run1/evaluation'
assert snap(ev)==snap(d/'recalc')
meta=json.loads(lock(d/'run1/frozen/lock.json','a55b1cf097fc47593c720d6fbcadbaff464663b4b2e6100c786652b21728fc1e'))
pred={(r['group'],r['family'],int(r['time'])):r for r in csv.DictReader(lock(d/'run1/frozen/events.csv',meta['sha']).decode().splitlines())}
out={}
for group in sorted({k[0] for k in u['out']}):
    z=[(t,f) for g,f,t in u['out'] if g==group]
    single={(t,f) for t,f in z if not any(abs(t-y)<=25 and f!=s for y,s in z)}
    print(group,len(z),len(single))
    for t,f in z:
        key=group,f,t
        row=pred.pop(key)
        assert int(row['isolated'])==int((t,f) in single)
        score={k:u['out'][key][k] for k in ['strength','bridge','fixed','mix','density']}
        for m in ['solo','past','future','stack','all']:
            pool=single if m in ('solo','past','future') else z if m=='all' else set(z)-single
            offsets=[s for y,s in pool if 80<=abs(y-t)<=2000 and (m!='past' or y<t) and (m!='future' or y>t)]
            local=len(offsets);target=offsets.count(f)
            total=len(pool); num=sum(s==f for y,s in pool)
            assert [int(row[m+'_'+k]) for k in ['n','N','g','G']]==[target,local,num,total]
            score[m]=(target-local*F(num,total))/(1+local) if total else F()
            if m=='solo':
                score['raw']=target
                score['near']=local
        for m,v in score.items():
            if m not in ('near','density'): assert F(row[m])==v
        out[key]=score
assert not pred
byframe={(r['group_id'],int(r['frame_offset']),r['family']):out[r['group_id'],r['family'],int(r['pred_time_ms'])]
         for r in u['rows']('mix-choice-34/raw/matched_onsets.csv','2d47d5ef22276fe62fd4ac6b453f3efcb37571b060f0b446bfaddf04d0f1c77c')
         if r['input']=='stereo' and int(r['matched'])}
report=json.loads((ev/'summary.json').read_bytes())
def avg(x):
    a=list(x)
    return sum(a,F())/len(a)
def win(x):return F((x>0)-(x<0)+1,2)
verified={}
for mode in ('main','broad'):
    bins=defaultdict(list)
    for k,t,positive,old in u['samples']:
        g,c,a,b,full,n=k
        if (g,t,a) in byframe and (g,t,b) in byframe:
            bins[k if mode=='main' else k[:4]].append((t,positive,byframe[g,t,a],byframe[g,t,b]))
    ref=report[mode]
    assert sum(map(len,bins.values()))==report['both']
    assert sum(not (x['near'] or y['near']) for r in bins.values() for _,_,x,y in r)==report['empty']
    results={}
    for r in ref['metrics']:
        m=r['method']
        layers={};duplicate=defaultdict(list);direct=[]
        for k,v in bins.items():
            z=[]
            signed=[(t,side,(x[m]-y[m])*(1 if side else -1)) for t,side,x,y in v]
            direct.extend(win(h) for _,_,h in signed)
            for (a,s,h),(b,t,j) in itertools.combinations(signed,2):
                if s==t:continue
                pair=(win(h+j),F(h+j==0),F(min(h,j)>0))
                z.append(pair)
                duplicate[k[0],k[2],k[3],min(a,b),max(a,b)].append(pair)
            if z:layers[k]=tuple(map(avg,zip(*z)))
        assert (len(layers),len(duplicate),sum(map(len,duplicate.values())))==(ref['after'],ref['unique'],ref['covered'])
        check=dict(zip(('score','tie','strict'),map(avg,zip(*layers.values()))))
        check.update(single=avg(direct),dedup=avg(avg(p[0] for p in a) for a in duplicate.values()),
                     dedup_strict=avg(avg(p[2] for p in a) for a in duplicate.values()))
        assert all(F(r[key])==v for key,v in check.items())
        check['chart']={c:avg(v[2] for key,v in layers.items() if key[1]==c) for c in {key[1] for key in layers}}
        results[m]=check
    verified[mode]=results
z=verified['main'];a=z['solo'];b=z['strength']
wins=sum(v>b['chart'][k] for k,v in a['chart'].items())
checks=dict(chance=a['score']>F(1,2),strength=a['score']>b['score'],all=a['score']>z['all']['score'],
            stack=a['score']>z['stack']['score'],unique_chance=a['dedup']>F(1,2),unique_strength=a['dedup']>b['dedup'],
            strict=a['strict']>b['strict'],dedup_strict=a['dedup_strict']>b['dedup_strict'],
            broad=verified['broad']['solo']['score']>=F(1,2),wins=wins>=4)
assert checks==report['checks'] and wins==report['wins'] and all(checks.values())==report['primary_supported']
print('145 verified',len(out),'events',len(snap(ev)),'identical files',checks)
