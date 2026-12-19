"""Rebuild contrasts from original detections, 34 votes and 56/68. No scorer imports."""
from fractions import Fraction as Q
import csv,hashlib,json,statistics,itertools
from collections import defaultdict,Counter
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
d=Path(__file__).resolve().parent
e=d/'run1/evaluation'
def snapshot(p):return {f.name:f.read_bytes() for f in p.iterdir()}
assert snapshot(e)==snapshot(d/'recalc')
def lock(path,h):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b
def rows(name,h):
    return list(csv.DictReader(lock(d.parent/name,h).decode('utf-8-sig').splitlines()))
def avg(v):
    a=list(v)
    return sum(a,Q())/len(a) if a else None
def win(x):return Q(1) if x>0 else Q(0) if x<0 else Q(1,2)
def check_score(want,z):
    assert (want is None and z is None) or want==Q(z),(want,z)
anchor=json.loads(lock(d/'run1/frozen/lock.json','71b9f249874d6b039c3cd42f3dd6a79d5a0ff59fc09de370aa78adbf73113bdb'))
raw=rows('relative-pick-67/build/stage1_event_scores.csv','4420035ddf4ee212ba9b42d28b8c4b5a6b096776353cec150fbb523714ab68e5')
old=rows('family-reversal-144/run1/frozen/events.csv',anchor['events'])
keys={(v['group'],v['family'],int(v['time'])):v for v in old}
events=defaultdict(dict)
for r in raw:
    if r['pool']=='orig':events[r['group_id'],r['family']][int(r['time_ms'])]=r
out={}
names='strength global local density bridge mix fixed'.split()
for (g,f),timeline in events.items():
    idx=sorted(fam for group,fam in events if g==group).index(f)
    for t,r in timeline.items():
        minus=[t-a for a in timeline if 80<=t-a<=1000]
        plus=[a-t for a in timeline if 80<=a-t<=1000]
        b=[0]*(len(plus)+1)
        for u in sorted(minus):
            z=[0]
            for j,v in enumerate(sorted(plus)):
                z.append(max(z[-1],b[j+1],b[j]+int(abs(u-v)<=25)))
            b=z
        h=b[-1]; n=len(minus)+len(plus)
        w=Q(h*2,n) if n else Q()
        values=dict(zip(names,[Q(r['original_s']),Q(r['g_base']),Q(r['l_base']),n,w,Q(r['original_s'])+Q('.15')*w,idx]))
        check=keys.pop((g,f,t))
        assert [int(check[a]) for a in ('p','q','h')]==[len(minus),len(plus),h]
        assert all(values[m]==Q(check[m]) for m in names)
        out[g,f,t]=values
assert not keys and len(out)==len(old)
frames={}
for r in rows('mix-choice-34/raw/matched_onsets.csv','2d47d5ef22276fe62fd4ac6b453f3efcb37571b060f0b446bfaddf04d0f1c77c'):
    if r['input']=='stereo' and r['matched']=='1':
        frames[r['group_id'],int(r['frame_offset']),r['family']]=out[r['group_id'],r['family'],int(r['pred_time_ms'])]
def instant(r):return r['group_id'],int(r['measure']),Q(r['fraction'])
info={instant(r):r for r in rows('bms-unknown-68/build/reference_full_times.csv','475a8540231cf1fd94864f5b47eadc3b05fd1adb6228cd3423c328b8b1a83a02')}
answers={(instant(r),r['chart']):set(r['families'].split('|')) for r in rows('chart-links-56/build/frozen_reference_times.csv','9a5ca7b3b893e17fdf9aaae2d9c0ac6b083bd0d41a9cabc9831664eba3e46c8e')}
votes=rows('mix-choice-34/raw/pair_votes.csv','87c76893acd5c9f611326fc99542f4b0a5c1b3fbc4d006a25337a18076401f43')
report=json.loads((e/'summary.json').read_bytes())
sides=Counter()
samples=[]
for r in votes:
    t=instant(r)
    g=t[0]; c=r['chart']
    a,b=sorted((r['family_a'],r['family_b']))
    play=answers.get((t,c),set())
    assert r['direction']==(a if a in play and b not in play else b if b in play and a not in play else 'none')
    if r['direction']=='none': continue
    all_f=tuple(sorted(info[t]['families'].split('|')))
    assert play<=set(all_f)
    fr=int(info[t]['frame_offset'])
    scores=None
    if (g,fr,a) in frames and (g,fr,b) in frames:
        scores={m:frames[g,fr,a][m]-frames[g,fr,b][m] for m in names}
        sides[a,b,r['direction']]+=1
    samples.append(((g,c,a,b,all_f,len(play)),fr,a in play,scores))
assert len(samples)==report['total'] and sum(sides.values())==report['both']
print('all',len(samples),'covered',sum(sides.values()),'fixed correct',sum(n for (a,b,r),n in sides.items() if r==b))
print('directions',sides)
for mode,count in [('main',6),('broad',4)]:
    ref=report[mode]
    groups=defaultdict(list)
    for key,t,side,z in samples:
        groups[key[:count]].append((t,side,z))
    keys=set();covered=set(); n=q=0
    outcomes=defaultdict(list); lumps=defaultdict(list)
    for k,rs in groups.items():
        g,c,a,b=k[:4]
        for (t,u,x),(s,v,y) in itertools.combinations(rs,2):
            if u==v:continue
            keys.add(k);n+=1
            if not x or not y: continue
            covered.add(k);q+=1
            dup=g,a,b,min(t,s),max(t,s)
            for m in names:
                first=x[m] if u else -x[m]
                second=y[m] if v else -y[m]
                joint=win(first+second)
                outcomes[k,m].append((joint,int(first+second==0),int(first>0 and second>0)))
                lumps[m,dup].append(joint)
    distinct={dup for m,dup in lumps}
    assert [len(keys),n,len(covered),q,len(distinct),len({k[1] for k in covered})]==[ref[a] for a in ['before','possible','after','covered','unique','charts']]
    print(mode,len(covered),q,len(distinct),'multiplicity',Counter(len(lumps['bridge',i]) for i in distinct))
    for r in ref['metrics']:
        m=r['method']
        for i,label in enumerate(('score','tie','strict')):
            check_score(avg(avg(row[i] for row in outcomes[k,m]) for k in covered),r[label])
        check_score(avg(avg(lumps[m,dup]) for dup in distinct),r['dedup'])
        check_score(avg(win(z[m] if side else -z[m]) for k,t,side,z in samples if z),r['single'])
    if mode=='main':
        enough=len(covered)>=10 and len({k[1] for k in covered})>=3 and len(distinct)>=20
        for name in sorted({k[2:4] for k in covered}):
            sub=[k for k in covered if k[2:4]==name]
            print(name,'layers',len(sub),'pairs',sum(len(outcomes[k,'bridge']) for k in sub),
                  *[str(avg(avg(r[0] for r in outcomes[k,m]) for k in sub)) for m in ('bridge','strength')])
v={r['method']:{k:Q(y) for k,y in r.items() if k!='method'} for r in report['main']['metrics']}
a,s=v['bridge'],v['strength']
C=dict(chance=a['score']>Q(1,2),strength=a['score']>s['score'],density=a['score']>v['density']['score'],
       unique_chance=a['dedup']>Q(1,2),unique_strength=a['dedup']>s['dedup'],
       mix=v['mix']['score']>s['score'],strict=a['strict']>=s['strict'])
assert C==report['checks'] and enough==report['enough'] and (enough and all(C.values()))==report['primary_supported']
print('verified',len(out),'events',len(snapshot(e)),'identical files',C)
