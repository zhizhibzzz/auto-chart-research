"""Independent scalar interpolation and phase check from the locked flux tables."""
from pathlib import Path
import csv,io,math,cmath,hashlib,json,statistics
from collections import defaultdict
from fractions import Fraction as F
d=Path(__file__).resolve().parent
src=d.parent/'stem-retention-123/build/run1'
ev=d/'run1/evaluation'
def read(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b
manifest=json.loads(read(src/'frozen_manifest.json','f01806eebf27d220b891d515732d52ba3cbe1ae15c97e920a44e54b135f825d6'))['artifacts']
def get(name): return read(src/name,manifest[name]['sha256'])
ref=json.loads(read(d/'run1/frozen/phase.json','8daf540230001c832c762a6ceb56a67b77d02860ca5e0aca8253417fe510c196'))['data']
locked={(x['song'],x['block'],x['k']):x['z'] for x in ref}
rows={(x['song'],int(x['block']),int(x['k'])):x for x in csv.DictReader((ev/'blocks.csv').read_text().splitlines())}
err=0
n=0
scores=defaultdict(list)
for s in json.loads(get('songs.json')):
    T=s['period_ms']
    x=[[float(r[tag+'_flux_sum']) for tag in ['guitar','backing','mix']]
       for r in csv.DictReader(io.StringIO(get(s['score_file']).decode('utf-8-sig'))) if int(r['cell'])+19<s['n_frames']]
    i=0
    while (i+1)*8*T<=s['duration_ms']:
        cells=[(1024*i+2*j+1)*T/640-9.5 for j in range(512)]
        vals=[]
        if cells[0]>=0 and cells[-1]<=len(x)-1:
            for t in cells:
                f=t%1
                vals.append([(1-f)*a+f*b for a,b in zip(x[int(t)],x[math.ceil(t)])])
        for k in [1,2]:
            key=(s['song'],i,k)
            row=rows.pop(key)
            obs=locked.pop(key)
            if not vals:
                assert obs is None and row['status']=='boundary'
                continue
            zz=[]
            for track,target in zip(zip(*vals),obs):
                total=math.fsum(track)
                if total==0:
                    assert target is None
                    continue
                z=sum(val*cmath.rect(1,math.pi*k*(2*(j%64)+1)/64) for j,val in enumerate(track))/total
                err=max(err,abs(complex(*target[:2])-z))
                n+=1
                zz.append(z)
            if len(zz)!=3: assert row['status']=='silent'
            elif min(map(abs,zz))<.05: assert row['status']=='weak'
            else:
                g,b,m=[z/abs(z) for z in zz]
                dist=lambda a,b:math.acos(max(-1,min(1,(a*b.conjugate()).real)))/math.tau
                status='close' if dist(g,b)<1/12 else 'conflict'
                assert row['status']==status
                delta=dist(g,m)-dist(b,m)
                vote=F(1,2) if abs(delta)<=1e-12 else F(int(delta>0))
                assert vote==F(row['B'])
                if status=='conflict': scores[k,s['song']].append(vote)
        i+=1
assert not rows and not locked and err<1e-10
for k in (1,2):
    z=statistics.mean(statistics.mean(vals) for (index,_),vals in scores.items() if index==k)
    assert F(json.loads((ev/'summary.json').read_bytes())[str(k)+'_conflict']['B'])==z
def snapshot(folder):return {p.name:p.read_bytes() for p in folder.iterdir()}
assert snapshot(ev)==snapshot(d/'recalc')
print('records',len(ref),'complex values',n,'maximum error',err,'identical files',len(snapshot(ev)))
