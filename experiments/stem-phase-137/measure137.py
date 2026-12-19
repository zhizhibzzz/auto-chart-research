import hashlib,math,json,csv,io
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
SOURCE=D.parent/'stem-retention-123/build/run1'
PLAN='10bd399abff188e08d086d12a8f289f0d1e41bf490e1d8b075f1b6dff4eed1e0'
ANCHOR='f01806eebf27d220b891d515732d52ba3cbe1ae15c97e920a44e54b135f825d6'
def sha(x): return hashlib.sha256(x).hexdigest()
def read(p,h):
    x=p.read_bytes()
    if sha(x)!=h: raise ValueError(p)
    return x
def write(p,x):
    with p.open('xb') as f: f.write(x)
    read(p,sha(x))
def verify():
    read(D/'plan.md',PLAN)
    if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
def raw():
    meta=json.loads(read(SOURCE/'frozen_manifest.json',ANCHOR))['artifacts']
    def load(f): return read(SOURCE/f,meta[f]['sha256'])
    for s in json.loads(load('songs.json')):
        records=csv.DictReader(io.StringIO(load(s['score_file']).decode('utf-8-sig')))
        data=[]
        for i,r in enumerate(records):
            if i!=int(r['cell']) or r['song']!=s['song'] or (r['span_ok']=='1')!=(i+19<s['n_frames']):
                raise ValueError('source grid')
            if r['span_ok']=='1':
                data.append([float(r[k+'_flux_sum']) for k in ('guitar','backing','mix')])
        v=np.asarray(data)
        if len(v)!=s['n_frames']-19 or not np.isfinite(v).all() or v.min()<0: raise ValueError('scores')
        yield s,v

def phasor(x,k):
    if not x.sum(): return None
    phase=(np.arange(len(x))+.5)*k*math.tau/64
    z=np.sum(x*np.exp(1j*phase))/np.sum(x)
    return [float(z.real),float(z.imag),float(abs(z)),float(np.angle(z)/math.tau%1)]

def measure(s,v):
    T=s['period_ms']
    time=(np.arange(len(v))+9.5)*5
    for i in range(math.floor(s['duration_ms']/(8*T))):
        t=(8*i+(np.arange(512)+.5)/64)*T
        valid=t[0]>=time[0] and t[-1]<=time[-1]
        if valid:
            scores=[np.interp(t,time,x) for x in v.T]
        for k in [1,2]:
            yield dict(song=s['song'],T=T,block=i,k=k,z=[phasor(x,k) for x in scores] if valid else None)

if __name__=='__main__':
    verify()
    folder=D/'run1/frozen'
    folder.mkdir(exist_ok=False)
    rows=[r for s,v in raw() for r in measure(s,v)]
    blob=json.dumps(dict(plan=PLAN,code=sha(Path(__file__).read_bytes()),data=rows),allow_nan=False).encode()
    write(folder/'phase.json',blob)
    print(len(rows),sum(x['z'] is None for x in rows),sha(blob))
