import sys,hashlib,io,json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
UP=D.parent/'masked-phrase-131'
P='3cf350df1e590359499111283d89f8996d10b2a3a6e0a5457cc723af78451b39'

def verify(path,h):
    buf=path.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=h: raise ValueError(path)
    return buf

verify(D/'plan.md',P)
if (D/'plan.sha256').read_text().strip()!=P: raise ValueError('plan lock')
verify(UP/'build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')
sys.path.insert(0,str(UP))
from build131 import nearest,contexts,write,check,sha

RAW=UP/'run1/frozen'
LOCK=json.loads(verify(RAW/'lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))

def vectors(x,T,phase,duration):
    # All times here are measured in 5 ms cells.
    g=np.arange(int((duration-phase)/(4*T))+1)
    g=g[phase+(g+1)*4*T<=duration]
    at=np.floor(phase+(g*4+2)*T+.5).astype(int)
    delta=[nearest(k*T/4) for k in range(-16,17) if abs(k)>=3]
    window=at[:,None]+delta
    short=np.floor(phase+(g[:,None]*4+np.arange(16)/4)*T+.5).astype(int)
    def ok(w):
        return ((w>=0)&(w<len(x))&np.isfinite(x[w.clip(0,len(x)-1)])).all(axis=1)
    valid=ok(window)
    check(ok(short)[valid].all(),'short missing')
    v=x[short[valid]]
    v-=v.mean(axis=1,keepdims=True)
    norm=np.sqrt(np.sum(v*v,axis=1,keepdims=True))
    return g[valid].tolist(),contexts(x,at[valid],T),v/np.where(norm>0,norm,1)

def ranks(keys,a,b):
    result={}
    for i,g in enumerate(keys):
        ref=[j for j,h in enumerate(keys) if abs(g-h)>=4]
        check(len(ref)>=3,'no references')
        def by(v):
            scores=(v[ref]*v[i]).sum(axis=1)
            return [keys[ref[k]] for k in sorted(range(len(ref)),key=lambda k:(-scores[k],keys[ref[k]]))]
        result[str(g)]=dict(context=by(a),inside=by(b),
                            near=sorted((keys[j] for j in ref),key=lambda h:(abs(g-h),h)))
    return result

if __name__=='__main__':
    out=D/'run1/frozen'
    out.mkdir(exist_ok=False)
    data={}
    for r in LOCK['songs']:
        s=r['meta']
        grid=np.load(io.BytesIO(verify(RAW/r['file'],r['sha256'])),allow_pickle=False)
        x=np.full(s['n_frames'],np.nan)
        x[grid[:,0].astype(int)]=grid[:,1]
        keys,a,b=vectors(x,s['period_ms']/5,s['pulse_phase_ms']/5,s['duration_ms']/5)
        data[s['song']]=ranks(keys,a,b)
        print(s['song'],len(keys))
    payload=json.dumps(dict(plan=P,code=sha(Path(__file__).read_bytes()),data=data),separators=(',',':')).encode()
    write(out/'rankings.json',payload)
    print('anchor',sha(payload))
