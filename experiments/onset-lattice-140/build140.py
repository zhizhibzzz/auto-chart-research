"""Local acoustic evidence without reference labels."""
from pathlib import Path
import json,hashlib,io,sys
import numpy as np
from scipy.signal import resample_poly

D=Path(__file__).resolve().parent
OLD=D.parent/'stream-skeleton-138'
PLAN='ebc9afad17b53b4eba3d04ac4f760cd5686f490dc50de3a730e0146d665a790f'
ANCHOR='642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'
METHODS=('sustained','edge','hold')
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p,h):
    b=p.read_bytes()
    if sha(b)!=h: raise ValueError(p)
    return b
def write(p,b):
    with p.open('xb') as f: f.write(b)
    read(p,sha(b))
def verify():
    read(D/'plan.md',PLAN)
    if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
def evidence(x):
    y=np.zeros((len(x),3))
    if len(x)<25: return y
    post=x[16:-8]
    pre=x[8:-16]
    g=np.maximum(0,np.minimum(post,x[24:])-np.maximum(pre,x[:-24]))
    edge=np.maximum(0,x[13:-11]-x[11:-13])
    j=np.maximum(0,post-pre)
    y[12:-12]=np.column_stack(((g*edge/(j+1e-12)).sum(axis=1),edge.sum(axis=1),g.sum(axis=1)))
    return y

def acoustic(pcm,sr):
    mix=resample_poly(pcm.astype(float),16000,sr,axis=0)
    ms=np.column_stack((mix.mean(axis=1),(mix[:,0]-mix[:,1])*.5))
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(ms,((320,319),(0,0))),640,axis=0)[::80]
    chunks=[]
    for i in range(0,len(frames),512):
        start=max(0,i-12)
        a=frames[start:i+524]*np.hanning(640)
        z=np.sqrt(np.abs(np.fft.rfft(a,axis=-1)[...,4:161]))
        chunks.append(evidence(z.reshape(len(a),-1))[i-start:i-start+512])
    # Edge padding covers any original-time tail cell beyond resampled duration.
    y=np.vstack(chunks)
    cells=(len(pcm)*200+sr-1)//sr
    return np.pad(y[:cells],((0,max(0,cells-len(y))),(0,0)))

def grid(t,duration):
    return list(range(max(0,t-45),min(t+46,int(np.ceil(duration))),5))

def normalize(row):
    peak=row.max(axis=0)
    return np.floor(1e6*(row/np.where(peak>0,peak,1))+.5).astype(np.int64)

def solve(anchors,times,weights):
    # Prefix minimum over allowed predecessor times. All costs integral.
    prev={}
    for anchor,ts,ws in zip(anchors,times,weights,strict=True):
        cur={}
        prior=iter(prev.items())
        head=next(prior,None)
        best=None if prev else (0,0,0,())
        for t,w in zip(ts,ws,strict=True):
            while head and head[0]<=t-100:
                if best is None or head[1]<best: best=head[1]
                head=next(prior,None)
            if best is not None:
                cur[t]=(best[0]-int(w),best[1]+int(t!=anchor),best[2]+abs(t-anchor),best[3]+(t,))
        if not cur: raise ValueError('infeasible')
        prev=cur
    return min(prev.values())

def render(pcm,sr,anchors):
    scores=acoustic(pcm,sr)
    duration=len(pcm)*1000/sr
    times=[grid(t,duration) for t in anchors]
    blocks=[normalize(scores[np.asarray(ts)//5]) for ts in times]
    out=dict(base=np.array(anchors),times=np.concatenate(times),lengths=np.array(list(map(len,times))),scores=np.vstack(blocks))
    for i,m in enumerate(METHODS):
        cost=solve(anchors,times,[q[:,i] for q in blocks])
        out[m]=np.array(cost[-1])
    return out

def main():
    verify()
    read(OLD/'build138.py','1b060b22a9b200e2cb8b824afb8546b9dba3a156e45c231db536ad24c3c3660d')
    sys.path.insert(0,str(OLD))
    from build138 import mixtures
    src=OLD/'run1/frozen'
    old={x['song']:x for x in json.loads(read(src/'lock.json',ANCHOR))['songs']}
    dest=D/'run1/frozen'
    dest.mkdir(exist_ok=False)
    manifest=[]
    for name,pcm,sr,hashes in mixtures():
        r=old.pop(name)
        if sha(pcm.tobytes())!=r['pcm'] or hashes!=r['input_files']: raise ValueError('input')
        with np.load(io.BytesIO(read(src/r['file'],r['sha256'])),allow_pickle=False) as f: anchors=f['link'].tolist()
        z=render(pcm,sr,anchors)
        buf=io.BytesIO()
        np.savez(buf,**z)
        write(dest/r['file'],buf.getvalue())
        manifest.append(dict(song=name,file=r['file'],sha256=sha(buf.getvalue()),pcm=r['pcm'],duration=r['duration']))
        print(name,len(anchors),len(z['times']))
    if old: raise ValueError('missing')
    blob=json.dumps(dict(plan=PLAN,code=sha(Path(__file__).read_bytes()),songs=manifest),indent=2).encode()
    write(dest/'lock.json',blob)
    print('anchor',sha(blob))
if __name__=='__main__': main()
