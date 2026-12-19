"""Ablate phase and density choice while keeping the audio peak pool fixed."""
import math,sys,json,io,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
P='8fb29bc8d33ae84d97ad08f63aff4ade119158c03be7587c4abaa243486072c7'
ROOTS={'fof':('stream-skeleton-138','642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'),
       'sm5':('natural-skeleton-142','0c1951492f9a65ff3c0af856d651557aa2474ef4eb0342c1155975c15aa2878a')}
M=['flux','contrast','support','shift','beat']
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
    b=p.read_bytes()
    if sha(b)!=h: raise ValueError(str(p))
    return b
read(D/'plan.md',P)
if (D/'plan.sha256').read_text().strip()!=P: raise ValueError('plan')
src=D.parent/'nested-skeleton-141'
read(src/'skeleton.py','7ff8191ed52cf8a1bdc2a315c318fa06cae5b7384e7397b702140a74f7fb98d2')
sys.path.insert(0,str(src))
import skeleton as sk

def layer(T,d):
    return T*2**math.floor(.5+math.log2(1000/(T*d))) if T else None
def context(t,x,L):
    res=np.zeros((2,len(t)))
    if not L:return res
    for i in range(1,9):
        for sign in (-1,1):
            at=t+sign*i*L/2
            lo=t.searchsorted(at-25)
            hi=t.searchsorted(at+25,side='right')
            best=np.zeros(len(t))
            for off in range((hi-lo).max(initial=0)):
                j=np.flatnonzero(lo+off<hi)
                k=lo[j]+off
                best[j]=np.maximum(best[j],np.where(k!=j,x[k],0))
            res[i%2]+=best
    return res/8
def infer(t,x,T,ns,sr):
    paths={m:{} for m in M}
    vec={'t':t,'x':x,'global':context(t,x,T)}
    periods={}
    for key,(d,gap) in sk.PROFILES.items():
        periods[key]=L=layer(T,d)
        vec[key]=context(t,x,L)
        a,b=vec[key];u,v=vec['global']
        for m,w in zip(M,[x,x+a-b,x+a,x+b,x+u-v],strict=True):
            q=sk.upstream.pick_audio.choose(t.tolist(),['attack']*len(t),w,ns*d//sr,0,gap)
            paths[m][key]=t[q].tolist()
    return paths,vec,periods
def inputs():
    for group,(base,h) in ROOTS.items():
        folder=D.parent/base/'run1/frozen'
        src=json.loads(read(folder/'lock.json',h))['songs']
        if group=='fof': src={r['song']:r for r in src}
        for name,row in src.items():
            f=folder/row.get('file',name+'.npz')
            with np.load(io.BytesIO(read(f,row['sha256'])),allow_pickle=False) as z:
                mask=z['raw'][:,0]>0
                yield group,name,row,z['times'][mask],z['raw'][mask,0],z['F'].tolist()
def main():
    dest=D/'run1/frozen'
    if dest.exists(): raise FileExistsError(dest)
    files={}
    out=dict(plan=P,code=sha(Path(__file__).read_bytes()),upstream=ROOTS,songs={})
    for idx,(group,name,r,t,x,base) in enumerate(inputs()):
        ns=r['ns'] if group=='sm5' else r['shape'][0]
        paths,z,periods=infer(t,x,r['period'],ns,r['sr'])
        if paths['flux']['standard']!=base:raise ValueError('138 F')
        if group=='sm5' and paths['flux']!=r['paths']['flux']:raise ValueError('142 flux')
        file=f'{idx}.npz'
        b=io.BytesIO()
        np.savez(b,**z)
        files[file]=b.getvalue()
        out['songs'][name]=dict(group=group,ns=ns,sr=r['sr'],T=r['period'],periods=periods,file=file,
                                sha256=sha(files[file]),paths=paths)
        print(name,periods,len(t),flush=True)
    if len(out['songs'])!=11:raise ValueError('songs')
    files['lock.json']=json.dumps(out,indent=2,allow_nan=False).encode()
    sk.save(dest,files)
    print('anchor',sha(files['lock.json']))
if __name__=='__main__':main()
