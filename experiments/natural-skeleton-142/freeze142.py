import hashlib,sys,io,json
from pathlib import Path
D=Path(__file__).resolve().parent
PLAN='3f9744179b7b1d106637352131a4fbee4d224df2c09b90afa47f61e066b0ef31'
SRC='7ff8191ed52cf8a1bdc2a315c318fa06cae5b7384e7397b702140a74f7fb98d2'
AUDIO={'under.ogg':'9d211f2fee8bc5327119ea9b1b6bb77f88226c5a1317628ad2467734fe4cb483',
       'mecha.ogg':'6eb052cf8081ebb01d4b30e8db34e9eeca692635e2c1ed3ba7f7bd131c1b65c3',
       'spring.mp3':'97529087ffa2909beac1d78d6756571e85c3c16f468f056760c189793678ea18'}
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p,h):
    data=p.read_bytes()
    if sha(data)!=h: raise ValueError(str(p))
    return data
code=D.parent/'nested-skeleton-141'
def verify():
    read(D/'plan.md',PLAN)
    if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
    read(code/'skeleton.py',SRC)
verify()
sys.path.insert(0,str(code))
import skeleton as s
import numpy as np
import soundfile as sf

def extract(pcm,sr):
    meta,z,w,paths=s.analyze(pcm,sr)
    times=z['times']
    mask=z['raw'][:,0]>0
    a,b=times[mask],z['raw'][mask,0]
    ids=s.select(a,b,len(pcm),sr)['independent']
    paths['flux']={k:a[v].tolist() for k,v in ids.items()}
    if paths['flux']['standard']!=z['F'].tolist(): raise ValueError('flux')
    profiles=s.describe(paths,len(pcm),sr)
    paths['fixed']={k:paths['independent']['standard'] for k in s.PROFILES}
    buf=io.BytesIO()
    np.savez(buf,**z,weights=w)
    return dict(ns=len(pcm),sr=sr,pcm=sha(pcm.tobytes()),**meta,profiles=profiles,paths=paths),buf.getvalue()

def main():
    dest=D/'run1/frozen'
    if dest.exists(): raise FileExistsError(dest)
    report=dict(plan=PLAN,source=SRC,code=sha(Path(__file__).read_bytes()),audio=AUDIO,
                soundfile=sf.__version__,libsndfile=sf.__libsndfile_version__,numpy=np.__version__,songs={})
    files={}
    for file,h in AUDIO.items():
        k=Path(file).stem
        raw=read(D.parent/'sm5'/file,h)
        pcm,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        item,data=extract(pcm,sr)
        files[k+'.npz']=data
        report['songs'][k]=dict(item,sha256=sha(data))
        print(k,pcm.shape,sr,item['period'],[len(a) for a in item['paths']['nested'].values()])
    verify()
    s.verify()
    s.upstream.verify()
    files['lock.json']=json.dumps(report,indent=2,allow_nan=False).encode()
    s.save(dest,files)
    print('anchor',sha(files['lock.json']))
if __name__=='__main__':main()
