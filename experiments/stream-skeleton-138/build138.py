"""Audio-only event extraction, support and fixed-budget path selection."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks,resample_poly
from scipy.ndimage import median_filter
from scipy.stats import rankdata

D=Path(__file__).resolve().parent
LOCAL=D.parent
RESEARCH=LOCAL.parent/'research'
PLAN='b370a7595c7c024f46248e5c3922ded363927ff5988b91c97af17140fb1cfe3c'
SOURCES={'sectoid':(1,'9022f68edeab22a602cb22de02bd1fba0cacdff940ea7a9977f32a1a7e5e43c7',
                   ('Escape from chaosland','Feelings','Metal madness','War of freedom')),
         'muldjord':(2,'321c0f674d8d0d17981416eb46e030ef82b9420ac405febae753e66ed35468c7',
                    ('armygeddon','chaos_god','internal_degeneration','mutilated_mime'))}
DEPS={'pulse':'f040f3ffcaebe1e29d79b86ad9b2b94897facd45ee118b595daad80d80cd3a31',
      'pick_audio':'61e6a0227349162a219712dc6360435e51167ba3faf771447e9c163343d9deba',
      'voice_audio':'edd2d117f3fa0bd3ad1c37e4d6df3e02c2b3d922388e400ae8c1dd882e1c6d1c',
      'voice_runs':'a99f07312d362dd2b6843e66cdc836d56cb38623e7a8778e141623ff8b90ec23'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(data): return hashlib.sha256(data).hexdigest()
def read(p,h):
    buf=p.read_bytes()
    require(sha(buf)==h,p)
    return buf
def write(p,b):
    with p.open('xb') as f: f.write(b)
    read(p,sha(b))
def verify():
    read(D/'plan.md',PLAN)
    require((D/'plan.sha256').read_text().strip()==PLAN,'plan')
    for k,h in DEPS.items(): read(RESEARCH/(k+'.py'),h)
verify()
sys.path.insert(0,str(RESEARCH))
import pulse,pick_audio

def mixtures():
    for author,(version,h,names) in SOURCES.items():
        raw=read(LOCAL/(author+'.tar.gz'),h)
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as arc:
            for title in names:
                tracks=[]; hashes={}
                for name in ('guitar.ogg','song.ogg'):
                    data=arc.extractfile(f'fretsonfire-songs-{author}-{version}.dfsg/{title}/{name}').read()
                    hashes[name]=sha(data)
                    track,rate=sf.read(io.BytesIO(data),dtype='float32',always_2d=True)
                    require(rate==44100 and track.shape[1]==2 and len(track)>0,'stereo')
                    tracks.append(track)
                require(tracks[0].shape==tracks[1].shape,'unaligned')
                mix=(tracks[0]+tracks[1])*np.float32(.5)
                del tracks
                yield author+':'+title,mix,rate,hashes

def sustain(x):
    raw=np.zeros_like(x)
    if len(x)>20:
        raw[10:-10]=np.maximum(0,np.minimum(x[14:-6],x[20:])-np.maximum(x[6:-14],x[:-20]))
    return raw

def narrow(pcm,sr):
    samples=resample_poly(pcm.astype(float),16000,sr,axis=0)
    ms=np.column_stack((samples.mean(axis=1),(samples[:,0]-samples[:,1])/2))
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(ms,((512,511),(0,0))),1024,axis=0)[::80]
    window=np.hanning(1024)
    out=[]
    for i in range(0,len(frames),512):
        # Include four neighbors of each retained frequency.
        start=max(0,i-10)
        z=np.abs(np.fft.rfft(frames[start:i+522]*window,axis=-1))[...,1:261]
        x=np.sqrt(np.maximum(0,z-median_filter(z,size=(1,1,9))))[...,4:-4]
        v=sustain(x)
        v=np.add.reduceat(v,[0,4,12,28,60,124],axis=-1).reshape(len(x),12)
        # Ten-frame overlap on each side.
        out.append(v[i-start:i-start+512])
    return np.vstack(out)

def peaks(x,duration,offset):
    ix=find_peaks(x,distance=10)[0]
    ix=ix[((ix+offset)*5<duration)&(x[ix]>0)]
    return (ix+offset)*5,x[ix]

def local_ranks(v):
    return (rankdata(v)-.5)/len(v) if len(v) else np.empty(0)

def support(times,v,base,T):
    res=np.zeros((len(times),2))
    if T is None: return res
    lengths=np.sqrt((v*v).sum(1,keepdims=True))
    z=v/np.where(lengths>0,lengths,1)
    for rel in (-2,-1,-.5,.5,1,2):
        t=times+rel*T
        lo,hi=np.searchsorted(times,t-25),np.searchsorted(times,t+25,side='right')
        for j in range(int((hi-lo).max(initial=0))):
            i=np.flatnonzero(lo+j<hi)
            k=lo[i]+j
            values=base[k]
            sim=(z[k]*z[i]).sum(axis=1)
            if j==0: current=np.zeros_like(res)
            current[i,0]=np.maximum(current[i,0],values*sim)
            current[i,1]=np.maximum(current[i,1],values)
        if np.any(hi>lo): res+=current
    return res/6

def analyze(pcm,sr):
    require(pcm.ndim==2 and pcm.shape[1]==2 and np.isfinite(pcm).all(),'input')
    duration=len(pcm)*1000/sr
    budget=len(pcm)*3//sr
    bpm=pulse.estimate(pcm,sr)['bpm']
    T=None if not bpm else 60000/bpm
    tf,f=peaks(pulse.flux(pcm,sr),duration,1)
    color=narrow(pcm,sr)
    th,h=peaks(color.sum(axis=1),duration,0)
    ts=np.union1d(tf,th)
    v=color[ts//5]
    scores=np.zeros((len(ts),2))
    u=np.zeros(len(ts))
    for col,(t,x) in enumerate(((tf,f),(th,h))):
        idx=np.searchsorted(ts,t)
        scores[idx,col]=x
        u[idx]=np.maximum(u[idx],local_ranks(x))
    bonus=support(ts,v,u,T)
    paths={}
    for m,y in [('F',scores[:,0]),('H',scores[:,1]),('U',u),('link',u+bonus[:,0]*.5),('clock',u+bonus[:,1]*.5)]:
        valid=np.flatnonzero(y>0)
        selection=pick_audio.choose(ts[valid].tolist(),['attack']*len(valid),y[valid],budget,0,100)
        chosen=ts[valid[selection]]
        require(len(chosen)<=budget and np.all(np.diff(chosen)>=100),'path')
        paths[m]=chosen
    return dict(budget=budget,period=T,duration=duration),dict(times=ts,raw=scores,vectors=v,U_score=u,R=bonus,**paths)

def main():
    dest=D/'run1/frozen'
    dest.mkdir(exist_ok=False)
    lock=dict(plan=PLAN,code=sha(Path(__file__).read_bytes()),dependencies=DEPS,songs=[])
    for i,(name,pcm,sr,hashes) in enumerate(mixtures()):
        meta,values=analyze(pcm,sr)
        buf=io.BytesIO()
        np.savez(buf,**values)
        fname=f'{i}.npz'
        write(dest/fname,buf.getvalue())
        lock['songs'].append(dict(song=name,file=fname,sha256=sha(buf.getvalue()),input_files=hashes,
            pcm=sha(pcm.tobytes()),shape=list(pcm.shape),sr=sr,**meta))
        print(name,meta,len(values['times']),*[len(values[k]) for k in ('F','H','U','link','clock')],flush=True)
    verify()
    require(len(lock['songs'])==8,'cases')
    data=json.dumps(lock,indent=2,allow_nan=False).encode()
    write(dest/'lock.json',data)
    print('anchor',sha(data))
if __name__=='__main__': main()
