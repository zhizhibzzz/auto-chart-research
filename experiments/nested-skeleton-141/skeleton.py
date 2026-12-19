"""Offline three-density onset skeleton. No chart features or lane generation."""
import argparse,csv,io,json,sys,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf

D=Path(__file__).resolve().parent
PREVIOUS=D.parent/'stream-skeleton-138'
PLAN='b1b88a9b7ad38437222a82af3e8856d18ac7c0e9872465c6f5c94984e6c84bee'
LOCK='642b3653882f767586947b8868d170b55d0c3d1b744f36aa011e51971da03feb'
PROFILES={'light':(2,180),'standard':(3,100),'dense':(5,60)}

def checksum(data): return hashlib.sha256(data).hexdigest()
def locked(p,h):
    b=p.read_bytes()
    if checksum(b)!=h: raise ValueError(f'Changed file: {p}')
    return b
def verify():
    locked(D/'plan.md',PLAN)
    if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
    locked(PREVIOUS/'build138.py','1b060b22a9b200e2cb8b824afb8546b9dba3a156e45c231db536ad24c3c3660d')
verify()
sys.path.insert(0,str(PREVIOUS))
import build138 as upstream

def select(times,weights,nsamples,sr):
    times=np.asarray(times)
    weights=np.asarray(weights,dtype=float)
    if (times.ndim!=1 or weights.shape!=times.shape or not np.isfinite(weights).all() or
        np.any(np.diff(times)<=0) or np.any(times<0) or np.any(times>=nsamples*1000/sr)):
        raise ValueError('invalid candidate set')
    domain=np.arange(len(times))
    paths={'independent':{},'nested':{}}
    def choose(indices,profile):
        density,gap=PROFILES[profile]
        budget=nsamples*density//sr
        idx=upstream.pick_audio.choose(times[indices].tolist(),['attack']*len(indices),weights[indices],budget,0,gap)
        return indices[idx]
    for profile in PROFILES:
        paths['independent'][profile]=choose(domain,profile)
    subset=paths['independent']['dense']
    paths['nested']['dense']=subset
    for profile in ('standard','light'):
        subset=choose(subset,profile)
        paths['nested'][profile]=subset
    return paths

def from_candidates(z,nsamples,sr):
    ts=z['times']
    weight=z['U_score']+.5*z['R'][:,0]
    indices=select(ts,weight,nsamples,sr)
    paths={m:{k:ts[v].tolist() for k,v in subsets.items()} for m,subsets in indices.items()}
    if paths['independent']['standard']!=z['link'].tolist(): raise ValueError('standard differs from 138')
    return weight,paths

def analyze(pcm,sr):
    if not 16000<=sr<=96000 or pcm.ndim!=2 or pcm.shape[1]!=2 or len(pcm)<2*sr:
        raise ValueError('Expected >=2s stereo PCM, 16 to 96 kHz')
    if not np.isfinite(pcm).all() or not pcm.any(): raise ValueError('silent or non-finite PCM')
    meta,z=upstream.analyze(np.asarray(pcm,dtype=np.float32),sr)
    weights,paths=from_candidates(z,len(pcm),sr)
    return meta,z,weights,paths

def describe(paths,ns,sr):
    report={}
    for name,profiles in paths.items():
        report[name]={}
        for profile,(rate,gap) in PROFILES.items():
            seq=profiles[profile]
            target=ns*rate//sr
            real=min((b-a for a,b in zip(seq,seq[1:])),default=None)
            if len(seq)>target or (real is not None and real<gap): raise ValueError('budget/spacing')
            report[name][profile]=dict(target=target,count=len(seq),shortfall=target-len(seq),
                                        min_gap_ms=gap,actual_min_ms=real)
    n=paths['nested']
    if not set(n['light'])<=set(n['standard'])<=set(n['dense']): raise ValueError('subset')
    return report

def as_csv(items):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(items)
    return out.getvalue().encode('utf-8')

def export(meta,z,weights,paths):
    flags={name+'_'+p:set(seq) for name,subset in paths.items() for p,seq in subset.items()}
    rows=[]
    for t,(f,h),v in zip(z['times'],z['raw'],weights):
        rows.append(dict(onset_ms=int(t),source='FH' if f and h else 'F' if f else 'H',score=float(v),
                         **{m:int(t in s) for m,s in flags.items()}))
    if not rows: raise ValueError('no onset candidates')
    return {'onsets.csv':as_csv(rows),'summary.json':json.dumps(meta,indent=2,allow_nan=False).encode()}

def save(dest,payload):
    dest.mkdir(exist_ok=False)
    for file,b in payload.items():
        with (dest/file).open('xb') as f: f.write(b)
        locked(dest/file,checksum(b))

def process(source,dest):
    if dest.exists(): raise FileExistsError(dest)
    raw=source.read_bytes()
    x,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
    meta,z,weights,paths=analyze(x,sr)
    details=dict(audio_sha256=checksum(raw),sample_rate=sr,samples=len(x),duration_ms=meta['duration'],
                 period_ms=meta['period'],candidates=len(z['times']),profiles=describe(paths,len(x),sr),
                 limits='Experimental onset skeleton only. No lanes. No guarantee of chart agreement or playability.')
    save(dest,export(details,z,weights,paths))
    return details

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stereo_file',type=Path)
    ap.add_argument('new_directory',type=Path)
    args=ap.parse_args()
    print(json.dumps(process(args.stereo_file,args.new_directory),indent=2))
