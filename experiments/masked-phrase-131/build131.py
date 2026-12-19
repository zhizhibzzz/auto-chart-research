"""Build score grids without opening annotations."""
import csv, hashlib, io, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'stem-retention-123/build/run1'
PLAN='cb839cac1143c6dd2f6b6cc1d8963d88402555b46f2ae10946f356fd585ffcc0'
ANCHOR='f01806eebf27d220b891d515732d52ba3cbe1ae15c97e920a44e54b135f825d6'
def check(ok,msg):
    if not ok: raise ValueError(msg)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read(path,h):
    raw=path.read_bytes()
    check(sha(raw)==h,path)
    return raw

def verify():
    read(HERE/'plan.md',PLAN)
    check((HERE/'plan.sha256').read_text().strip()==PLAN,'plan lock')

def source():
    meta=json.loads(read(SRC/'frozen_manifest.json',ANCHOR))['artifacts']
    def get(name):
        blob=read(SRC/name,meta[name]['sha256'])
        check(len(blob)==meta[name]['bytes'],name)
        return blob
    songs=json.loads(get('songs.json'))
    pulse=list(csv.DictReader(io.StringIO(get('pulse.csv').decode('utf-8-sig'))))
    check(len(songs)==len(pulse)==8,'songs')
    for s,p in zip(songs,pulse):
        check(s['song']==p['song'] and s['period_ms']==float(p['period_ms']) and
              s['pulse_phase_ms']==float(p['phase_ms']),'tempo')
        rows=csv.DictReader(io.StringIO(get(s['score_file']).decode('utf-8-sig')))
        seq=[]
        for i,r in enumerate(rows):
            check(i==int(r['cell']) and s['song']==r['song'],'grid')
            seq.append((float(r['mix_flux_sum']),int(r['main_layer_ok'])))
        x,ok=np.array(seq).T
        check(len(x)==s['n_frames'] and np.all(np.isfinite(x)) and
              set(ok)=={0,1} and ok.sum()==s['main_layer_cells'],'input')
        yield s,x,ok.astype(bool)

def nearest(x):
    return int(abs(x)+0.5)*(1 if x>=0 else -1)

def contexts(x,index,T):
    delta=np.array([nearest(j*T/4) for j in range(-16,17) if abs(j)>=3])
    check(index.min()+delta.min()>=0 and index.max()+delta.max()<len(x),'margin')
    v=x[index[:,None]+delta]
    v-=v.mean(axis=1,keepdims=True)
    norm=np.sqrt((v*v).sum(axis=1,keepdims=True))
    return v/np.where(norm==0,1,norm)

def features(x,ok,T):
    idx=np.flatnonzero(ok)
    v=np.zeros((len(x),28))
    v[idx]=contexts(x,idx,T)
    n=len(x)
    best=np.full((3,n),-np.inf)
    picks=np.full((3,n),-1,dtype=int)
    count=np.zeros(n,dtype=int)
    total=np.zeros(n)
    limit=int(n/(4*T))+1
    for k in range(-limit,limit+1):
        if abs(k)<4: continue
        offset=nearest(k*4*T)
        i=idx[(idx+offset>=0)&(idx+offset<n)]
        i=i[ok[i+offset]]
        j=i+offset
        count[i]+=1
        total[i]+=x[j]
        sim=(v[i]*v[j]).sum(axis=1)
        # Earlier k remains ahead on exact ties.
        for rank in range(3):
            take=(sim>best[rank,i]) | ((sim==best[rank,i]) & (j<picks[rank,i]))
            a=i[take]
            best[rank,a],sim[take]=sim[take],best[rank,a]
            picks[rank,a],j[take]=j[take],picks[rank,a]
    check(count[idx].min()>=3 and (picks[:,idx]>=0).all(),'references')
    refs=picks[:,idx]
    return np.column_stack([idx,x[idx],x[refs].mean(axis=0),total[idx]/count[idx],
                            best[0,idx],x[refs[0]],count[idx],refs.T])

def write(path,data):
    with path.open('xb') as f: f.write(data)
    read(path,sha(data))

def main():
    verify()
    folder=HERE/'run1/frozen'
    folder.mkdir(exist_ok=False)
    records=[]
    for i,(s,x,ok) in enumerate(source()):
        a=features(x,ok,s['period_ms']/5)
        buf=io.BytesIO()
        np.save(buf,a,allow_pickle=False)
        name=str(i)+'.npy'
        write(folder/name,buf.getvalue())
        records.append(dict(meta=s,file=name,sha256=sha(buf.getvalue())))
        print(s['song'],len(a),int(a[:,6].min()),int(a[:,6].max()))
    lock=dict(plan=PLAN,source=ANCHOR,code=sha(Path(__file__).read_bytes()),songs=records)
    raw=json.dumps(lock,indent=2,sort_keys=True).encode()
    write(folder/'lock.json',raw)
    print('anchor',sha(raw))

if __name__=='__main__': main()
