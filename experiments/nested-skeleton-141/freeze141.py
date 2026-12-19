from skeleton import D,PREVIOUS,PLAN,LOCK,checksum,locked,upstream,from_candidates,analyze,describe,save
from pathlib import Path
import numpy as np
import json,io

dest=D/'run1/frozen'
if dest.exists(): raise FileExistsError(dest)
src=PREVIOUS/'run1/frozen'
entries=json.loads(locked(src/'lock.json',LOCK))['songs']
first=upstream.mixtures()
name,pcm,sr,_=next(first)
first.close()
meta,actual,w,fresh=analyze(pcm,sr)
out=[]
for i,r in enumerate(entries):
    with np.load(io.BytesIO(locked(src/r['file'],r['sha256'])),allow_pickle=False) as f: z=dict(f)
    ns=r['shape'][0]
    weights,paths=from_candidates(z,ns,r['sr'])
    if i==0:
        if name!=r['song'] or checksum(pcm.tobytes())!=r['pcm'] or set(actual)!=set(z): raise ValueError('input')
        for k,x in actual.items():
            if not np.array_equal(x,z[k]): raise ValueError(k)
        if not np.array_equal(w,weights) or paths!=fresh: raise ValueError('paths')
        print('full reconstruction verified',name,len(weights),sorted(actual))
    counts=describe(paths,ns,r['sr'])
    print(r['song'],*[v['shortfall'] for group in counts.values() for v in group.values()])
    out.append(dict(song=r['song'],counts=counts,paths=paths))
payload=json.dumps(dict(plan=PLAN,source=LOCK,code=checksum((D/'skeleton.py').read_bytes()),
                         freeze=checksum(Path(__file__).read_bytes()),songs=out),separators=(',',':')).encode()
save(dest,{'paths.json':payload})
print('anchor',checksum(payload))
