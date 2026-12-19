import json,math,hashlib,io
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
UP=D.parent/'masked-phrase-131/run1/frozen'
PLAN='b8e8e3a6ee40beae0541125abe215c463648794db7e38c08a5508f6a9b9805e8'

def sha(buf): return hashlib.sha256(buf).hexdigest()
def read(p,h):
    b=p.read_bytes()
    if sha(b)!=h: raise ValueError(p)
    return b
def write(p,b):
    with p.open('xb') as stream: stream.write(b)
    read(p,sha(b))
def verify():
    read(D/'plan.md',PLAN)
    if (D/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')

def rank(x):
    x=np.array(x)
    return (2*(x[None,:]<x[:,None]).sum(axis=1)+(x[None,:]==x[:,None]).sum(axis=1)).tolist()

def strength(u):
    return 3 if u%12==0 else 2 if u%6==0 else 1 if u%3==0 else 0

def cell(g,u,T,phase):
    return math.floor((phase+(4*g+u/12)*T)/5+.5)

def priorities(a,b,c,u):
    s=strength(u)
    return dict(local=a,remote=b,consensus=a+b,near=a+c,meter=s,
                meter_local=200*s+a,meter_consensus=200*s+a+b)

def main():
    verify()
    path=D/'run1/frozen'
    path.mkdir(exist_ok=False)
    lock=json.loads(read(UP/'lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
    ranks=json.loads(read(D.parent/'phrase-retrieval-133/run1/frozen/rankings.json',
                          'a565110a688f77a4fdcc7d5701b9b95522bbf7825d33a93d9e902f4fd2dfbc02'))['data']
    out={}
    for r in lock['songs']:
        s=r['meta']
        song=s['song']
        x={int(z[0]):float(z[1]) for z in np.load(io.BytesIO(read(UP/r['file'],r['sha256'])),allow_pickle=False)}
        a={int(g):rank([x[cell(int(g),u,s['period_ms'],s['pulse_phase_ms'])] for u in range(48)]) for g in ranks[song]}
        out[song]={}
        for g,ref in ranks[song].items():
            b,c=[a[ref[m][0]] for m in ('context','near')]
            out[song][g]=[priorities(a[int(g)][u],b[u],c[u],u) for u in range(48)]
        print(song,len(a)*48)
    payload=json.dumps(dict(plan=PLAN,code=sha(Path(__file__).read_bytes()),data=out),separators=(',',':')).encode()
    write(path/'scores.json',payload)
    print(sha(payload))
if __name__=='__main__': main()
