import sys,math,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
BASE=D.parent/'audio-consensus-135/run1'
PLAN='972d24cddaba05e651fd0d5205585f515c0d13409fecf60ad1179a0585c7d1fa'
UP='657c9a5745ac516443e54782f0faf5e05507c876d3465f5686ecafcfbba5640d'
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
def distance(u,T):
    return min(u%12,12-u%12)*T/12
def smooth(u,T):
    d=distance(u,T)
    return .15*math.exp(-.5*(d/30)**2)+.075*math.exp(-.5*((T/2-d)/30)**2)
def main():
    verify()
    root=D.parent.parent/'research'
    read(root/'pulse.py','f040f3ffcaebe1e29d79b86ad9b2b94897facd45ee118b595daad80d80cd3a31')
    sys.path.insert(0,str(root))
    import pulse
    if Path(pulse.__file__).resolve()!=root/'pulse.py': raise ValueError('module')
    meta=json.loads(read(D.parent/'masked-phrase-131/run1/frozen/lock.json',
                      '8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))
    prior=json.loads(read(BASE/'frozen/scores.json',UP))['data']
    data={}
    for rec in meta['songs']:
        s=rec['meta']
        name=s['song']
        T=s['period_ms']
        values=[smooth(u,T) for u in range(48)]
        oracle=pulse.accents([distance(u,T) for u in range(48)],dict(beats_ms=[0],bpm=60000/T))
        err=max(abs(oracle-values))
        if not err<=1e-12: raise ValueError('accents')
        data[name]={g:[[x['local'],x['meter'],v] for x,v in zip(row,values)] for g,row in prior[name].items()}
        print(name,len(data[name]),'max_diff',err)
    dest=D/'run1/frozen'
    dest.mkdir(exist_ok=False)
    b=json.dumps(dict(plan=PLAN,code=sha(Path(__file__).read_bytes()),data=data),separators=(',',':')).encode()
    write(dest/'grid.json',b)
    print('anchor',sha(b))
if __name__=='__main__': main()
