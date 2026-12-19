"""Abundance of isolated family detections relative to the entire excerpt."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
import csv,io,hashlib,json
D=Path(__file__).resolve().parent
U=D.parent/'family-reversal-144'
P='660fe11aebbf74b387c2211f8f7cf89f419c07a62ec4fa0b207fd17981ffe48d'
I='71b9f249874d6b039c3cd42f3dd6a79d5a0ff59fc09de370aa78adbf73113bdb'
OLD=['strength','bridge','mix','fixed']
POOLS=['solo','all','stack','past','future']
METHODS=OLD+POOLS+['raw']
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
    b=p.read_bytes()
    if sha(b)!=h:raise ValueError(p)
    return b
def save(folder,data):
    folder.mkdir(exist_ok=False)
    for k,b in data.items():
        with (folder/k).open('xb') as fp:fp.write(b)
        read(folder/k,sha(b))
def table(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return buf.getvalue().encode()
def inputs():
    read(D/'plan.md',P)
    if (D/'plan.sha256').read_text().strip()!=P:raise ValueError('plan')
    r=U/'run1/frozen'
    h=json.loads(read(r/'lock.json',I))
    rows=defaultdict(dict)
    for row in csv.DictReader(read(r/'events.csv',h['events']).decode().splitlines()):
        rows[row['group']][int(row['time']),row['family']]={m:F(row[m]) for m in OLD}
    if sum(map(len,rows.values()))!=h['count']:raise ValueError('duplicate')
    return rows
def extract(keys):
    data=sorted(keys)
    if len(set(data))!=len(data):raise ValueError('duplicate detection')
    times=[t for t,f in data]
    def window(a,b):return range(bisect_left(times,a),bisect_right(times,b))
    solo=[all(data[j][1]==f for j in window(t-25,t+25)) for t,f in data]
    def use(pool,j):return pool=='all' or solo[j]==(pool!='stack')
    sums={p:Counter(f for j,(t,f) in enumerate(data) if use(p,j)) for p in POOLS}
    result={}
    for i,(t,f) in enumerate(data):
        row=dict(isolated=int(solo[i]))
        before=list(window(t-2000,t-80));after=list(window(t+80,t+2000))
        for p in POOLS:
            idx=before if p=='past' else after if p=='future' else before+after
            local=Counter(data[j][1] for j in idx if use(p,j))
            n,N=local[f],sum(local.values())
            g,G=sums[p][f],sum(sums[p].values())
            for tag,v in zip(['_n','_N','_g','_G'],[n,N,g,G]):row[p+tag]=v
            row[p]=F(n*G-g*N,G*(N+1)) if G else F()
        row['raw']=row['solo_n']
        result[t,f]=row
    return result
def main():
    events=[]
    for group,raw in inputs().items():
        result=extract(list(raw))
        print(group,len(raw),sum(v['isolated'] for v in result.values()))
        for (t,f),r in result.items():
            events.append(dict(group=group,time=t,family=f,**raw[t,f],**r))
    blob=table(events)
    lock=json.dumps(dict(plan=P,source=I,code=sha(Path(__file__).read_bytes()),sha=sha(blob),n=len(events)),indent=2).encode()
    save(D/'run1/frozen',{'events.csv':blob,'lock.json':lock})
    print('anchor',sha(lock))
if __name__=='__main__':main()
