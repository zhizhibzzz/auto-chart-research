"""Local symmetric repetition from time and family detections alone."""
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_left,bisect_right
from pathlib import Path
import csv,io,json,hashlib
D=Path(__file__).resolve().parent
P='2b32207fb531e49503f70602b25eaef468faba04f9792ad4afd612eaa2b9183f'
I='4420035ddf4ee212ba9b42d28b8c4b5a6b096776353cec150fbb523714ab68e5'
M=['bridge','strength','density','global','local','mix','fixed']
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
    b=p.read_bytes()
    if sha(b)!=h:raise ValueError(p)
    return b
def table(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()
def save(dest,files):
    dest.mkdir(exist_ok=False)
    for f,b in files.items():
        with (dest/f).open('xb') as h:h.write(b)
        read(dest/f,sha(b))
def counts(t,ts):
    left=[t-x for x in ts[bisect_left(ts,t-1000):bisect_right(ts,t-80)]][::-1]
    right=[x-t for x in ts[bisect_left(ts,t+80):bisect_right(ts,t+1000)]]
    j=h=0
    for d in left:
        j=bisect_left(right,d-25,j)
        if j<len(right) and right[j]<=d+25:
            j+=1;h+=1
    return len(left),len(right),h
def scores(keys):
    series=defaultdict(list)
    for t,f in keys: series[f].append(t)
    for a in series.values():
        a.sort()
        if len(a)!=len(set(a)):raise ValueError('duplicate')
    result=[]
    for t,f in keys:
        p,q,h=counts(t,series[f])
        result.append((p,q,h,F(2*h,p+q) if p+q else F()))
    return result
def main():
    read(D/'plan.md',P)
    if (D/'plan.sha256').read_text().strip()!=P:raise ValueError('plan')
    source=read(D.parent/'relative-pick-67/build/stage1_event_scores.csv',I)
    pools=defaultdict(list)
    for r in csv.DictReader(source.decode('utf-8-sig').splitlines()):
        if r['pool']=='orig':pools[r['group_id']].append(r)
    out=[]
    if set(pools)!={'G6','G2','G1'}:raise ValueError('group')
    for group,rows in pools.items():
        keys=[(int(r['time_ms']),r['family']) for r in rows]
        for (t,f),(p,q,h,b),r in zip(keys,scores(keys),rows,strict=True):
            raw=F(r['original_s'])
            z=dict(group=group,time=t,family=f,p=p,q=q,h=h,bridge=b,strength=raw,density=p+q,
                   mix=raw+F(3,20)*b,fixed=sorted({k[1] for k in keys}).index(f))
            z.update({'global':F(r['g_base']),'local':F(r['l_base'])})
            out.append(z)
        print(group,len(rows))
    data=table(out)
    lock=dict(plan=P,source=I,code=sha(Path(__file__).read_bytes()),count=len(out),events=sha(data))
    meta=json.dumps(lock,indent=2).encode()
    save(D/'run1/frozen',{'events.csv':data,'lock.json':meta})
    print('anchor',sha(meta))
if __name__=='__main__':main()
