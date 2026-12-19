"""Reverse-time Bellman validation from upstream tables. No experiment imports."""
from pathlib import Path
import csv, hashlib, json, io
from collections import defaultdict
from fractions import Fraction as Q

here=Path(__file__).resolve().parent
ev=here/'run1/evaluation'
def read(path,anchor):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==anchor
    return raw
def source(folder,file,anchor):
    directory=here.parent/folder/'run1/frozen'
    target=json.loads(read(directory/'frozen_hashes.json',anchor))['files'][file]
    return csv.DictReader(io.StringIO(read(directory/file,target if type(target)==str else target['sha256']).decode('utf-8-sig')))
def average(xs):
    x=list(xs)
    return sum(x,Q())/len(x)

def reconstruct(n,fee):
    # minimal future costs, then greedily choose smallest next optimal state
    def edge(x,y):
        if not x: return 0
        return sum(min(30,5*abs(a-b)) for a,b in zip(x,y))
    suffix=[{} for x in n]
    for t in reversed(range(len(n))):
        for y in [n[t],n[t][::-1]]:
            suffix[t][y]=(0 if y==n[t] else fee[t])
            if t+1<len(n):
                suffix[t][y]+=min(v+edge(y,z) for z,v in suffix[t+1].items())
    output=[]
    for s in suffix:
        output.append(min((v+edge(output[-1] if output else None,z),z) for z,v in s.items())[1])
    return output

modes='N base repeat uniform once'.split()
src={'114':('pitch-identity-114','1bbb25dc8a6293433269f6299be7d0cc999ea6c17249ede7a336372f942b2998'),
     '122':('decoupled-transfer-results-122','bbf4d13707511c685b9229a114c365b2a14452c269efec1f0973ef4aec0465f7'),
     '128':('context-bridge-128-results','ed11aad805db0b5c84fb0b05556acfdd3ecb0723bfd879a8dd26e075322e5116'),
     '126':('voice-path-126','ecb3b39738b3d79859e68b15b146609f2fd4d60e2e63e679bf4a2e5d2e6e7563')}
cases={(d,x['case_id']):x for d,(folder,h) in src.items() if d!='126' for x in source(folder,'cases.csv',h)}
n=defaultdict(dict)
for ds in ('126','128'):
    folder,h=src[ds]
    for r in source(folder,'predictions.csv',h):
        k=r.get('dataset',ds),r['case_id']
        t=int(r['t_ms'])
        assert t not in n[k]
        n[k][t]=(int(r['N_obj1']),int(r['N_obj2']))
assert cases.keys()==n.keys()
frozen=here/'run1/frozen'
lock=json.loads(read(frozen/'lock.json','428f42a6f02e7c7af51868b07bc050e962e59159ac7a0751819402c34310e316'))
output=csv.DictReader(io.StringIO(read(frozen/'paths.csv',lock['paths']).decode()))
by_case={(x['ds'],x['case'],x['method']):x for x in csv.DictReader((ev/'cases.csv').read_text().splitlines())}
pairs=defaultdict(list)
frames=0
for k,x in n.items():
    ts=sorted(x)
    obs=[x[t] for t in ts]
    fees=[[5]*len(obs),[5 if not i or v!=obs[i-1] else 1 for i,v in enumerate(obs)],
          [1]*len(obs),[5 if not i or v!=obs[i-1] else 0 for i,v in enumerate(obs)]]
    preds=[obs]+[reconstruct(obs,w) for w in fees]
    for i,t in enumerate(ts):
        r=next(output)
        assert (r['dataset'],r['case_id'],int(r['t']))==(*k,t)
        for m,p in zip(modes,preds):
            assert tuple(map(int,r[m].split()))==p[i]
            frames+=1
    c=cases[k]
    a,b=[list(map(int,c['truth_obj'+num+'_pitches'].split(';'))) for num in '12']
    for m,v in zip(modes,preds):
        labels=defaultdict(str)
        for t,(u,w) in zip(ts,v):
            j,z=divmod(t,250)
            if j>=7 and 120<=z<=220:
                labels[j]+='D' if (u,w)==(a[j],b[j]) else 'S' if (w,u)==(a[j],b[j]) else 'W'
        d=[Q(s.count('D'),len(s)) for s in labels.values()]
        sw=[j for j,s in labels.items() if j<12 and set(s)=={'S'}]
        rec=by_case[(*k,m)]
        assert rec['notes']=='/'.join(labels.values())
        assert Q(rec['D'])==average(d) and int(rec['complete'])==all(q*2>1 for q in d)
        assert int(rec['risk'])==any(j+1 in sw for j in sw)
        if k[0]=='128': pairs[c['condition'],c['base_id'],m].append(labels)

agg=defaultdict(list)
for (cond,key,m),(l,r) in pairs.items():
    q=[average(a==b=='D' for a,b in zip(l[j],r[j])) for j in (8,9)]
    agg[cond,m].append((average(q),min(q)*2>1))
summary=json.loads((ev/'summary.json').read_bytes())
for (cond,m),rows in agg.items():
    s=summary['paired'][cond][m]
    assert average(r[0] for r in rows)==Q(s['P']) and sum(r[1] for r in rows)==s['stable']
assert next(output,None) is None
def files(p): return {f.name:f.read_bytes() for f in p.iterdir()}
assert files(ev)==files(here/'recalc')
print('cases',len(cases),'ordered states',frames,'verified case records',len(by_case),'paired records',len(pairs),'identical files',len(files(ev)))
