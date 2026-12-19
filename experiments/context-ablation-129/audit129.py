"""Check paths independently using integer DP costs and lexicographic ranks.
No solver import, no calls to either evaluator. Reads only saved evidence.
"""
from pathlib import Path
import csv
import json
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from collections import defaultdict

root=Path(__file__).resolve().parent
src=root.parent/"context-bridge-128-results/run1/frozen"
f=root/"run1/frozen"
e=root/"run1/evaluation"
def rows(p):
    return csv.DictReader(p.read_text(encoding="utf-8").splitlines())
def check(x):
    if not x: raise ValueError("verification disagreement")
def h(p):
    return sha256(p.read_bytes()).hexdigest()
def audit():
    check(h(src/'frozen_hashes.json')=='ed11aad805db0b5c84fb0b05556acfdd3ecb0723bfd879a8dd26e075322e5116')
    check(h(f/'hashes.json')=='fdc8d5eba01e7b46b3b8b57a21ff0a1cf51029cc568bc9d08c9deb1b3de2f3e7')
    check(h(f/'paths.csv')==json.loads((f/'hashes.json').read_bytes())['predictions'])
    for k in ('cases.csv','predictions.csv'):
        check(h(src/k)==json.loads((src/'frozen_hashes.json').read_bytes())['files'][k]['sha256'])
    check({x.name:h(x) for x in e.iterdir()}=={x.name:h(x) for x in (root/'recalc').iterdir()})
    for k,v in json.loads((e/'closure.json').read_bytes())['files'].items(): check(h(e/k)==v)

def solve(seq):
    # Remove common factor two. At each endpoint rank the two surviving prefixes
    # by (predecessor rank, final pair); backtrack from any prefix in O(delay).
    prev=None
    history=[]
    for pair in seq:
        node={}
        for y,pen in ((pair,0),(pair[::-1],1)):
            if prev:
                cost,rank,x=min((c+sum(min(abs(i-j),6) for i,j in zip(x,y)),r,x)
                                 for x,(c,r) in prev.items())
            else: cost,rank,x=0,0,None
            node[y]=(cost+pen,rank,x)
        order=sorted(node,key=lambda y:(node[y][1],y))
        prev={y:(node[y][0],order.index(y)) for y in node}
        history.append((min(prev,key=prev.get),{y:node[y][2] for y in node}))
    def at(i,end):
        y=history[end][0]
        for b in range(end,i,-1): y=history[b][1][y]
        return y
    return at

def main():
    audit()
    cases={r['case_id']:r for r in rows(src/'cases.csv')}
    obs=defaultdict(list)
    for r in rows(src/'predictions.csv'):
        obs[r['case_id']].append((int(r['N_obj1']),int(r['N_obj2'])))
    accuracy=defaultdict(dict)
    changes=defaultdict(int)
    count=0
    for cid,stream in groupby(rows(f/'paths.csv'),lambda r:r['case_id']):
        c=cases[cid]
        data=list(stream)
        seq=obs[cid]
        times=[int(x['t_ms']) for x in data]
        check(len(seq)==len(data)==112)
        lo=times.index(2100); hi=times.index(2500)
        end=len(data)-1
        all_at=solve(seq)
        right=solve(seq[lo:])
        truth=list(zip(*(map(int,c[k].split(';')) for k in ['truth_obj1_pitches','truth_obj2_pitches'])))
        for i,row in enumerate(data):
            t=times[i]
            expect={'N':seq[i],'full':all_at(i,end)}
            for lag in [0,100,250,500]:
                last=max(b for b in range(len(data)) if times[b]<=t+lag)
                expect['L'+str(lag)]=all_at(i,last)
            if lo<=i<=hi:
                expect.update(left=all_at(i,hi),inside=right(i-lo,hi-lo),right=right(i-lo,end-lo))
            for m,p in expect.items():
                check(tuple(map(int,row[m].split()))==p)
                count+=1
                for j in (8,9,10,11,12):
                    if not 250*j+120<=t<=250*j+220: continue
                    if c['condition']=='bridge':
                        accuracy[m,c['base_id'],j,t][c['shape']]=(truth[j]==p)
                        if j in (8,9) and p!=expect['full']: changes[m]+=1
    print('Verified predictions',count,'and identical evaluation/recalc directories')
    summary=json.loads((e/'summary.json').read_bytes())
    for m,v in summary['probe'].items():
        fractions=[]
        for j in (8,9):
            block=[a for (method,g,n,t),a in accuracy.items() if method==m and n==j]
            check(all(len(z)==2 for z in block))
            fractions.append(F(sum(all(z.values()) for z in block),len(block)))
        check(F(v)==sum(fractions)/2)
        print(m,'P',v,'ordered disagreements with full',changes[m])
    # Post-hoc age of evidence: by frame within each note, never pooling rates across notes.
    print('j,t_ms,L0,L100,L250,L500 [paired successes out of 60]')
    for j,t in sorted(set((j,t) for m,g,j,t in accuracy if j in (8,9,10))):
        print(j,t,*[sum(all(a.values()) for (k,g,n,u),a in accuracy.items() if k==m and n==j and t==u)
              for m in ('L0','L100','L250','L500')])
if __name__=='__main__':
    main()
