"""Frame-vote ablation for already frozen tracking outputs."""
import csv, io, json, hashlib, argparse
from itertools import groupby
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PLAN='809303015f7553ef8329a9019fe2eddc5a4e57aa1e35a4e77404818bf6c6433c'
SOURCES={
    '114': ('pitch-identity-114','1bbb25dc8a6293433269f6299be7d0cc999ea6c17249ede7a336372f942b2998'),
    '122': ('decoupled-transfer-results-122','bbf4d13707511c685b9229a114c365b2a14452c269efec1f0973ef4aec0465f7'),
    '126': ('voice-path-126','ecb3b39738b3d79859e68b15b146609f2fd4d60e2e63e679bf4a2e5d2e6e7563'),
    '128': ('context-bridge-128-results','ed11aad805db0b5c84fb0b05556acfdd3ecb0723bfd879a8dd26e075322e5116')}
MODES=('N','base','repeat','uniform','once')

def check(ok,what):
    if not ok: raise ValueError(what)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path,h):
    buf=path.read_bytes()
    check(sha(buf)==h,path)
    return buf

def data(ds,name):
    read(ROOT/'plan.md',PLAN)
    check((ROOT/'plan.sha256').read_text().lower().strip()==PLAN,'lock')
    folder,anchor=SOURCES[ds]
    p=ROOT.parent/folder/'run1/frozen'
    meta=json.loads(read(p/'frozen_hashes.json',anchor))['files'][name]
    return read(p/name,meta if isinstance(meta,str) else meta['sha256'])

def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))

def table(items):
    it=iter(items)
    r=next(it)
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(r),lineterminator='\n')
    w.writeheader()
    w.writerow(r)
    w.writerows(it)
    return out.getvalue().encode()

def dump(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,default=str)+'\n').encode()

def save(out,files):
    out.mkdir(exist_ok=False)
    for name,buf in files.items():
        with (out/name).open('xb') as dest: dest.write(buf)
        read(out/name,sha(buf))

def solve(seq,mode):
    if mode=='N': return tuple(seq)
    prev={}
    for i,y in enumerate(seq):
        dup=i>0 and seq[i-1]==y
        w={'base':5,'repeat':1 if dup else 5,'uniform':1,'once':0 if dup else 5}[mode]
        nxt={}
        for z,local in ((y,0),(y[::-1],w)):
            if not prev:
                nxt[z]=(local,(z,))
                continue
            nxt[z]=min((cost+local+5*(min(abs(z[0]-x[0]),6)+min(abs(z[1]-x[1]),6)),path+(z,))
                        for x,(cost,path) in prev.items())
        prev=nxt
    return min(prev.values())[1]

def build():
    seen=set()
    for src in ('126','128'):
        it=rows(data(src,'predictions.csv'))
        for (ds,cid),g in groupby(it,lambda x:(x.get('dataset',src),x['case_id'])):
            check((ds,cid) not in seen,'duplicate')
            seen.add((ds,cid))
            group=list(g)
            times=[int(r['t_ms']) for r in group]
            check(times==list(range(1020,3260,20)),'grid')
            def seq(m):
                return tuple((int(x[m+'_obj1']),int(x[m+'_obj2'])) for x in group)
            n=seq('N')
            pred={m:solve(n,m) for m in MODES}
            check(pred['base']==seq('dp_nr'),'base path')
            for i,t in enumerate(times):
                check(n[i][0]!=n[i][1],'unison slot')
                yield dict(dataset=ds,case_id=cid,t=t,
                        **{m:' '.join(map(str,v[i])) for m,v in pred.items()})
    check(len(seen)==864,'cases')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    out=ap.parse_args().out
    check(not out.exists(),'exists')
    before={d:sha(data(d,'predictions.csv')) for d in ('126','128')}
    paths=table(build())
    check(before=={d:sha(data(d,'predictions.csv')) for d in before},'input changed')
    lock=dump(dict(plan=PLAN,sources=before,code=sha(Path(__file__).read_bytes()),paths=sha(paths)))
    save(out,{'paths.csv':paths,'lock.json':lock})
    print(lock.decode(),sha(lock))

if __name__=='__main__': main()
