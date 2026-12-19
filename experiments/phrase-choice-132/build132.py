"""Chart-only correspondence graph. No retention labels during graph creation."""
import sys, math, hashlib, itertools, json
from pathlib import Path
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent
UP=HERE.parent/'masked-phrase-131'
PLAN='415df7fee22adeb4004825f92d64ad83df84dcf5eff4b0dae552579d37953066'

def checked(p,h):
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=h: raise ValueError(p)
    return raw

checked(HERE/'plan.md',PLAN)
if (HERE/'plan.sha256').read_text().strip()!=PLAN: raise ValueError('plan')
checked(UP/'build131.py','2983e7034bd36f9959c424c5ca70fc200728cc72483111c640a0841f2c1e1e06')
checked(UP/'score131.py','e8b98c5c98c84c2ba26a6ffbe0579833b8afca6b6acdd069c18d1ce916487dd7')
sys.path.insert(0,str(UP))
from score131 import charts,libraries,raw_csv
from build131 import write,check,sha
LOCK=json.loads(checked(UP/'run1/frozen/lock.json','8ad18b5a75c3a3a9d2753855c93044f30fe156819fd784bd533919f4d7d12c44'))

def inputs():
    st,er=libraries()
    known={(r['song'],int(r['tier_base'])):r for r in raw_csv('tier_map.csv')}
    check(len(known)==27,'tiers')
    total=0
    for rec,raw in charts(LOCK['songs']):
        s=rec['meta']
        unique=[]
        for base,seq in st.chart_times(raw,s['duration_ms']).items():
            r=known.pop((s['song'],base))
            check(er.series_sha(seq)==r['series_hash'] and (seq in unique)==bool(int(r['is_duplicate'])),'hash')
            if seq not in unique: unique.append(seq)
        total+=len(unique)
        yield s,unique
    check(not known and total==25,'dedup')

def locate(t,T,phase):
    return divmod(math.floor(12*(t-phase)/T+.5),48)

def graph(high,T,phase,duration):
    raw=defaultdict(list)
    for i,t in enumerate(high):
        g,b=locate(t,T,phase)
        raw[g].append((b,i))
    counts=Counter()
    groups={}
    for g,events in raw.items():
        start=phase+g*4*T
        if start<0 or start+4*T>duration: counts['partial']+=1
        elif len(dict(events))!=len(events): counts['collision']+=1
        elif len(events)<2: counts['singleton']+=1
        else: groups[g]=dict(events)
    index=defaultdict(list)
    for g,slots in groups.items():
        for uv in itertools.combinations(slots,2): index[uv].append(g)
    # Each edge stores only anonymized within-tier event indices.
    records=[]
    for (u,v),gs in index.items():
        for g in gs:
            ref=[[],[],[]]
            pat=groups[g]
            for h in gs:
                if abs(h-g)<4: continue
                alt=groups[h]
                item=[alt[u],alt[v]]
                if pat.keys()==alt.keys(): ref[0].append(item)
                else:
                    ref[1].append(item)
                    if len(pat)==len(alt): ref[2].append(item)
            records.append([g,pat[u],pat[v],*ref])
    return dict(counts=dict(counts,usable=len(groups),nonempty=len(raw)),records=records)

def encode(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,default=str).encode()

def main():
    dest=HERE/'run1/frozen'
    dest.mkdir(exist_ok=False)
    entries=[]
    for s,tiers in inputs():
        for p,seq in enumerate(tiers[1:]):
            info=graph(seq,s['period_ms'],s['pulse_phase_ms'],s['duration_ms'])
            raw=encode(info)
            name=str(len(entries))+'.json'
            write(dest/name,raw)
            entries.append(dict(song=s['song'],pair=p,file=name,sha256=sha(raw)))
            print(s['song'],p,len(info['records']),info['counts'])
    check(len(entries)==17,'pairs')
    lock=encode(dict(entries=entries,plan=PLAN,code=sha(Path(__file__).read_bytes())))
    write(dest/'lock.json',lock)
    print('anchor',sha(lock))
if __name__=='__main__': main()
