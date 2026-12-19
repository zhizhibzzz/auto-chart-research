"""Use the same coverage, assignment and layer weights as 144."""
import sys,json,csv
from build145 import D,U,P,I,OLD,METHODS,F,read,table,save,defaultdict,Path
ANCHOR='a55b1cf097fc47593c720d6fbcadbaff464663b4b2e6100c786652b21728fc1e'
read(U/'score144.py','d39eb127726f6dbf86757fd5f6f96f546e39a0786930645ce0520c886edf8485')
read(U/'freeze144.py','feadd0facbb68f69edcc5c3946b84fa4009297411fc6b29b3ae204ecd2670556')
sys.path.insert(0,str(U))
import score144 as base
def read_events():
    root=D/'run1/frozen'
    meta=json.loads(read(root/'lock.json',ANCHOR))
    read(D/'plan.md',P);read(D/'build145.py',meta['code'])
    if meta['source']!=I or meta['plan']!=P:raise ValueError('lock')
    z={};n={}
    for r in csv.DictReader(read(root/'events.csv',meta['sha']).decode().splitlines()):
        k=r['group'],int(r['time']),r['family']
        z[k]={m:F(r[m]) for m in METHODS}
        n[k]=int(r['solo_N'])
    if len(z)!=meta['n']:raise ValueError('size')
    return z,n
def dedup(pairs,m):
    groups=defaultdict(list)
    for r in pairs:
        groups[r['group'],r['a'],r['b'],*sorted([r['frame_a'],r['frame_b']])].append(r[m+'_both'])
    return base.mean(base.mean(v) for v in groups.values())
def split(layers,fields):
    parts=defaultdict(list)
    for r in layers:parts[tuple(r[f] for f in fields)].append(r)
    return [dict(zip(fields,key),layers=len(v),pairs=sum(r['covered'] for r in v),
                 **{m+s:base.mean(r[m+s] for r in v) for m in METHODS for s in ('','_both')}) for key,v in sorted(parts.items())]
def evaluate():
    data,n=read_events()
    old=json.loads(read(U/'run1/evaluation/summary.json','e45b4085e5758e503a622e9cc2b44db9f6f9d5f9a79a4d1cac52b18ded3e59f7'))
    # Parameterize the imported function for this process, without changing any upstream files.
    density=base.events()
    if density.keys()!=data.keys():raise ValueError('144 event keys')
    for k,r in data.items():r['density']=density[k]['density']
    base.M=[*METHODS,'density']
    votes=base.votes(data)
    nearby={(r['group_id'],int(r['frame_offset']),r['family']):n[r['group_id'],int(r['pred_time_ms']),r['family']]
            for r in base.src('match') if r['input']=='stereo' and int(r['matched'])}
    for v in votes:
        for side in ['a','b']: v['neighbors_'+side]=nearby.get((v['group'],v['frame'],v[side]))
    result=dict(total=len(votes),both=sum(r['both'] for r in votes),
                empty=sum(r['neighbors_a']==r['neighbors_b']==0 for r in votes if r['both']))
    if any(result[k]!=old[k] for k in ('total','both')):raise ValueError('vote count')
    files={'votes.csv':table(votes)}
    for mode in ('main','broad'):
        summary,rows=base.aggregate(votes,mode=='broad')
        control=old[mode]
        for k,y in control.items():
            if k!='metrics' and summary[k]!=y:raise ValueError(k)
        baseline={r['method']:r for r in control['metrics']}
        for r in summary['metrics']:
            m=r['method']
            if m in [*OLD,'density'] and json.loads(json.dumps(r,default=str))!=baseline[m]:raise ValueError(m)
            r['dedup_strict']=dedup(rows['pairs'],m)
            print(mode,m,*[round(float(r[k]),6) for k in ['score','dedup','strict','dedup_strict','single']])
        rows['charts']=split(rows['layers'],['chart'])
        rows['families']=split(rows['layers'],['a','b'])
        rows['failures']=[r for r in rows['layers'] if r['solo']<=max(F(1,2),r['strength'],r['all'],r['stack'])
                          or r['solo_both']<=r['strength_both']]
        for k,v in rows.items():
            if v:files[mode+'_'+k+'.csv']=table(v)
        if mode=='main':
            wins=sum(r['solo_both']>r['strength_both'] for r in rows['charts'])
            if (summary['after'],summary['covered'],summary['unique'])!=(29,324,287):raise ValueError('support')
        result[mode]=summary
    z={r['method']:r for r in result['main']['metrics']}
    a,b=z['solo'],z['strength']
    broad=next(v['score'] for v in result['broad']['metrics'] if v['method']=='solo')
    checks=dict(chance=a['score']>F(1,2),strength=a['score']>b['score'],all=a['score']>z['all']['score'],
                stack=a['score']>z['stack']['score'],unique_chance=a['dedup']>F(1,2),unique_strength=a['dedup']>b['dedup'],
                strict=a['strict']>b['strict'],dedup_strict=a['dedup_strict']>b['dedup_strict'],broad=broad>=F(1,2),wins=wins>=4)
    print('wins',wins,'empty',result['empty'],checks)
    result.update(wins=wins,checks=checks,primary_supported=all(checks.values()))
    files['summary.json']=json.dumps(result,indent=2,default=str).encode()
    return files
if __name__=='__main__':
    dest=Path(sys.argv[1])
    if dest.exists():raise FileExistsError(dest)
    save(dest,evaluate())
