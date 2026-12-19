"""Truth is introduced only after the prediction lock."""
from collections import defaultdict
from fractions import Fraction as F
from build130 import (ROOT,PLAN,MODES,check,rows,read,data,sha,dump,table,
                      save,groupby,json,Path,argparse)

def mean(xs):
    xs=list(xs)
    return sum(xs,F())/len(xs)

def sections(ts):
    return {j:[i for i,t in enumerate(ts) if 250*j+120<=t<=250*j+220] for j in range(7,13)}

def quality(states,base):
    d=[mean(s=='D' for s in row) for row in states]
    u=[mean(s!='W' for s in row) for row in states]
    flips=[all(s=='S' for s in row) for row in states[:5]]
    out=dict(D=mean(d),U=mean(u),complete=int(min(d)>F(1,2)),
             risk=int(any(x and y for x,y in zip(flips,flips[1:]))),
             probe=mean(d[1:3]),recovery=mean(d[3:]))
    for label,a,b in [('gain','S','D'),('loss','D','S')]:
        out[label]=mean(mean(x==a and y==b for x,y in zip(l,r)) for l,r in zip(base,states))
    return out

def paired(a,b):
    v=[mean(x==y=='D' for x,y in zip(l,r)) for l,r in zip(a[1:3],b[1:3])]
    return mean(v),int(min(v)>F(1,2))

def compute(raw):
    cases={(ds,r['case_id']):r for ds in ('114','122','128') for r in rows(data(ds,'cases.csv'))}
    check(len(cases)==864,'truth')
    scores={}; bits={}; pairs=defaultdict(list); neg=defaultdict(list)
    paths={}; truth={}; groups=defaultdict(list)
    changes=[]; details=[]
    for key,g in groupby(rows(raw),lambda r:(r['dataset'],r['case_id'])):
        ds,cid=key
        c=cases[key]
        check(key not in scores,'duplicate')
        group=list(g)
        ts=[int(r['t']) for r in group]
        check(ts==list(range(1020,3260,20)),'time')
        windows=sections(ts)
        y=list(zip(*(map(int,c['truth_obj'+i+'_pitches'].split(';')) for i in '12')))
        check(len(y)==13 and all(x!=z for x,z in y[7:]),'truth')
        truth[key]=y[7:]
        pred={m:[tuple(map(int,r[m].split())) for r in group] for m in MODES}
        paths[key]=pred
        states={}
        for m,v in pred.items():
            check(all(len(x)==2 and sorted(x)==sorted(n) for x,n in zip(v,pred['N'])),'U changed')
            states[m]=[''.join('D' if v[i]==y[j] else 'S' if v[i]==y[j][::-1] else 'W' for i in idx)
                       for j,idx in windows.items()]
        bits[key]=states
        scores[key]={m:quality(s,states['base']) for m,s in states.items()}
        for m,s in states.items():
            q=scores[key][m]
            check(q['D']-scores[key]['base']['D']==q['gain']-q['loss'],'decomposition')
            details.append(dict(ds=ds,case=cid,method=m,pcm=c['pcm_sha256'],notes='/'.join(s),**q))
            for j,idx in windows.items():
                for i,a,b in zip(idx,states['base'][j-7],s[j-7]):
                    if a!=b: changes.append(dict(ds=ds,case=cid,method=m,t=ts[i],j=j,change=a+b))
        if ds=='128':
            cond=c['condition']
            pairs[cond,c['base_id']].append(key)
            for sub in ('all',c['shape']): groups[ds,cond,sub].append(key)
            if cond=='blind': neg[ds,c['base_id']].append(key)
        elif c['kind']=='positive':
            dims=['all',c['shape'],'center'+c['center'],'db'+c['level_db']]
            if ds=='114': dims.append(c['timbre_condition']+c['level_db'])
            for dim in dims: groups[ds,'positive',dim].append(key)
        else: neg[ds,c['paired_pcm_id']].append(key)
    check(scores.keys()==cases.keys(),'missing')
    controls=[]
    for (ds,tag),(a,b) in neg.items():
        check(cases[a]['pcm_sha256']==cases[b]['pcm_sha256'] and paths[a]==paths[b],'control')
        check(truth[a]==[p[::-1] for p in truth[b]],'reversed labels')
        for m in MODES:
            half=mean(scores[k][m]['D'] for k in (a,b))
            check(half<=F(1,2),'control D')
            controls.append(dict(ds=ds,pair=tag,method=m,D=half))
    check([sum(s==ds for s,_ in neg) for ds in ('114','122','128')]==[72,12,60],'neg')
    pair_rows=[]; pair_stats={}
    for (cond,tag),(a,b) in pairs.items():
        check({cases[k]['shape'] for k in (a,b)}=={'crossing','return'},'shapes')
        for m in MODES:
            p,stable=paired(bits[a][m],bits[b][m])
            pair_rows.append(dict(condition=cond,pair=tag,method=m,P=p,stable=stable))
    for cond in ('clear','bridge','blind'):
        pair_stats[cond]={}
        for m in MODES:
            v=[r for r in pair_rows if r['method']==m and r['condition']==cond]
            check(len(v)==60,'pairs')
            pair_stats[cond][m]=dict(P=mean(x['P'] for x in v),stable=sum(x['stable'] for x in v))
    check(all(v['P']==0 for v in pair_stats['blind'].values()),'blind')
    stats={}; agg=[]
    for (ds,cond,dim),keys in groups.items():
        for unit in (('marked','pcm') if ds!='128' else ('marked',)):
            z=defaultdict(list)
            for k in keys: z[cases[k]['pcm_sha256'] if unit=='pcm' else k].append(k)
            stats[ds,cond,dim,unit]={}
            for m in MODES:
                q={field:mean(mean(scores[k][m][field] for k in cluster) for cluster in z.values())
                   for field in scores[keys[0]][m]}
                stats[ds,cond,dim,unit][m]=q
                agg.append(dict(ds=ds,condition=cond,group=dim,unit=unit,n=len(z),method=m,**q))
    def ctx(c,field,shape='all',base='base'):
        z=stats['128',c,shape,'marked']
        return z['repeat'][field]-z[base][field]
    p=pair_stats['bridge']
    def diff(g,f):
        z=stats['122','positive',g,'pcm']
        return z['repeat'][f]-z['base'][f]
    tests={'1.P_base':p['repeat']['P']>p['base']['P'],'1.P_uniform':p['repeat']['P']>p['uniform']['P'],
           '1.stable':p['repeat']['stable']>p['base']['stable'],
           '2.recovery':ctx('bridge','recovery',base='N')>=-F(1,50),
           '2.clear':ctx('clear','D',base='N')>=-F(1,50),
           '3.complete':diff('all','complete')>=0,'3.D':diff('all','D')>=0,
           '3.risk':diff('all','risk')<=0,'5.blind':all(q['P']==0 for q in pair_stats['blind'].values()),
           '5.controls':max(x['D'] for x in controls)<=F(1,2)}
    for s in ('crossing','return'):
        tests['1.'+s]=ctx('bridge','probe',s)>=0
        tests['3.'+s]=diff(s,'D')>=0
    for cell in ('static0','static6','varying0','varying6'):
        z=stats['114','positive',cell,'marked']
        tests['4.'+cell]=z['repeat']['D']-z['base']['D']>=-F(1,50)
    summary=dict(primary_supported=all(tests.values()),tests=tests,paired=pair_stats,
                 recorded=stats['122','positive','all','pcm'],cases=len(scores),controls=len(neg))
    return {'summary.json':dump(summary),'cases.csv':table(details),'groups.csv':table(agg),
            'changes.csv':table(changes),'pairs.csv':table(pair_rows),'controls.csv':table(controls),
            'failures.csv':table(x for x in details if not x['complete'] or x['risk'] or x['loss'])}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('anchor')
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    f=ROOT/'run1/frozen'
    lock=json.loads(read(f/'lock.json',args.anchor))
    check(lock['plan']==PLAN and lock['code']==sha((ROOT/'build130.py').read_bytes()),'code')
    files=compute(read(f/'paths.csv',lock['paths']))
    save(args.out,files)
    print(files['summary.json'].decode())
