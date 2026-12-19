"""Frozen prediction scoring. No inference."""
import csv,io,json,sys
from fractions import Fraction as F
from statistics import mean
from pathlib import Path
from bisect import bisect_left
from scipy.stats import rankdata
from hashlib import sha256
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]/'research'
A='0c1951492f9a65ff3c0af856d651557aa2474ef4eb0342c1155975c15aa2878a'
PLAN='3f9744179b7b1d106637352131a4fbee4d224df2c09b90afa47f61e066b0ef31'
SRC='c986013b7253a530f8954b8adc901e36eb4e636251b9b4ddbccf8ae83102586b'
HIST='8d157a0302a5c549684204353907ec2128784f542eb952380f5f84785aef9bb5'
LEVELS={'light':['Beginner'],'standard':['Easy','Medium','Hard'],'dense':['Challenge']}
METHODS=['nested','independent','fixed','flux']
def read(p,h):
    b=p.read_bytes()
    if sha256(b).hexdigest()!=h: raise ValueError(str(p))
    return b
def csvbytes(rows):
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return b.getvalue().encode()
def hits(p,r,t):
    i=j=n=0
    while i<len(p) and j<len(r):
        if p[i]<r[j]-t: i+=1
        elif r[j]<p[i]-t: j+=1
        else:
            n+=1
            i+=1
            j+=1
    return n
def rho(x,y):
    if len(set(x))<2 or len(set(y))<2: return 0.
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
def count(x,k):
    return bisect_left(x,(k+1)*4000)-bisect_left(x,k*4000)
def windows(p,r,dur):
    return [dict(start=i*4000,pred=count(p,i),ref=count(r,i),
                 area='inner' if r[0]<i*4000 and r[-1]>=(i+1)*4000 else 'edge')
            for i in range(int(dur//4000))]
def blank(rows):
    z=[w['pred'] for w in rows if not w['ref']]
    return dict(total=len(z),points=sum(z),violations=sum(bool(v) for v in z),
                rate=F(sum(bool(v) for v in z),len(z)) if z else None,
                per=F(sum(z),len(z)) if z else None)
def one(path,ref,dur,pool):
    win=windows(path,ref,dur)
    nonempty=[w for w in win if w['ref']]
    def corr(z): return rho([w['ref'] for w in z],[w['pred'] for w in z])
    out=dict(selected=len(path),reference=len(ref),rho=corr(win),nonzero_rho=corr(nonempty),**blank(win))
    for tol in [25,50]:
        n=hits(path,ref,tol)
        bound=hits(pool,ref,tol)
        if n>bound: raise ValueError('unrestricted coverage')
        for k,v in dict(hits=n,precision=F(n,len(path)),recall=F(n,len(ref)),
                        f1=F(2*n,len(path)+len(ref)),pool_hits=bound).items():
            out[k+str(tol)]=v
    return out,win
def references():
    read(R/'sm5_data.py',SRC)
    sys.path.insert(0,str(R))
    import sm5_data
    for k,(_,_,_,_,h) in sm5_data.SONGS.items():
        src=read(D.parent/'sm5'/(k+'.ssc'),h)
        refs=list(sm5_data.charts(src.decode('utf-8-sig')))
        if sorted(a for a,_,_ in refs)!=sorted(sum(LEVELS.values(),[])): raise ValueError('chart set')
        yield k,{a:r for a,c,r in refs}
def frozen():
    read(D/'plan.md',PLAN)
    frozen=D/'run1/frozen'
    meta=json.loads(read(frozen/'lock.json',A))
    read(D/'freeze142.py',meta['code'])
    if meta['plan']!=PLAN: raise ValueError('plan mismatch')
    for k,item in meta['songs'].items():
        with np.load(io.BytesIO(read(frozen/(k+'.npz'),item['sha256'])),allow_pickle=False) as z:
            yield k,item,{key:z[key] for key in z}
def group(rows):
    return {key:mean(mean(r[key] for r in rows if r['profile']==pr) for pr in LEVELS)
            for key in ('f125','f150','rho','nonzero_rho','precision25','recall25')}
def evaluate():
    history={(r['song'],r['difficulty']):r for r in csv.DictReader(read(R/'data/sm5_timing.csv',HIST).decode('utf-8-sig').splitlines()) if r['method']=='flux'}
    audio=list(frozen())
    data=[]; allwin=[]; summary=[]; compare=[]; low_only={}; deficits=[]
    for (k,s,z),(song,refs) in zip(audio,references(),strict=True):
        if k!=song: raise ValueError(k)
        low_only[k]=len(refs['Beginner'])-hits(refs['Beginner'],refs['Challenge'],25)
        paths=s['paths']
        n=paths['nested']
        if not set(n['light'])<=set(n['standard'])<=set(n['dense']): raise ValueError('subset')
        for m in METHODS:
            for profile,levels in LEVELS.items():
                path=paths[m][profile]
                rate,gap={'light':(2,180),'standard':(3,100),'dense':(5,60)}['standard' if m=='fixed' else profile]
                diff=rate*s['ns']//s['sr']-len(path)
                if diff<0 or min(np.diff(path))<gap: raise ValueError('budget or gap')
                if diff: deficits.append((k,m,profile,diff))
                pool=z['times'][z['raw'][:,0]>0] if m=='flux' else z['times']
                if not set(path)<=set(pool): raise ValueError('noncandidate')
                for level in levels:
                    r=refs[level]
                    if not 0<=r[0]<=r[-1]<s['duration']: raise ValueError('outside')
                    base=dict(song=k,method=m,profile=profile,level=level)
                    row,win=one(path,r,s['duration'],pool)
                    data.append(dict(**base,**row))
                    allwin.extend(dict(**base,**w) for w in win)
            summary.append(dict(song=k,method=m,**group([x for x in data if x['song']==k and x['method']==m])))
        for level,ref in refs.items():
            p=paths['flux']['standard']
            row=history[k,level]
            this=[len(ref),len(p),hits(p,ref,25),hits(p,ref,50)]
            old=[int(row[t]) for t in ['reference','selected','hits25','hits50']]
            compare.append(dict(song=k,level=level,old=old,actual=this,equal=old==this))
    index={(r['song'],r['level'],r['method']):r for r in data}
    for r in data:
        for m in METHODS:
            r['delta25_'+m]=r['f125']-index[r['song'],r['level'],m]['f125']
    macro={}; gaps=[]
    for m in METHODS:
        macro[m]=group([r for r in data if r['method']==m])
        for area in ('all','edge','inner'):
            gaps.append(dict(method=m,area=area,**blank([r for r in allwin if r['method']==m and area in ('all',r['area'])])))
        print(m,{k:round(float(v),6) for k,v in macro[m].items()},gaps[-3:])
    for row in summary: print(row['song'],row['method'],*[round(float(row[t]),6) for t in ['f125','f150','rho']])
    b={r['method']:r for r in gaps if r['area']=='all'}
    a,i,c,f=[macro[m] for m in METHODS]
    wins=sum(next(r['f125'] for r in summary if r['song']==k and r['method']=='nested')>
             next(r['f125'] for r in summary if r['song']==k and r['method']=='flux') for k in low_only)
    criteria=dict(flux=a['f125']>f['f125'],wins=wins>=2,fixed=a['f125']>c['f125'],
                  independent=a['f125']+F(1,100)>=i['f125'],wide=a['f150']>=f['f150'],
                  density=a['rho']>f['rho'],blank=b['nested']['total']>0 and b['nested']['points']<=b['flux']['points'],
                  full=not deficits)
    res=dict(macro=macro,wins=wins,criteria=criteria,primary_supported=all(criteria.values()),deficits=deficits,
             history=sum(r['equal'] for r in compare),low_only=low_only)
    print({k:v for k,v in res.items() if k!='macro'})
    return {'summary.json':json.dumps(res,indent=2,default=str,allow_nan=False).encode(),
            **{k+'.csv':csvbytes(rows) for k,rows in dict(tiers=data,songs=summary,windows=allwin,
                blank=gaps,history=compare,failures=[r for r in data if r['method']=='nested' and
                (r['delta25_flux']<=0 or r['delta25_independent']<0 or r['points']>0)]).items() if rows}}
def save(dest,files):
    dest.mkdir(exist_ok=False)
    for name,b in files.items():
        with (dest/name).open('xb') as fp: fp.write(b)
        read(dest/name,sha256(b).hexdigest())
if __name__=='__main__':
    dest=Path(sys.argv[1])
    if dest.exists(): raise FileExistsError(dest)
    save(dest,evaluate())
