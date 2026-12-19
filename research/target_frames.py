"""Chart ranking with accompaniment displacement during training only."""
import argparse
from pathlib import Path
import numpy as np
from muldjord import external
from sectoid import songs,chart_times
from sectoid_study import path_for,peaks
from voice_audio import features
from pulse import flux
from onsets import matches
from reproduce import write_csv


def shift(x,n):
    y = np.zeros_like(x)
    if abs(n)<len(x):
        if n>0:
            y[n:] = x[:-n]
        elif n<0:
            y[:n] = x[-n:]
        else:
            y[:] = x
    return y


def labels(n,ref):
    q = np.asarray(ref)
    t = np.arange(n)*10
    return (np.searchsorted(q,t+25,side='right')>np.searchsorted(q,t-25)).astype(float)


def stats(x,y):
    return len(x),x.sum(0),x.T@x,y.sum(),x.T@y


def solve(parts):
    n,s,xx,total,xy = [sum(col) for col in zip(*parts)]
    mu = s/n
    cov = xx/n-np.outer(mu,mu)
    sd = np.sqrt(cov.diagonal().clip(1e-6))
    z = cov/np.outer(sd,sd)
    w = np.linalg.solve(z+.01*np.eye(len(s)),(xy/n-mu*total/n)/sd)
    return mu,w/sd


def train(path):
    original,extra = [],[]
    for _,rate,g,b,raw in songs(path,'train'):
        ref = chart_times(raw,len(g)*1000/rate)[96]
        for lag in (0,-80,80):
            mix = (g+(shift(b,round(rate*lag/1000)) if lag else b))*.5
            x = features(mix,rate)
            (extra if lag else original).append(stats(x,labels(len(x),ref)))
            del x
    return {'frame':solve(original),'displaced':solve(original+extra)}


def score(pcm,rate,models):
    x = features(pcm,rate)
    return {name:x@w-mu@w for name,(mu,w) in models.items()}


def infer(mix,rate,models):
    duration = len(mix)*1000/rate
    budget = int(len(mix)*3/rate)
    env = flux(mix,rate)
    idx = peaks(env,duration)
    sparse = (idx+1)*5
    result = {'flux':(sparse,path_for(sparse,env[idx],budget))}
    scores = score(mix,rate,models)
    for name,v in scores.items():
        result[name+'_sparse'] = sparse,path_for(sparse,v[sparse//10],budget)
        frames = np.arange(len(v))*10
        result[name] = frames,path_for(frames,v,budget)
    return result,scores


def normalize(x,target):
    rms = np.sqrt(np.mean(x*x,dtype=float))
    if rms<=0:
        raise ValueError('Silent control')
    return x*(target/rms)


def trials(title,split,rate,g,b,raw,models):
    mix = (g+b)*.5
    paths,original = infer(mix,rate,models)
    ref = chart_times(raw,len(g)*1000/rate)
    rows,controls = [],[]
    for base,times in ref.items():
        for method,(pool,picks) in paths.items():
            row = dict(song=title,split=split,base=base,method=method,
                       reference=len(times),selected=len(picks),covered25=matches(pool,times,25))
            for tol in (25,50):
                hits = matches(picks,times,tol)
                row[f'hits{tol}'] = hits
                row[f'f1_{tol}'] = round(2*hits/(len(picks)+len(times)),6)
            rows.append(row)
    rms = np.sqrt(np.mean(mix*mix,dtype=float))
    for source,pcm in [('no_guitar',b),('no_backing',g)]:
        altered = score(normalize(pcm,rms),rate,models)
        for name,v in altered.items():
            pool,picks = paths[name]
            fixed = np.asarray(picks)//10
            delta = original[name][fixed]-v[fixed]
            new = path_for(pool,v,len(picks))
            controls.append(dict(song=title,split=split,method=name,source=source,
                                 selected=len(picks),mean_drop=round(delta.mean(),6),
                                 reduced=int((delta>0).sum()),retained25=matches(new,picks,25),
                                 hits25=matches(new,ref[96],25),hits50=matches(new,ref[96],50)))
    return rows,controls


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sectoid',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--external',type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    models = train(args.sectoid)
    np.savez(args.output/'weights.npz',**{k:np.stack(v) for k,v in models.items()})
    split = 'external' if args.external else 'validation'
    corpus = external(args.external) if args.external else songs(args.sectoid,split)
    rows,controls = [],[]
    for title,rate,g,b,raw in corpus:
        a,c = trials(title,split,rate,g,b,raw,models)
        rows.extend(a)
        controls.extend(c)
        print(title,flush=True)
    write_csv(args.output/'timing.csv',rows)
    write_csv(args.output/'controls.csv',controls)
