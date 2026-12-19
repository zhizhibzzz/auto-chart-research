"""Target attacks versus generic onsets. No test data used by default."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from onsets import matches
from pick_audio import choose
from pulse import flux
from reproduce import write_csv
from sectoid import songs,chart_times
from voice_audio import features


def peaks(env,duration):
    idx = find_peaks(env,distance=10)[0]
    return idx[(idx+1)*5 < duration]


def inputs(mix,rate):
    env = flux(mix,rate)
    idx = peaks(env,len(mix)*1000/rate)
    times = (idx+1)*5
    x = features(mix,rate)[times//10]
    return times,env[idx],np.column_stack((x,np.log1p(env[idx])))


def targets(times,stem,refs):
    # Aligned local attack strength, and a separate chart supervision signal.
    center = times//5-1
    strength = stem[np.clip(center[:,None]+np.arange(-5,6),0,len(stem)-1)].max(axis=1)
    q = np.asarray(refs)
    near = np.searchsorted(q,times+25,side='right') > np.searchsorted(q,times-25)
    return np.column_stack((np.log1p(strength/max(np.median(strength),1e-9)),near))


def fit(path):
    xs,ys = [],[]
    for _,rate,g,b,raw in songs(path,'train'):
        t,_,x = inputs((g+b)*.5,rate)
        xs.append(x)
        ys.append(targets(t,flux(g,rate),chart_times(raw,len(g)*1000/rate)[96]))
    x,y = np.vstack(xs),np.vstack(ys)
    mu,sd = x.mean(0),x.std(0).clip(.001)
    z = (x-mu)/sd
    w = np.linalg.solve(z.T@z + 100*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return mu,sd,w


def path_for(times,scores,budget):
    ts = times.tolist()
    return [ts[i] for i in choose(ts,['attack']*len(ts),scores,budget,0,100)]


def predict(mix,rate,model):
    mu,sd,w = model
    t,f,x = inputs(mix,rate)
    scores = ((x-mu)/sd)@w
    budget = int(len(mix)*3/rate)
    return {k:(t,path_for(t,v,budget)) for k,v in
            [('mix',f),('stem_student',scores[:,0]),('chart_student',scores[:,1])]}


def evaluate(path,split):
    model = fit(path)
    rows = []
    for title,rate,g,b,raw in songs(path,split):
        duration = len(g)*1000/rate
        predictions = predict((g+b)*.5,rate,model)
        for name,pcm in [('guitar_only',g),('backing_only',b)]:
            env = flux(pcm,rate)
            idx = peaks(env,duration)
            t = (idx+1)*5
            predictions[name] = t,path_for(t,env[idx],int(len(g)*3/rate))
        for level,ref in chart_times(raw,duration).items():
            for method,(pool,picks) in predictions.items():
                row = dict(song=title,split=split,base=level,method=method,
                           reference=len(ref),selected=len(picks),candidates=len(pool),
                           covered25=matches(pool,ref,25))
                for tol in (25,50):
                    n = matches(picks,ref,tol)
                    row[f'hits{tol}'] = n
                    row[f'f1_{tol}'] = round(2*n/(len(ref)+len(picks)),6)
                rows.append(row)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--split',choices=['validation','test'],default='validation')
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.csv':
        cli.error('Use a new CSV path')
    write_csv(args.output,evaluate(args.archive,args.split))
