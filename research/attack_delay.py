"""Offline onset calibration. Labels never shift the audio or predictions."""
import argparse
from pathlib import Path
import numpy as np
from pulse import flux
from reproduce import write_csv
from sectoid import songs,chart_times


def offsets(env,refs,half=10):
    center = np.rint(np.asarray(refs)/5).astype(int)-1
    good = (center>=half)&(center+half<len(env))
    indices = center[good,None]+np.arange(-half,half+1)
    windows = env[indices]
    valid = np.ptp(windows,axis=1)>1e-8
    idx = indices[np.arange(len(indices)),windows.argmax(axis=1)]
    return ((idx+1)*5-np.asarray(refs)[good])[valid]


def summary(song,source,split,env,refs):
    delta = offsets(env,refs)
    q = np.percentile(delta,[10,50,90])
    return dict(song=song,source=source,split=split,reference=len(refs),usable=len(delta),
                p10=round(q[0],3),median=round(q[1],3),p90=round(q[2],3),
                early=int((delta< -25).sum()),late=int((delta>25).sum()))


def synthetic():
    rate = 44100
    starts = np.arange(100)*rate//4+rate//4+np.arange(100)*11%221
    for kind in ('click','noise','tone','ramp'):
        x = np.zeros(26*rate)
        t = np.arange(rate//6)/rate
        rng = np.random.default_rng(42)
        for i,s in enumerate(starts):
            y = np.sin(2*np.pi*(110+33*(i%20))*t)
            if kind=='click':
                y = (t==0)
            if kind=='noise':
                y = rng.normal(size=len(t))
            if kind=='ramp':
                y *= np.minimum(1,t/.04)
            x[s:s+len(t)] = y*np.exp(-t/.05)
        yield summary('synthetic',kind,'control',flux(x[:,None],rate),starts*1000/rate)


def run(path):
    yield from synthetic()
    for split in ('train','validation'):
        for title,sr,g,b,raw in songs(path,split):
            ref = chart_times(raw,len(g)*1000/sr)[96]
            for name,pcm in [('mix',(g+b)/2),('guitar',g),('backing',b)]:
                yield summary(title,name,split,flux(pcm,sr),ref)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix!='.csv':
        cli.error('New CSV required')
    write_csv(args.output,list(run(args.archive)))
