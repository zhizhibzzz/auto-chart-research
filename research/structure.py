"""PCM-only texture changes and recurrence, independent of BPM, labels and duration."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly

HOP = 50
CUTS = np.unique(np.round(np.geomspace(1,401,33)).astype(int))[:-1]
FIELDS = ('start_ms','end_ms','change','level_db','similar_to_ms','similarity')


def texture(pcm, rate):
    if pcm.ndim != 2 or pcm.shape[1] not in (1,2) or not len(pcm) or rate<=0:
        raise ValueError('Expected mono or stereo PCM')
    signal = resample_poly(np.asarray(pcm,dtype=float),16000,rate,axis=0)
    if not np.isfinite(signal).all():
        raise ValueError('Nonfinite audio')
    # Use channel power so opposite-polarity channels do not cancel.
    count = len(signal)//800
    frames = signal[:count*800].reshape(count,800,-1) if count else None
    if not count:
        return np.empty((0,len(CUTS)))
    spec = np.fft.rfft(frames*np.hanning(800)[None,:,None],axis=1)
    power = np.mean(np.abs(spec)**2,axis=2)
    bands = np.add.reduceat(power,CUTS,axis=1)
    floor = max(1e-16,bands.mean()*1e-4)
    return np.log1p(bands/floor)


def novelty(x):
    score = np.zeros(len(x))
    cumulative = np.vstack((np.zeros(x.shape[1]),np.cumsum(x,axis=0)))
    for width in (30,60):
        i = np.arange(width,len(x)-width+1)
        delta = (cumulative[i+width]-2*cumulative[i]+cumulative[i-width])/width
        score[i] += .5*np.sqrt(np.mean(delta**2,axis=1))
    return score


def contrast(x):
    """Compare timbre after suppressing common-mode energy changes."""
    shape = x-x.mean(axis=1,keepdims=True)
    curve = np.zeros(len(x))
    for width in (40,80):
        i = np.arange(width,len(x)-width+1)
        cumulative = np.vstack((np.zeros(shape.shape[1]),np.cumsum(shape,axis=0)))
        delta = (cumulative[i+width]-2*cumulative[i]+cumulative[i-width])/width
        curve[i] += .5*np.sqrt(np.mean(delta**2,axis=1))
    return curve


def sections(pcm,rate,method='texture'):
    x = texture(pcm,rate)
    if method not in ('texture','contrast'):
        raise ValueError(method)
    curve = novelty(x) if method=='texture' else contrast(x)
    end = max(1,round(len(pcm)*1000/rate))
    if method=='contrast':
        cuts = find_peaks(curve,height=.55,prominence=.25,distance=90)[0]
    else:
        cuts = find_peaks(curve,height=.8,prominence=.35,distance=60)[0]
    edges = [0]+[int(i)*HOP for i in cuts if 2500<=i*HOP<=end-2500]+[end]
    # Merge adjacent near-identical texture distributions (e.g. a repeated accent).
    def descriptor(start, stop):
        data = x[start//HOP:stop//HOP]
        if not len(data):
            return np.zeros(2*x.shape[1])
        return np.r_[data.mean(axis=0),data.std(axis=0)]
    merged = [0]
    for i in range(1,len(edges)-1):
        d = descriptor(merged[-1],edges[i])-descriptor(edges[i],edges[i+1])
        if np.sqrt(np.mean(d*d)) >= .15:
            merged.append(edges[i])
    edges = merged+[end]
    result, profiles = [], []
    for start,stop in zip(edges,edges[1:]):
        lo = start//HOP
        profile = descriptor(start,stop)
        values = [float(np.sqrt(np.mean((profile-other)**2))) for other in profiles]
        prior = int(np.argmin(values)) if values else None
        power = np.mean(np.square(pcm[round(start*rate/1000):round(stop*rate/1000)],dtype=float))
        result.append(dict(start_ms=start,end_ms=stop,change=round(float(curve[lo]),5) if lo else 0.,
                           level_db=round(10*np.log10(max(power,1e-12)),3),
                           similar_to_ms=result[prior]['start_ms'] if values else '',
                           similarity=round(1/(1+values[prior]),5) if values else ''))
        profiles.append(profile)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('audio',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--method',choices=('texture','contrast'),default='texture')
    args=cli.parse_args()
    if args.audio.resolve()==args.output.resolve():
        cli.error('Choose a separate output')
    pcm,rate=sf.read(args.audio,always_2d=True)
    rows=sections(pcm,rate,args.method)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
