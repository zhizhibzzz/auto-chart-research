"""Offline constant-tempo grid from PCM. No chart, MIDI or filename features."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly, find_peaks


def flux(pcm,rate):
    signal = resample_poly(np.asarray(pcm,dtype=float),16000,rate,axis=0)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(signal,((256,255),(0,0))),512,axis=0)[::80]
    envelope = []
    prev = np.zeros(257)
    for start in range(0,len(frames),512):
        spec = np.abs(np.fft.rfft(frames[start:start+512]*np.hanning(512))).mean(axis=1)
        compressed = np.sqrt(spec)
        diff = np.diff(compressed,axis=0,prepend=prev[None,:])
        envelope.append(np.maximum(diff,0).sum(axis=1))
        prev = compressed[-1]
    return np.concatenate(envelope)


def estimate(pcm,rate):
    if pcm.ndim!=2 or pcm.shape[1] not in (1,2) or not len(pcm) or rate<=0 or not np.isfinite(pcm).all():
        raise ValueError('Expected finite mono or stereo PCM')
    empty = dict(bpm=None,beats_ms=[],contrast=0.,alternative_bpm=None)
    duration = len(pcm)*1000/rate
    if duration<2000:
        return empty
    env = flux(pcm,rate)
    env = np.maximum(env-gaussian_filter1d(env,12),0)
    if env.max()<1e-8:
        return empty
    peaks = find_peaks(np.r_[0,env,0],distance=10,height=.08*env.max())[0]-1
    if len(peaks)<4:
        return empty
    # Harmonic summation rewards periodic attacks across subdivisions.
    size = 1 << max(18,(len(env)-1).bit_length()+2)
    spectrum = np.abs(np.fft.rfft(env,n=size))
    tempo = np.arange(6500,19001)/100
    hz = tempo/60
    score = np.zeros_like(tempo)
    bins = np.arange(len(spectrum))
    for h,w in ((1,1.),(2,.8),(3,.35),(4,.55)):
        score += w*np.interp(h*hz*size/200,bins,spectrum)
    score *= np.exp(-.5*(np.log(tempo/120)/.65)**2)
    best = int(np.argmax(score))
    bpm = float(tempo[best])
    other = np.where(abs(tempo-bpm)>bpm*.04,score,0)
    period = 60000/bpm
    # An attack produces a positive spectral difference before its sample onset.
    phases = np.round(((peaks*5+5)%period)*256/period).astype(int)%256
    votes = np.bincount(phases,weights=env[peaks],minlength=256)
    support = gaussian_filter1d(votes,256*25/period,mode='wrap')
    phase = np.argmax(support)*period/256
    contrast = float(score[best]/max(np.median(score),1e-12))
    if contrast<2.:
        return empty
    grid = np.arange(phase,duration,period)
    return dict(bpm=bpm,beats_ms=[round(float(t),3) for t in grid if round(float(t),3)<duration],
                contrast=round(contrast,4),alternative_bpm=float(tempo[np.argmax(other)]))


def accents(times,grid):
    if not grid['beats_ms']:
        return np.zeros(len(times))
    period = 60000/grid['bpm']
    phase = grid['beats_ms'][0]
    dist = np.abs((np.asarray(times)-phase+period/2)%period-period/2)
    beat = np.exp(-.5*(dist/30)**2)
    half = np.exp(-.5*((period/2-dist)/30)**2)
    return .15*beat+.075*half


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('audio',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    if args.audio.resolve()==args.output.resolve():
        cli.error('Choose a separate output')
    pcm,rate=sf.read(args.audio,always_2d=True)
    grid=estimate(pcm,rate)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(grid,indent=2),encoding='utf8')
    print(grid['bpm'],len(grid['beats_ms']))
