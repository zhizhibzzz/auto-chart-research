"""Audio-only supplemental attacks. Unknown attacks have no inferred instrument."""
import argparse
from bisect import bisect_left
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from pick_audio import save,select
from pulse import estimate,flux
from pulse_study import load_model
from voice_audio import predict


def augment(events,thresholds,times,values):
    result = list(events)
    known = sorted(t for t,_,_ in result)
    if len(times)!=len(values):
        raise ValueError('Inconsistent peak data')
    if not len(times):
        return result
    scale = np.median(values)
    if scale<=0:
        return result
    # A median peak receives the score of a just-detected voice.
    for t,v in zip(times,values):
        i = bisect_left(known,t-25)
        if i==len(known) or known[i]>t+25:
            result.append((t,'unknown',float(v/scale)))
    return sorted(result)


def analyze(pcm,rate,model,thresholds,pulse=False):
    events = predict(pcm,rate,model)
    duration = len(pcm)*1000/rate
    env = flux(pcm,rate)
    peaks = find_peaks(env,distance=10)[0]
    peaks = peaks[(peaks+1)*5<duration]
    times = ((peaks+1)*5).tolist()
    events = augment(events,thresholds,times,env[peaks])
    return select(events,{**thresholds,'unknown':1.},int(duration*3/1000),spacing=100,
                  grid=estimate(pcm,rate) if pulse else None)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('audio','model','output'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--pulse',action='store_true')
    args = cli.parse_args()
    if args.output.suffix.lower()!='.csv' or args.output.resolve() in (args.audio.resolve(),args.model.resolve()):
        cli.error('Use a separate CSV')
    pcm,rate = sf.read(args.audio,always_2d=True)
    save(args.output,analyze(pcm,rate,*load_model(args.model),args.pulse))
