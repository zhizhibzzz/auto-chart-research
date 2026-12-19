"""Frozen zero-shot timing test. One prediction per song and method across all charts."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from onsets import matches
from pick_audio import choose,select
from pulse import estimate,flux
from pulse_study import load_model
from reproduce import write_csv
from sm5_data import files,charts
from voice_audio import predict

MODEL_SHA = '4ea3b7dae1b32e1ae1a974576d4c954f58089becd59a88010a778fb21a847ace'


def infer_details(pcm,rate,model,thresholds,include_hybrid=False):
    duration = len(pcm)*1000/rate
    budget = int(duration*3/1000)
    grid = estimate(pcm,rate)
    events = predict(pcm,rate,model)
    results = {}
    for mode,g in [('context',None),('pulse',grid)]:
        rows = select(events,thresholds,budget,spacing=100,grid=g)
        results[mode] = [int(r['onset_ms']) for r in rows if r['selection']]
    env = flux(pcm,rate)
    peaks = find_peaks(env,distance=10)[0]
    peaks = peaks[(peaks+1)*5<duration]
    times = ((peaks+1)*5).tolist()
    path = choose(times,['flux']*len(times),env[peaks],budget,0,100)
    results['flux'] = [times[i] for i in path]
    voice_times = sorted({int(t) for t,_,_ in events})
    pools = dict(context=voice_times,pulse=voice_times,flux=times)
    if include_hybrid:
        from hybrid_audio import augment
        combined = augment(events,thresholds,times,env[peaks])
        for method,g in [('hybrid',None),('hybrid_pulse',grid)]:
            rows = select(combined,{**thresholds,'unknown':1.},budget,spacing=100,grid=g)
            results[method] = [int(r['onset_ms']) for r in rows if r['selection']]
            pools[method] = sorted({t for t,_,_ in combined})
    return results,grid['bpm'],len(events),pools


def infer(pcm,rate,model,thresholds):
    return infer_details(pcm,rate,model,thresholds)[:3]


def evaluate(root,detector,output):
    if hashlib.sha256(detector.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError('Frozen First Time detector required')
    model,thresholds = load_model(detector)
    out = []
    for song,audio,ssc in files(root):
        pcm,rate = sf.read(audio,always_2d=True)
        duration = len(pcm)*1000/rate
        predictions,bpm,n = infer(pcm,rate,model,thresholds)
        refs = list(charts(ssc.read_text(encoding='utf-8-sig')))
        if sorted(level for level,_,_ in refs)!=sorted(['Beginner','Easy','Medium','Hard','Challenge']):
            raise ValueError('Unexpected chart set')
        for level,credit,times in refs:
            if not 0<=times[0]<=times[-1]<duration:
                raise ValueError('Chart falls outside audio')
            for method,picks in predictions.items():
                if any(b-a<100 for a,b in zip(picks,picks[1:])):
                    raise ValueError('Spacing violation')
                row = dict(song=song,split='test',difficulty=level,credit=credit,
                           duration_ms=round(duration,3),estimated_bpm=bpm,events=n,
                           method=method,reference=len(times),selected=len(picks))
                for tol in (25,50):
                    hits = matches(picks,times,tol)
                    row['hits'+str(tol)] = hits
                    row['f1_'+str(tol)] = round(2*hits/(len(picks)+len(times)),6)
                out.append(row)
    write_csv(output,out)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('root','detector','output'):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    if args.output.suffix.lower()!='.csv':
        cli.error('Expected separate CSV output')
    evaluate(**vars(args))
