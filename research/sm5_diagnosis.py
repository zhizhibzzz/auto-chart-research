"""Offline oracle diagnostics only. Never pass reference labels into audio inference."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from onsets import matches
from pulse_study import load_model
from reproduce import read_csv,write_csv
from sm5_data import files,charts
from sm5_study import MODEL_SHA,infer_details


def ceilings(candidates,ref,count):
    """Max hits with spacing alone, then with spacing and exact cardinality."""
    ts = np.array(sorted(set(candidates)),dtype=float)
    if not isinstance(count,int) or count<0 or count>len(ts):
        raise ValueError('Invalid count')
    refs = np.array(sorted(ref),dtype=float)
    # Chosen windows are disjoint (100 > 2*25), even for near-coincident labels.
    hit = (np.searchsorted(refs,ts+25,side='right')>np.searchsorted(refs,ts-25))
    last = -np.inf
    free = 0
    for t in ts[hit]:
        if t-last>=100:
            free += 1
            last = t
    # Prefix DP. prev[j] covers first j candidates with one fewer slot.
    cutoff = np.searchsorted(ts,ts-100,side='right')
    prev = np.zeros(len(ts)+1,dtype=int)
    for _ in range(count):
        take = prev[cutoff]+hit
        prev[0] = -count-1
        np.maximum.accumulate(take,out=prev[1:])
    if prev[-1]<0:
        raise ValueError('Cannot place requested count')
    return free,int(prev[-1])


def breakdown(candidates,ref,picks):
    unique = sorted(set(candidates))
    if not set(picks)<=set(unique) or any(b-a<100 for a,b in zip(picks,picks[1:])):
        raise ValueError('Invalid prediction path')
    wide = matches(unique,ref,50)
    narrow = matches(unique,ref,25)
    free,exact = ceilings(unique,ref,len(picks))
    cap = min(free,len(picks))
    actual = matches(picks,ref,25)
    levels = [len(ref),wide,narrow,free,cap,exact,actual]
    if any(a<b for a,b in zip(levels,levels[1:])):
        raise ValueError('Non-monotonic bounds')
    return dict(reference=len(ref),candidates=len(unique),selected=len(picks),
                uncovered50=len(ref)-wide,tolerance=wide-narrow,spacing=narrow-free,
                budget=free-cap,fill=cap-exact,ranking=exact-actual,
                exact_ceiling=exact,hits25=actual)


def evaluate(root,detector,output,hybrid=False):
    if hashlib.sha256(detector.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError('Frozen detector required')
    model,thresholds = load_model(detector)
    old = {(r['song'],r['difficulty'],r['method']):r for r in read_csv('sm5_timing.csv')}
    out = []
    for song,audio,ssc in files(root):
        pcm,rate = sf.read(audio,always_2d=True)
        pred,_,_,pools = infer_details(pcm,rate,model,thresholds,hybrid)
        for level,_,ref in charts(ssc.read_text(encoding='utf-8-sig')):
            for method,picks in pred.items():
                row = breakdown(pools[method],ref,picks)
                if method.startswith('hybrid'):
                    unknown = len(set(picks)-set(pools['context']))
                    out.append(dict(song=song,difficulty=level,method=method,unknown=unknown,**row))
                    continue
                baseline = old[song,level,method]
                if any(row[k]!=int(baseline[k]) for k in ('reference','selected','hits25')):
                    raise ValueError('Prediction drift')
                if not hybrid:
                    out.append(dict(song=song,difficulty=level,method=method,**row))
    if len(out)!=(30 if hybrid else len(old)):
        raise ValueError('Missing comparisons')
    write_csv(output,out)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('root','detector','output'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--hybrid',action='store_true')
    args = cli.parse_args()
    if args.output.suffix.lower()!='.csv':
        cli.error('Expected CSV output')
    evaluate(**vars(args))
