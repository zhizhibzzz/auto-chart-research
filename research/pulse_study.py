"""Evaluate pulse tracking separately from chart agreement."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from difficulty import PRESETS, arrange
from groove_data import verify
from listening import BAR, RATE, load_archive, render
from onsets import matches
from pick_audio import preview
from pick_study import measure
from pulse import estimate
from reproduce import write_csv
from voice_audio import NAMES, predict


def nominal(duration,bpm):
    return dict(bpm=bpm, beats_ms=np.arange(0,duration,60000/bpm).tolist())


def assess(name,grid,reference):
    pred = grid['beats_ms']
    ref = reference['beats_ms']
    hits = matches(pred,ref,50)
    return dict(recording=name,reference_bpm=reference['bpm'],estimated_bpm=grid['bpm'],
                alternative=grid['alternative_bpm'],contrast=grid['contrast'],
                first_ms=pred[0] if pred else None,reference=len(ref),estimated=len(pred),
                hits=hits,f1=round(2*hits/(len(pred)+len(ref)),6))


def load_model(detector):
    with np.load(detector,allow_pickle=False) as z:
        model = dict(z)
    if tuple(model['names'])!=NAMES:
        raise ValueError('Unexpected detector')
    return model,dict(zip(NAMES,model['thresholds']))


def variants(pcm,rate,model,thresholds,grid,ref):
    events = predict(pcm,rate,model)
    for profile in PRESETS:
        for mode,g in [('base',None),('audio',grid),('nominal',ref)]:
            yield profile,mode,arrange(pcm,rate,events,thresholds,profile,grid=g)[0]


def evaluate(root,archive,detector,joint,output,listen=None):
    from groove_eval import recording

    grids = []
    drums = []
    model,thresholds = load_model(joint)
    for row in verify(root,True):
        if row['split']=='test':
            pcm,rate,notes = recording(root,row)
            ref = nominal(1000*len(pcm)/rate,float(row['bpm']))
            grid = estimate(pcm,rate)
            grids.append(assess(row['id'],grid,ref))
            for profile,mode,rows in variants(pcm,rate,model,thresholds,grid,ref):
                selected = [r for r in rows if r['selection']]
                hits = sum(matches([r['onset_ms'] for r in selected if r['family']==f],times,25)
                           for f,times in notes.items())
                drums.append(dict(track=row['id'],profile=profile,mode=mode,
                                  selected=len(selected),family_hits=hits))
    write_csv(output/'pulse_drums.csv',drums)
    charts,sounds = load_archive(archive)
    model,thresholds = load_model(detector)
    plans = {}
    results = []
    for name,chart in charts.items():
        sig = tuple((t,f) for t,f,_ in chart)
        if sig not in plans:
            pcm = render(chart,sounds,57*BAR)[BAR:]
            ref = nominal(1000*len(pcm)/RATE,140)
            grid = estimate(pcm,RATE)
            grids.append(assess(name,grid,ref))
            plans[sig] = {}
            for profile,mode,rows in variants(pcm,RATE,model,thresholds,grid,ref):
                plans[sig][profile,mode] = rows
                if listen and name=='5KN' and profile=='standard':
                    listen.mkdir(parents=True,exist_ok=True)
                    clip = preview(pcm,RATE,rows)[8*BAR:16*BAR]
                    sf.write(listen/(mode+'.wav'),clip,RATE,subtype='PCM_16')
        for (profile,mode),rows in plans[sig].items():
            m = measure(chart,rows)
            results.append(dict(chart=name,profile=profile,mode=mode,**m))
    write_csv(output/'pulse_grid.csv',grids)
    write_csv(output/'pulse_picks.csv',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('root','archive','detector','joint','output'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--listen',type=Path)
    args = cli.parse_args()
    evaluate(**vars(args))
