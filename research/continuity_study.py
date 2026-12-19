"""Compare fixed, disabled, local and matched-mean continuity on identical detections."""
import argparse
from pathlib import Path

from difficulty import PRESETS
from groove_data import verify
from groove_eval import recording
from listening import BAR,RATE,load_archive,render
from onsets import matches
from pick_audio import local_bonus,select
from pick_study import reference
from pulse import estimate
from pulse_study import load_model
from reproduce import write_csv
from voice_audio import predict
from voice_path_study import compare


def plans(pcm,rate,model,thresholds):
    events = sorted(predict(pcm,rate,model))
    grid = estimate(pcm,rate)
    weights = local_bonus([t for t,_,_ in events])
    out = {}
    for profile,(density,gap) in PRESETS.items():
        for mode,g in [('base',None),('audio',grid)]:
            for method in ('context','relative','mean','local'):
                rows = select(events,thresholds,int(len(pcm)/rate*density),method,spacing=gap,grid=g)
                picks = {r['onset_ms']:r['family'] for r in rows if r['selection']}
                if any(b-a<gap for a,b in zip(picks,list(picks)[1:])):
                    raise ValueError('Invalid spacing')
                out[profile,mode,method] = picks
    return out,round(sum(weights)/len(weights),6) if weights else 0


def evaluate(root,archive,detector,joint,output):
    results = []
    model,thresholds = load_model(joint)
    for row in verify(root,True):
        if row['split']!='test':
            continue
        pcm,rate,notes = recording(root,row)
        variants,avg = plans(pcm,rate,model,thresholds)
        for (profile,mode,method),picks in variants.items():
            hits = sum(matches([t for t,f in picks.items() if f==name],ts,25)
                       for name,ts in notes.items())
            results.append(dict(track=row['id'],profile=profile,mode=mode,method=method,
                                mean_bonus=avg,selected=len(picks),family_hits=hits))
    write_csv(output/'continuity_drums.csv',results)
    charts,sounds = load_archive(archive)
    model,thresholds = load_model(detector)
    cache,results = {},[]
    for name,chart in charts.items():
        sig = tuple((t,f) for t,f,_ in chart)
        if sig not in cache:
            cache[sig] = plans(render(chart,sounds,57*BAR)[BAR:],RATE,model,thresholds)
        variants,avg = cache[sig]
        ref = reference(chart)
        for (profile,mode,method),picks in variants.items():
            before = variants[profile,mode,'context']
            results.append(dict(chart=name,profile=profile,mode=mode,method=method,
                                mean_bonus=avg,selected=len(picks),**compare(ref,before,picks)))
    write_csv(output/'continuity.csv',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('root','archive','detector','joint','output'):
        cli.add_argument(arg,type=Path)
    evaluate(**vars(cli.parse_args()))
