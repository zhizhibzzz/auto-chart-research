"""Factor timing changes and voice changes against fixed reference timestamps."""
import argparse
from pathlib import Path

from difficulty import PRESETS
from groove_data import verify
from groove_eval import recording
from listening import BAR,RATE,load_archive,render
from onsets import matches
from pick_audio import active_seconds,select
from pick_study import nearest,reference
from pulse import estimate
from pulse_study import load_model
from reproduce import write_csv
from voice_audio import predict
from voice_path import resolve


def plans(pcm,rate,model,thresholds):
    events = predict(pcm,rate,model)
    grid = estimate(pcm,rate)
    out = {}
    for profile,(density,gap) in PRESETS.items():
        budget = int(active_seconds(len(pcm),rate,())*density)
        for mode,g in [('base',None),('audio',grid)]:
            key = profile,mode
            variants = out[key] = {}
            for method in ('context','relative'):
                rows = select(events,thresholds,budget,method,spacing=gap,grid=g)
                anchors = {r['onset_ms']:r['family'] for r in rows if r['selection']}
                path = {r['onset_ms']:r['family'] for r in resolve(rows)}
                if anchors.keys()!=path.keys():
                    raise ValueError('Moved anchor')
                variants[method] = anchors
                variants['fixed' if method=='context' else 'separate'] = path
    return out


def mapped(ref,picks):
    times = sorted(ref)
    hits = {}
    for t,f in picks.items():
        u = nearest(times,t)
        if u is not None:
            if u in hits:
                raise ValueError('Repeated reference')
            hits[u] = f
    return hits


def compare(ref,before,after):
    old,new = mapped(ref,before),mapped(ref,after)
    common = old.keys() & new.keys()
    a = {t for t,f in old.items() if f in ref[t]}
    b = {t for t,f in new.items() if f in ref[t]}
    return dict(time_hits=len(new),family_hits=len(b),previous_hits=len(a),
                gained_times=len(new.keys()-old.keys()),lost_times=len(old.keys()-new.keys()),
                added_correct=len(b-old.keys()),removed_correct=len(a-new.keys()),
                corrected=len((b-a)&common),spoiled=len((a-b)&common))


def evaluate(root,archive,detector,joint,output):
    drums = []
    model,thresholds = load_model(joint)
    for row in verify(root,True):
        if row['split']!='test':
            continue
        pcm,rate,notes = recording(root,row)
        for (profile,mode),variants in plans(pcm,rate,model,thresholds).items():
            for method,picks in variants.items():
                hits = sum(matches([t for t,f in picks.items() if f==name],ts,25)
                           for name,ts in notes.items())
                drums.append(dict(track=row['id'],profile=profile,mode=mode,method=method,
                                  selected=len(picks),family_hits=hits))
    write_csv(output/'voice_path_drums.csv',drums)
    charts,sounds = load_archive(archive)
    model,thresholds = load_model(detector)
    cache,results = {},[]
    for name,chart in charts.items():
        sig = tuple((t,f) for t,f,_ in chart)
        if sig not in cache:
            pcm = render(chart,sounds,57*BAR)[BAR:]
            cache[sig] = plans(pcm,RATE,model,thresholds)
        ref = reference(chart)
        for (profile,mode),variants in cache[sig].items():
            for method,picks in variants.items():
                before = cache[sig][profile,'base']['context']
                results.append(dict(chart=name,profile=profile,mode=mode,method=method,
                                    selected=len(picks),**compare(ref,before,picks)))
    write_csv(output/'voice_path.csv',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('root','archive','detector','joint','output'):
        cli.add_argument(arg,type=Path)
    evaluate(**vars(cli.parse_args()))
