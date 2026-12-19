"""Post-hoc audition. Reference samples are used only after audio-only picks are locked."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from listening import BAR, RATE, load_archive, render
from pick_audio import analyze
from reproduce import write_csv
from rerank import load_weights, rerank
from voice_study import family


def audition(archive, detector, out, dynamic=False):
    charts, sounds = load_archive(archive)
    chart = charts['7KN']
    full = render(chart,sounds,57*BAR)[BAR:]
    with np.load(detector,allow_pickle=False) as model:
        rows = analyze(full,RATE,model,3,'context')
    weights = load_weights()
    start, stop = 24*BAR, 32*BAR
    clips = {'mix':full[start:stop]}
    log = []
    matched = {}
    if dynamic:
        from focus import policies
        all_choices = policies(rows)
        modes = ('original','dynamic')
    else:
        modes = ('original','tonal')
        all_choices = {mode:rerank(rows,weights,mode) for mode in modes}
    for mode in modes:
        choices = all_choices[mode]
        matched[mode] = {}
        for r in choices:
            frame = round(r['onset_ms']*RATE/1000)
            if not start <= frame < stop:
                continue
            candidates = [(t-BAR,f) for t,f,_ in chart if family(f)==r['family']
                          and abs(t-BAR-frame)<=RATE*.025]
            name = ''
            if candidates:
                t,name = min(candidates,key=lambda pair:(abs(pair[0]-frame),pair[1]))
                matched[mode][frame] = (t,name,1)
            log.append(dict(mode=mode,clip_ms=round((frame-start)*1000/RATE,2),
                            sample=name,**r))
    shared = set(matched['original']) & set(matched[modes[1]])
    for row in log:
        row['audible'] = int(round(row['onset_ms']*RATE/1000) in shared)
    for mode, events in matched.items():
        stem = render(sorted(events[t] for t in shared),sounds,stop)[start:]
        clips[mode] = clips['mix']+stem
        clips[mode+'-solo'] = stem
    out.mkdir(parents=True,exist_ok=True)
    gain = .93/max(np.max(np.abs(x)) for x in clips.values())
    for key,pcm in clips.items():
        sf.write(out/(key+'.wav'),pcm*gain,RATE,subtype='PCM_16')
    write_csv(out/'choices.csv',log)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('archive','detector','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--dynamic',action='store_true')
    args = cli.parse_args()
    audition(args.archive,args.detector,args.out,args.dynamic)
