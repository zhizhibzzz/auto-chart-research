"""One-voice difficulty presets with optional recovery after a dense passage."""
import argparse
import json
import math
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from pick_audio import active_seconds, preview, save, select
from voice_audio import NAMES, predict

PRESETS = {'light': (2,180), 'standard': (3,100), 'dense': (5,60)}


def recoveries(pcm, rate, rows, density):
    """Use only PCM and the original candidate table, never song position or chart labels."""
    valid = [r for r in rows if r['evidence']!='rest']
    times = [r['onset_ms'] for r in valid]
    picks = [r['onset_ms'] for r in valid if r['selection']]
    power = np.r_[0.,np.cumsum(np.mean(pcm.astype(float)**2,axis=1))]
    duration = int(len(pcm)*1000/rate)
    def energy(a,b):
        lo,hi = a*rate//1000,b*rate//1000
        return (power[hi]-power[lo])/max(1,hi-lo)
    def count(a,b):
        return bisect_left(picks,b)-bisect_left(picks,a)
    result = []
    for t in range(3000,duration-1999,250):
        window = valid[bisect_left(times,t):bisect_left(times,t+2000)]
        counts = Counter(r['family'] for r in window)
        if not counts:
            continue
        name,n = counts.most_common(1)[0]
        if n < 6 or n/len(window)<.60:
            continue
        if result and t<=result[-1]['end_ms'] and name==result[-1]['family']:
            if energy(t,t+2000)<=result[-1]['prior_power']*.80:
                result[-1]['end_ms'] = t+2000
                continue
        before = energy(t-3000,t)
        after = energy(t,t+2000)
        load = count(t-3000,t)
        if (before>1e-10 and after<=.67*before and load>=3*density
                and count(t,t+2000)>=3 and (not result or t>=result[-1]['end_ms'])):
            result.append(dict(start_ms=t,end_ms=t+2000,family=name,prior_power=float(before),
                               change_db=round(10*math.log10(max(after/before,1e-10)),2),
                               prior_count=load,share=round(n/len(window),4)))
    return result


def align_recoveries(spans, sections):
    """Only extend an existing proposal back to a nearby quieter section."""
    result = []
    for span in spans:
        at = span['start_ms']
        candidates = [b for a,b in zip(sections,sections[1:])
                      if 0 <= at-b['start_ms'] <= 2000 and at < b['end_ms']
                      and b['level_db'] <= a['level_db']-1.5
                      and (not result or b['start_ms'] >= result[-1]['end_ms'])]
        aligned = candidates[-1]['start_ms'] if candidates else at
        result.append(dict(span,proposed_ms=at,start_ms=aligned))
    return result


def thin(rows, spans):
    """Keep the first existing selection per recovery, then leave at least two seconds."""
    out = []
    last = None
    kept = {}
    for source in rows:
        r = source.copy()
        at = r['onset_ms']
        if r['selection']:
            for span in spans:
                start = span['start_ms']
                if start<=at<span['end_ms']:
                    if start in kept and at-kept[start]<2000:
                        r.update(selection=0,evidence='recovery',continuation=0)
                    else:
                        kept[start]=at
                    break
        if r['selection']:
            cont = last is not None and at-last['onset_ms']<=500 and last['family']==r['family']
            r.update(continuation=int(cont),evidence='continuation' if cont else 'selected')
            last = r
        out.append(r)
    return out


def arrange(pcm,rate,events,thresholds,profile,rests=(),density=None,spacing=None,grid=None,
            timing='context'):
    base_rate,base_gap = PRESETS[profile]
    density = base_rate if density is None else density
    spacing = base_gap if spacing is None else spacing
    if not math.isfinite(density) or density<=0 or spacing<60:
        raise ValueError('Expected positive density and spacing >= 60 ms')
    if any(not 0<=a<b for a,b in rests):
        raise ValueError('Invalid rest')
    budget = int(active_seconds(len(pcm),rate,rests)*density)
    rows = select(events,thresholds,budget,mode=timing,rests=rests,spacing=spacing,grid=grid)
    spans = recoveries(pcm,rate,rows,density)
    return rows,thin(rows,spans),spans


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('audio','model','output'):
        cli.add_argument(name,type=Path)
    cli.add_argument('--profile',choices=PRESETS,default='standard')
    cli.add_argument('--density',type=float)
    cli.add_argument('--spacing',type=int)
    cli.add_argument('--rest',nargs=2,type=int,action='append',default=[])
    cli.add_argument('--recovery',action='store_true')
    cli.add_argument('--pulse',action='store_true',help='Favor attacks near estimated beats')
    cli.add_argument('--timing',choices=('context','relative','local','mean'),default='context',
                     help='Continuity reward: fixed, off, density-adjusted, or mean adjusted reward')
    cli.add_argument('--align',action='store_true',help='Align recovery proposals to quieter section starts')
    cli.add_argument('--preview',type=Path)
    args = cli.parse_args()
    report = args.output.with_suffix('.json')
    paths = [p.resolve() for p in (args.audio,args.model,args.output,report,args.preview) if p]
    if len(set(paths))!=len(paths) or args.output.suffix.lower()!='.csv':
        cli.error('Use a separate CSV output and distinct paths')
    if args.preview and args.preview.suffix.lower()!='.wav':
        cli.error('Expected WAV preview')
    pcm,rate = sf.read(args.audio,always_2d=True)
    with np.load(args.model,allow_pickle=False) as model:
        if tuple(model['names'])!=NAMES or not np.all(model['thresholds']>0):
            raise ValueError('Unexpected detector')
        events = predict(pcm,rate,model)
        thresholds = dict(zip(NAMES,model['thresholds']))
    grid = None
    if args.pulse:
        from pulse import estimate
        grid = estimate(pcm,rate)
    base,reduced,spans = arrange(pcm,rate,events,thresholds,args.profile,args.rest,args.density,
                                 args.spacing,grid,args.timing)
    parts = []
    if args.align:
        from structure import sections
        parts = sections(pcm,rate)
        spans = align_recoveries(spans,parts)
        reduced = thin(base,spans)
    selected = reduced if args.recovery else base
    save(args.output,selected)
    config = dict(profile=args.profile,density=args.density or PRESETS[args.profile][0],
                  spacing_ms=args.spacing or PRESETS[args.profile][1],rests=args.rest,
                  applied=args.recovery,proposals=spans,initial=sum(r['selection'] for r in base),
                  final=sum(r['selection'] for r in selected))
    if args.align:
        config['sections'] = parts
    if args.pulse:
        config['pulse'] = grid
    if args.timing!='context':
        config['timing'] = args.timing
    report.write_text(json.dumps(config,indent=2),encoding='utf8')
    if args.preview:
        args.preview.parent.mkdir(parents=True,exist_ok=True)
        sf.write(args.preview,preview(pcm,rate,selected),rate,subtype='PCM_16')
    print({**config,'pulse':grid['bpm']} if args.pulse else config)
