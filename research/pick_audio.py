"""Offline one-voice selection from PCM and a target rate. No chart input."""
import argparse
import csv
import math
from bisect import bisect_right, bisect_left
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_audio import NAMES, predict
from voice_runs import annotate

COLUMNS = ('onset_ms','family','selection','stream_id','run_length','score',
           'strength','continuation','alternatives','evidence')


def local_bonus(times):
    """Count onset clusters within one second either side of each eligible attack."""
    clusters = []
    for t in times:
        if not clusters or t-clusters[-1]>25:
            clusters.append(t)
    def count(t):
        return bisect_right(clusters,t+1000)-bisect_left(clusters,t-1000)
    return [.15*8/max(8,count(t)) for t in times]


def choose(times, families, scores, budget, bonus, spacing=60):
    """Exact maximum-cardinality then maximum-score path with a configurable minimum spacing."""
    if not isinstance(spacing, int) or spacing <= 0:
        raise ValueError("Expected positive integer spacing")
    n = len(times)
    # A vector rewards the destination of each eligible continuation.
    bonus = np.asarray(bonus,dtype=float)
    if bonus.shape not in ((),(n,)) or not np.isfinite(bonus).all() or (bonus<0).any():
        raise ValueError('Expected a nonnegative scalar or one finite bonus per event')
    if len(scores) != n or len(families) != n or budget < 0:
        raise ValueError('Invalid selection arguments')
    if any(a > b for a,b in zip(times,times[1:])):
        raise ValueError('Events must be sorted')
    if not n or not budget:
        return []
    limit = min(n, budget, 1+(times[-1]-times[0])//spacing)
    t = np.asarray(times)
    valid = np.searchsorted(t, t-spacing, side='right')-1
    indices = np.arange(n)
    # All eligible predecessors compete via a prefix maximum. Only nearby
    # same-family predecessors can improve on it by earning a bonus.
    nearby = []
    if bonus.any():
        for i, at in enumerate(times):
            nearby.append([j for j in range(bisect_left(times,at-500),valid[i]+1)
                           if families[j]==families[i] and families[i]!='unknown'])
    links = np.full((limit, n), -1, dtype=np.int32)
    base = np.asarray(scores,dtype=float)
    previous = base
    last = 0
    if any(nearby):
        neighbors = np.full((max(map(len,nearby)),n),-1,dtype=np.int32)
        for i, js in enumerate(nearby):
            neighbors[:len(js),i] = js
    else:
        neighbors = ()
    for k in range(1,limit):
        best = np.maximum.accumulate(previous)
        arg = np.maximum.accumulate(np.where(previous == best, indices, -1))
        prev = np.where(valid>=0, arg[valid], -1)
        value = np.where(valid>=0, best[valid], -np.inf)
        for js in neighbors:
            alt = previous[js]+bonus
            take = (js>=0) & (alt>value)
            value[take] = alt[take]
            prev[take] = js[take]
        if not np.isfinite(value).any():
            break
        links[k] = prev
        previous = value+base
        last = k
    j = int(np.argmax(previous))
    result = []
    for k in range(last,-1,-1):
        result.append(j)
        j = int(links[k,j])
    return result[::-1]


def select(events, thresholds, budget, mode='context', rests=(), spacing=60, grid=None):
    if mode not in ('raw','relative','context','local','mean'):
        raise ValueError(mode)
    rows = annotate(events)
    times = [r['time_ms'] for r in rows]
    names = [r['family'] for r in rows]
    strengths = [math.log1p(r['score']/thresholds[r['family']]) for r in rows]
    scores = [r['score'] for r in rows] if mode == 'raw' else strengths
    if grid and grid['beats_ms']:
        from pulse import accents
        scores = np.asarray(scores) + accents(times,grid)
    blocked = {i for i,t in enumerate(times) if any(a<=t<b for a,b in rests)}
    allowed = [i for i in range(len(rows)) if i not in blocked]
    eligible = [times[i] for i in allowed]
    bonus = .15 if mode=='context' else 0
    if mode in ('local','mean'):
        bonus = local_bonus(eligible)
        if mode=='mean' and bonus:
            bonus = math.fsum(bonus)/len(bonus)
    path = choose(eligible, [names[i] for i in allowed],
                  [scores[i] for i in allowed], budget, bonus, spacing)
    selected = {allowed[i] for i in path}
    last = None
    output = []
    for i,r in enumerate(rows):
        t = times[i]
        near = range(bisect_left(times,t-25),bisect_right(times,t+25))
        alternatives = ' '.join(f'{names[j]}@{times[j]}' for j in near if j!=i)
        same = last is not None and t-times[last]<=500 and names[i]==names[last] and names[i]!='unknown'
        if i in blocked:
            reason = 'rest'
        elif i in selected:
            reason = 'continuation' if same and mode in ('context','local','mean') else 'selected'
            last = i
        else:
            reason = 'spacing' if any(j in selected for j in range(
                bisect_right(times,t-spacing),bisect_left(times,t+spacing))) else 'budget'
        output.append(dict(onset_ms=t, family=names[i], selection=int(i in selected),
                           stream_id=r['run_id'], run_length=r['length'], score=r['score'],
                           strength=round(strengths[i],6), continuation=int(i in selected and same),
                           alternatives=alternatives, evidence=reason))
    return output


def active_seconds(frames, rate, rests):
    duration = frames/rate
    end = excluded = 0.
    for a,b in sorted(rests):
        start = max(a/1000,end)
        stop = min(b/1000,duration)
        excluded += max(0.,stop-start)
        end = max(end,stop)
    return max(0.,duration-excluded)


def analyze(pcm, rate, model, density, mode, rests=()):
    if not math.isfinite(density) or density < 0:
        raise ValueError('Expected finite nonnegative target rate')
    if tuple(model['names']) != NAMES or not np.all(model['thresholds']>0):
        raise ValueError('Unexpected detector')
    if any(not 0 <= a < b for a,b in rests):
        raise ValueError('Rest bounds must be increasing nonnegative milliseconds')
    events = predict(pcm,rate,model)
    return select(events,dict(zip(NAMES,model['thresholds'])),int(active_seconds(len(pcm),rate,rests)*density),mode,rests)


def preview(pcm, rate, rows):
    """Monitor the timing with a short click. No stems are reconstructed."""
    out = pcm.astype(float, copy=True)
    level = np.sqrt(np.mean(out**2))
    t = np.arange(round(.035*rate))/rate
    click = np.sin(2*np.pi*1500*t)*np.exp(-110*t)*min(.25,2*level)
    for r in rows:
        if r['selection']:
            at = round(r['onset_ms']*rate/1000)
            part = out[at:at+len(click)]
            part += click[:len(part),None]
    return out/max(1., np.max(np.abs(out))/.96)


def save(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('audio',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--density',type=float,default=3.)
    cli.add_argument('--mode',choices=('raw','relative','context'),default='context')
    cli.add_argument('--preview',type=Path,help='Write a WAV with timing clicks')
    cli.add_argument('--rest',nargs=2,type=int,action='append',default=[],
                     metavar=('START_MS','END_MS'),help='Force a silent selection interval')
    args = cli.parse_args()
    paths = [p.resolve() for p in (args.audio,args.model,args.output,args.preview) if p]
    if len(set(paths)) != len(paths):
        cli.error('Use distinct input and output paths')
    if args.preview and args.preview.suffix.lower() != '.wav':
        cli.error('Preview requires a WAV output')
    pcm,rate = sf.read(args.audio,always_2d=True)
    with np.load(args.model,allow_pickle=False) as model:
        rows = analyze(pcm,rate,model,args.density,args.mode,args.rest)
    save(args.output,rows)
    if args.preview:
        args.preview.parent.mkdir(parents=True,exist_ok=True)
        sf.write(args.preview,preview(pcm,rate,rows),rate,subtype='PCM_16')
    print(sum(r['selection'] for r in rows),'selected from',len(rows))
