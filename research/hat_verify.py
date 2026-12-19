"""Second-stage open-hat check on audio only. No closed-hat veto."""
import argparse
from pathlib import Path

import numpy as np

from groove_data import EXTRA_TEST, verify
from groove_eval import recording, train_pair
from hat_study import OH, solve, stats
from listening import BAR, RATE, load_archive, render
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, features, hat_patch, hat_vote, peaks
from voice_study import family, synthetic


def bank(x, y):
    # Simultaneous open and closed events remain positive examples.
    at = np.flatnonzero(y.any(axis=1))
    return hat_patch(x, at), y[at, OH]


def candidates(x, model):
    scores = (x-model['center']) @ model['weights'][:, OH]+model['bias'][OH]
    return peaks(scores, model['thresholds'][OH])


def pool(parts):
    return dict(hat_bank=np.vstack([a for a, _ in parts]),
                hat_labels=np.concatenate([b for _, b in parts]))


def fit(root, records, sounds, source):
    synthetic_pairs = [synthetic(sounds, seed) for seed in (11,12,13,14)]
    examples = [bank(x,y) for x,y in synthetic_pairs]
    pairs = [(r['drummer'], *train_pair(root,r)) for r in records if r['split']=='train']
    indexed = [(owner, bank(x,y)) for owner,x,y in pairs]
    synth = sum(stats(x,y) for x,y in synthetic_pairs)
    matrices = [(owner, stats(x,y)) for owner,x,y in pairs]
    held = []
    for player in sorted({p for p,_ in indexed}):
        fold = pool(examples+[part for p,part in indexed if p != player])
        coef = solve(synth + sum(m for p,m in matrices if p != player))
        for owner,x,y in pairs:
            if owner != player:
                continue
            at = peaks(x@coef[:-1]+coef[-1], source['thresholds'][OH])
            held.append((at*10, hat_vote(x,at,fold), np.flatnonzero(y[:,OH])*10))
    def quality(k):
        hits = predicted = total = 0
        for times, votes, ref in held:
            chosen = times[votes >= k/11]
            hits += matches(chosen, ref, 25)
            predicted += len(chosen)
            total += len(ref)
        return 2*hits/(predicted+total)
    k = max(range(12), key=quality)
    print('Calibration F1 by minimum votes:', [round(quality(j),4) for j in range(12)], 'chosen', k)
    return dict(source, **pool(examples+[part for _,part in indexed]), hat_min=k/11)


def measure(track, group, audio, rate, ref, closed, model):
    x = features(audio, rate)
    at = candidates(x, model)
    votes = hat_vote(x, at, model)
    for method, keep in [('cautious', votes >= 0), ('majority', votes >= 6/11), ('verified', votes >= model['hat_min'])]:
        pred = at[keep]*10
        for tol in (25, 50):
            hits = matches(pred, ref, tol)
            near = sum(any(abs(t-u) <= tol for u in closed) for t in pred)
            yield dict(track=track, group=group, method=method, tolerance_ms=tol,
                       reference=len(ref), predicted=len(pred), hits=hits,
                       false_positive=len(pred)-hits, near_closed=near)


def evaluate(root, archive, base, dest):
    if base.resolve() == dest.resolve():
        raise ValueError('Keep the previous model')
    with np.load(base, allow_pickle=False) as f:
        source = dict(f)
    if tuple(source['names']) != NAMES or 'hat_bank' in source:
        raise ValueError('Expected a seven-class first stage')
    rows = verify(root, True)
    charts, sounds = load_archive(archive)
    model = fit(root, rows, sounds, source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **model)
    results = []
    for r in rows:
        if r['split'] != 'test':
            continue
        audio, rate, ref = recording(root, r)
        group = 'extra' if r['id'] in EXTRA_TEST else 'previous'
        results.extend(measure(r['id'], group, audio, rate, ref['oh'], ref['ch'], model))
    chart = charts['7KA']
    refs = [sorted({(t-BAR)*1000/RATE for t,f,_ in chart if family(f)==n})
            for n in ('oh','ch')]
    results.extend(measure('FirstTime7KA','original',render(chart,sounds,57*BAR)[BAR:],
                           RATE, *refs, model))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','archive','base','dest','csv'):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    write_csv(args.csv, evaluate(args.root,args.archive,args.base,args.dest))
