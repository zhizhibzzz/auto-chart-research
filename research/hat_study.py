"""Open hi-hat adaptation with drummer-disjoint calibration and unchanged other heads."""
import argparse
from pathlib import Path

import numpy as np

from groove_data import EXTRA_TEST, verify
from groove_eval import recording, train_pair
from listening import BAR, RATE, load_archive, render
from onsets import matches
from reproduce import write_csv
from voice_audio import NAMES, features, peaks
from voice_study import family, synthetic

OH = NAMES.index('oh')


def negative_mask(y):
    """Emphasize closed hats, protecting adjacent and simultaneous open attacks."""
    def nearby(name, radius):
        active = y[:, NAMES.index(name)] > 0
        if not len(active):
            return active
        padded = np.pad(active, radius)
        return np.lib.stride_tricks.sliding_window_view(padded, 2*radius+1).any(axis=1)
    return nearby('ch', 1) & ~nearby('oh', 2)


def stats(x, y, closed_weight=0):
    # Soft shoulders tolerate alignment differences of one frame.
    label = np.convolve(y[:, OH], [.5, 1., .5], 'same').clip(0, 1)
    design = np.column_stack((x, np.ones(len(x))))
    weight = 1 + 5*label + closed_weight*negative_mask(y)
    return (design.T * weight) @ np.column_stack((design, label))


def solve(matrix):
    penalty = 100*np.eye(len(matrix))
    penalty[-1, -1] = 0
    return np.linalg.solve(matrix[:, :-1]+penalty, matrix[:, -1])


def calibrate(held, beta=1.):
    # One threshold across all out-of-fold predictions, never match across clips.
    def quality(threshold):
        h = p = n = 0
        for scores, times in held:
            pred = peaks(scores, threshold)*10
            h += matches(pred, times, 25)
            n += len(times)
            p += len(pred)
        return (1+beta**2)*h/max(1, beta**2*n+p)
    return max(np.arange(1, 101)/100, key=quality)


def fit(root, rows, sounds, original, closed_weight=0):
    training = [r for r in rows if r['split'] == 'train']
    pairs = [(r['drummer'], *train_pair(root, r)) for r in training]
    synth = sum(stats(*synthetic(sounds, seed), closed_weight=closed_weight) for seed in (11, 12, 13, 14))
    by_player = {}
    for player, x, y in pairs:
        by_player[player] = by_player.get(player, 0) + stats(x, y, closed_weight)
    held = []
    for player in sorted(by_player):
        model = solve(synth + sum(v for k, v in by_player.items() if k != player))
        for owner, x, y in pairs:
            if owner == player:
                held.append((x@model[:-1]+model[-1], np.flatnonzero(y[:, OH])*10))
    coef = solve(synth + sum(by_player.values()))
    updated = {k: v.copy() for k, v in original.items()}
    updated['weights'][:, OH] = coef[:-1]
    updated['bias'][OH] = coef[-1] + updated['center']@coef[:-1]
    updated['thresholds'][OH] = calibrate(held)
    cautious = {k: v.copy() for k, v in updated.items()}
    cautious['thresholds'][OH] = calibrate(held, .5)
    return updated, cautious


def score(track, group, pcm, rate, ref, original, adapted, cautious):
    x = features(pcm, rate)
    for method, model in [('joint', original), ('adapted', adapted), ('cautious', cautious)]:
        scores = (x-model['center'])@model['weights'][:, OH]+model['bias'][OH]
        th = model['thresholds'][OH]
        pred = peaks(scores, th)*10
        for tol in (25, 50):
            h = matches(pred, ref, tol)
            yield dict(track=track, group=group, method=method, threshold=round(th, 4),
                       tolerance_ms=tol, reference=len(ref), predicted=len(pred), hits=h,
                       false_positive=len(pred)-h)


def evaluate(root, archive, source, output, closed_weight=0):
    if source.resolve() == output.resolve():
        raise ValueError('Keep baseline model intact')
    rows = verify(root, extra=True)
    charts, sounds = load_archive(archive)
    with np.load(source, allow_pickle=False) as z:
        original = dict(z)
    if tuple(original['names']) != NAMES:
        raise ValueError('Incompatible model')
    adapted, cautious = fit(root, rows, sounds, original, closed_weight)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **adapted)
    np.savez(output.with_name(output.stem+"-cautious.npz"), **cautious)
    results = []
    for row in rows:
        if row['split'] == 'test':
            pcm, rate, ref = recording(root, row)
            group = 'extra' if row['id'] in EXTRA_TEST else 'previous'
            results.extend(score(row['id'], group, pcm, rate, ref['oh'], original, adapted, cautious))
    chart = charts['7KA']
    ref = sorted({(t-BAR)*1000/RATE for t, f, _ in chart if family(f) == 'oh'})
    results.extend(score('FirstTime7KA', 'original', render(chart, sounds, 57*BAR)[BAR:],
                         RATE, ref, original, adapted, cautious))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'archive', 'joint', 'adapted', 'results'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--closed-weight', type=float, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.closed_weight) or args.closed_weight < 0:
        parser.error('Expected a finite nonnegative weight')
    write_csv(args.results, evaluate(args.root, args.archive, args.joint, args.adapted, args.closed_weight))
