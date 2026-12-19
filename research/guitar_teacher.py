"""Acoustic guitar-onset supervision from isolated training stems only.

The guitar-only and backing-only unique reference sets are proxies from two
single-stem flux paths, not chart labels or ground-truth voice annotations.
"""
import argparse
from pathlib import Path

import numpy as np

from onsets import matches
from pulse import flux
from reproduce import write_csv
from sectoid import chart_times, songs
from sectoid_study import path_for, peaks
from target_frames import score, solve, stats
from voice_audio import features

METHODS = ('frame', 'displaced', 'teacher', 'muted_negative', 'flux')
INPUTS = ('full', 'no_guitar', 'no_backing')


def window_peaks(env, count):
    """Max flux in [10*i-15, 10*i+15] ms with flux times (j+1)*5 ms."""
    env = np.asarray(env, dtype=float)
    if env.ndim != 1:
        raise ValueError('Expected one flux track')
    if count < 0:
        raise ValueError('Expected nonnegative frame count')
    if not count:
        return np.zeros(0)
    if not len(env):
        return np.zeros(count)
    indices = 2*np.arange(count)[:, None]+np.arange(-4, 3)
    valid = (indices >= 0) & (indices < len(env))
    values = np.where(valid, env[np.clip(indices, 0, len(env)-1)], 0.)
    return values.max(axis=1)


def targets(env, count):
    peaks = window_peaks(env, count)
    if not len(peaks):
        return peaks
    return np.log1p(peaks/max(float(np.median(peaks)), 1e-8))


def train(path):
    teacher, negative = [], []
    for _, rate, guitar, backing, _ in songs(path, 'train'):
        x_full = features((guitar+backing)*.5, rate)
        x_backing = features(backing*.5, rate)
        if len(x_full) != len(x_backing):
            raise ValueError('Unaligned feature frames')
        y = targets(flux(guitar, rate), len(x_full))
        teacher.append(stats(x_full, y))
        negative.append(stats(x_full, y))
        negative.append(stats(x_backing, np.zeros(len(y))))
        del x_full, x_backing
    return {'teacher': solve(teacher), 'muted_negative': solve(negative)}


def paths_for(pcm, rate, models):
    duration = len(pcm)*1000/rate
    budget = int(len(pcm)*3/rate)
    env = flux(pcm, rate)
    idx = peaks(env, duration)
    sparse = (idx+1)*5
    result = {'flux': path_for(sparse, env[idx], budget)}
    for name, values in score(pcm, rate, models).items():
        frames = np.arange(len(values))*10
        result[name] = path_for(frames, values, budget)
    return result


def unique_points(own, other, gap=50):
    own = np.asarray(own, dtype=float)
    other = np.asarray(other, dtype=float)
    if not len(own):
        return own
    if not len(other):
        return own.copy()
    order = np.sort(other)
    right = np.searchsorted(order, own)
    nearest = np.full(len(own), np.inf)
    left = right-1
    mask = left >= 0
    nearest[mask] = np.minimum(nearest[mask], own[mask]-order[left[mask]])
    mask = right < len(order)
    nearest[mask] = np.minimum(nearest[mask], order[right[mask]]-own[mask])
    return own[nearest > gap]


def references(guitar_path, backing_path, gap=50):
    return (unique_points(guitar_path, backing_path, gap),
            unique_points(backing_path, guitar_path, gap))


def validate(title, rate, guitar, backing, raw, models):
    """Predict every input before reading or scoring the chart."""
    inputs = {'full': (guitar+backing)/2, 'no_guitar': backing/2,
              'no_backing': guitar/2}
    paths = {name: paths_for(pcm, rate, models) for name, pcm in inputs.items()}
    guitar_unique, backing_unique = references(
        paths['no_backing']['flux'], paths['no_guitar']['flux'], 50)

    duration = len(guitar)*1000/rate
    chart = chart_times(raw, duration)
    base = max(chart)
    top = chart[base]
    rows, points = [], []
    for method in METHODS:
        full_picks = paths['full'][method]
        for name in INPUTS:
            picks = paths[name][method]
            rows.append(dict(
                song=title, split='validation', base=base, method=method, input=name,
                selected=len(picks),
                guitar_unique=len(guitar_unique),
                guitar_hits25=matches(picks, guitar_unique, 25),
                backing_unique=len(backing_unique),
                backing_hits25=matches(picks, backing_unique, 25),
                hits25=matches(picks, top, 25), hits50=matches(picks, top, 50),
                retained25=matches(picks, full_picks, 25)))
            for order, t in enumerate(picks):
                points.append(dict(song=title, split='validation', method=method,
                                   input=name, order=order, time_ms=int(t)))
    return rows, points


def run(archive, weights, output):
    if output.exists():
        raise FileExistsError(output)
    with np.load(weights, allow_pickle=False) as data:
        controls = {name: tuple(data[name]) for name in ('frame', 'displaced')}
    trained = train(archive)
    models = {**controls, **trained}
    validation = list(songs(archive, 'validation'))
    if len(validation) != 1 or validation[0][0] != 'Metal madness':
        raise ValueError('Unexpected validation split')
    title, rate, guitar, backing, raw = validation[0]
    rows, points = validate(title, rate, guitar, backing, raw, models)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output/'weights.npz',
             **{name: np.stack(value) for name, value in trained.items()})
    write_csv(output/'scores.csv', rows)
    write_csv(output/'paths.csv', points)
    return rows, points


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sectoid', type=Path)
    cli.add_argument('weights', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output directory')
    rows, points = run(args.sectoid, args.weights, args.output)
    print(len(rows), 'rows', len(points), 'points')
