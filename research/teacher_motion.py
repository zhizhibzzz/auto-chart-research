"""Audio-only displacement check for frame, displaced, teacher and muted_negative.

Only the saved paths and audio are used; chart labels are never read.
The guitar/backing unique references come from the two single-stem flux paths.
"""
import argparse
import csv
from bisect import bisect_left
from pathlib import Path

import numpy as np

from guitar_teacher import references
from pulse import flux
from reproduce import write_csv
from sectoid import songs
from sectoid_study import path_for, peaks
from stem_motion import LAGS, SOURCES, load_weights, measure, shifted_mix
from target_frames import score

METHODS = ('frame', 'displaced', 'teacher', 'muted_negative')
GROUPS = ('all', 'guitar_unique', 'backing_unique', 'other')
GROUP_TOLERANCE_MS = 25


def load_named_weights(path, names):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(names):
            raise ValueError('Unexpected weights')
        models = {}
        for name in names:
            value = data[name]
            if value.ndim != 2 or value.shape[0] != 2:
                raise ValueError('Unexpected weights')
            models[name] = (value[0], value[1])
    return models


def frame_paths(pcm, rate, models):
    """Whole-song 10 ms frame paths with the original budget and spacing."""
    budget = int(len(pcm)*3/rate)
    scores = score(pcm, rate, models)
    if set(scores) != set(models):
        raise ValueError('Unexpected model set')
    return {name: path_for(np.arange(len(values))*10, values, budget)
            for name, values in scores.items()}


def flux_path(pcm, rate):
    duration = len(pcm)*1000/rate
    budget = int(len(pcm)*3/rate)
    env = flux(pcm, rate)
    idx = peaks(env, duration)
    sparse = (idx+1)*5
    return path_for(sparse, env[idx], budget)


def load_saved_paths(path, song):
    """Read saved path times for one song from guitar-teacher/paths.csv."""
    grouped = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'song', 'split', 'method', 'input', 'order', 'time_ms'} <= set(reader.fieldnames or ()):
            raise ValueError('Unexpected saved paths columns')
        for row in reader:
            if row['song'] != song:
                continue
            key = (row['method'], row['input'])
            grouped.setdefault(key, []).append(
                (int(row['order']), int(row['time_ms'])))
    result = {}
    for key, values in grouped.items():
        values.sort()
        if [order for order, _ in values] != list(range(len(values))):
            raise ValueError(f'Unexpected saved path order: {key}')
        result[key] = [time for _, time in values]
    return result


def verify_full_paths(original, saved):
    for method in METHODS:
        expected = saved.get((method, 'full'))
        if expected is None:
            raise ValueError(f'Missing saved path: {method} full')
        if original[method] != expected:
            raise ValueError(f'Baseline path mismatch: {method} full')


def _hit(ordered, anchor, tolerance_ms):
    i = bisect_left(ordered, anchor)
    return any(0 <= j < len(ordered) and
               abs(ordered[j] - anchor) <= tolerance_ms for j in (i-1, i))


def classify_anchors(original, duration_ms, guitar_unique, backing_unique,
                     tolerance_ms=GROUP_TOLERANCE_MS):
    """Partition original measure anchors by +/-25 ms unique-reference hits."""
    guitar = sorted(float(t) for t in guitar_unique)
    backing = sorted(float(t) for t in backing_unique)
    anchors = [t for t in original if 1000 <= t < duration_ms - 1000]
    groups = {name: [] for name in GROUPS}
    groups['all'] = anchors
    for t in anchors:
        hit_guitar = _hit(guitar, t, tolerance_ms)
        hit_backing = _hit(backing, t, tolerance_ms)
        assert not (hit_guitar and hit_backing), f'Ambiguous anchor: {t}'
        if hit_guitar:
            groups['guitar_unique'].append(t)
        elif hit_backing:
            groups['backing_unique'].append(t)
        else:
            groups['other'].append(t)
    parts = ('guitar_unique', 'backing_unique', 'other')
    assert sum(len(groups[name]) for name in parts) == len(groups['all'])
    assert sorted(t for name in parts for t in groups[name]) == sorted(anchors)
    return groups


def measure_groups(original, changed, lag_ms, duration_ms, guitar_unique,
                   backing_unique, tolerance_ms=GROUP_TOLERANCE_MS):
    """Run the original measure on each anchor group; assert additivity."""
    groups = classify_anchors(original, duration_ms, guitar_unique,
                              backing_unique, tolerance_ms)
    result = {'all': measure(original, changed, lag_ms, duration_ms)}
    for name in GROUPS[1:]:
        result[name] = measure(groups[name], changed, lag_ms, duration_ms)
    for field in ('anchors', 'stationary', 'moved', 'neither', 'both'):
        assert sum(result[name][field] for name in GROUPS[1:]) == result['all'][field]
    return result


def run(archive, controls_weights, teacher_dir, output):
    if output.exists() or output.suffix.lower() != '.csv':
        raise FileExistsError(output)
    teacher_dir = Path(teacher_dir)
    models = load_weights(controls_weights)
    models.update(load_named_weights(
        teacher_dir/'weights.npz', ('teacher', 'muted_negative')))
    if set(models) != set(METHODS):
        raise ValueError('Unexpected model set')
    saved = load_saved_paths(teacher_dir/'paths.csv', 'Metal madness')
    validation = list(songs(archive, 'validation'))
    if len(validation) != 1 or validation[0][0] != 'Metal madness':
        raise ValueError('Unexpected validation split')
    title, rate, guitar, backing, _ = validation[0]
    duration_ms = len(guitar)*1000/rate

    guitar_flux = flux_path(guitar*.5, rate)
    backing_flux = flux_path(backing*.5, rate)
    if saved.get(('flux', 'no_backing')) != guitar_flux:
        raise ValueError('Baseline path mismatch: flux no_backing')
    if saved.get(('flux', 'no_guitar')) != backing_flux:
        raise ValueError('Baseline path mismatch: flux no_guitar')
    guitar_unique, backing_unique = references(guitar_flux, backing_flux, 50)

    original = frame_paths((guitar+backing)*.5, rate, models)
    verify_full_paths(original, saved)

    rows = []
    for source in SOURCES:
        for lag_ms in LAGS:
            changed = frame_paths(
                shifted_mix(rate, guitar, backing, source, lag_ms),
                rate, models)
            for method in METHODS:
                picks = original[method]
                changed_picks = changed[method]
                group_counts = measure_groups(
                    picks, changed_picks, lag_ms, duration_ms,
                    guitar_unique, backing_unique)
                for group in GROUPS:
                    row = dict(song=title, split='validation', method=method,
                               source=source, lag_ms=lag_ms,
                               selected=len(picks),
                               changed_selected=len(changed_picks))
                    row.update(group_counts[group])
                    row['group'] = group
                    rows.append(row)
    write_csv(output, rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('sectoid', type=Path)
    cli.add_argument('controls', type=Path)
    cli.add_argument('teacher_dir', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.csv':
        cli.error('Use a new CSV path')
    result = run(args.sectoid, args.controls, args.teacher_dir, args.output)
    print(len(result), 'rows')
