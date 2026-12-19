"""Paired audit of saved validation paths and circular-shift null controls.

The guitar-only and backing-only reference sets come from the two saved
single-track flux paths. Full/muted matches are compared as reference-index
sets so net change is separated from true retention. The circular-shift
controls are descriptive negative controls, not significance tests.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from guitar_teacher import METHODS, references
from onsets import matches
from sectoid import songs

TITLE = 'Metal madness'
INPUTS = ('full', 'no_guitar', 'no_backing')
GROUPS = (('guitar', 'no_guitar'), ('backing', 'no_backing'))
PATH_COUNT = 431
GAP_MS = 100.0
TOL_MS = 25.0
UNIQUE_GAP_MS = 50.0
NULL_SEED = 20261218
NULL_DRAWS = 200
NULL_MARGIN_MS = 5000.0
FIELDS = ('method', 'reference_group', 'full', 'muted', 'kept', 'lost',
          'gained', 'reference', 'null_mean', 'null_p05', 'null_p95')


def validate_points(points, name, expected=None, min_gap=GAP_MS):
    """Return a finite 1-D point array satisfying count and gap constraints."""
    values = np.asarray(points, dtype=float)
    if values.ndim != 1:
        raise ValueError(f'{name}: expected one-dimensional points')
    if expected is not None and len(values) != expected:
        raise ValueError(f'{name}: expected {expected} points, got {len(values)}')
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{name}: non-finite point')
    if len(values) > 1 and np.any(np.diff(values) < float(min_gap)):
        raise ValueError(f'{name}: points must be sorted with gap >= {min_gap:g} ms')
    return values


def validate_ordered(orders, times, name, expected=PATH_COUNT):
    """Validate saved input order (0..expected-1) and path timing."""
    orders = np.asarray(orders)
    if len(orders) != expected or not np.array_equal(orders, np.arange(expected)):
        raise ValueError(f'{name}: expected input order 0..{expected - 1}')
    return validate_points(times, name, expected=expected, min_gap=GAP_MS)


def matched_reference_indices(pred, ref, tol=TOL_MS):
    """Return reference indices matched one-to-one within inclusive tol."""
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pred.ndim != 1 or ref.ndim != 1:
        raise ValueError('Expected one-dimensional predictions and references')
    if len(pred) > 1 and np.any(np.diff(pred) < 0):
        raise ValueError('Predictions must be sorted')
    if len(ref) > 1 and np.any(np.diff(ref) < 0):
        raise ValueError('References must be sorted')
    if not len(pred) or not len(ref):
        return set()
    lo = np.searchsorted(ref, pred - tol, side='left')
    hi = np.searchsorted(ref, pred + tol, side='right')
    hits = hi - lo
    if np.any(hits > 1):
        raise ValueError('A prediction matches multiple references')
    plo = np.searchsorted(pred, ref - tol, side='left')
    phi = np.searchsorted(pred, ref + tol, side='right')
    if np.any(phi - plo > 1):
        raise ValueError('A reference matches multiple predictions')
    indices = lo[hits == 1]
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Duplicate reference match')
    return {int(i) for i in indices}


def paired_counts(full_indices, muted_indices, reference_count):
    """Compute set relationships between full and muted matched reference sets."""
    full_indices = set(full_indices)
    muted_indices = set(muted_indices)
    if reference_count < 0:
        raise ValueError('Negative reference count')
    if any(i < 0 or i >= reference_count
           for i in full_indices | muted_indices):
        raise ValueError('Reference index out of range')
    kept = full_indices & muted_indices
    lost = full_indices - muted_indices
    gained = muted_indices - full_indices
    full = len(full_indices)
    muted = len(muted_indices)
    if full != len(kept) + len(lost):
        raise AssertionError('full = kept + lost failed')
    if muted != len(kept) + len(gained):
        raise AssertionError('muted = kept + gained failed')
    if len(full_indices | muted_indices) != len(kept) + len(lost) + len(gained):
        raise AssertionError('set partition failed')
    return {
        'full': full,
        'muted': muted,
        'kept': len(kept),
        'lost': len(lost),
        'gained': len(gained),
        'reference': int(reference_count),
    }


def circular_shift(times, offset, duration_ms):
    """Shift times around a duration ring, then sort linearly."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1:
        raise ValueError('Expected one-dimensional times')
    duration_ms = float(duration_ms)
    offset = float(offset)
    if not np.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError('Expected positive finite duration')
    if not np.isfinite(offset):
        raise ValueError('Expected finite offset')
    if not np.all(np.isfinite(times)):
        raise ValueError('Non-finite time')
    if not len(times):
        return times.copy()
    return np.sort(np.mod(times + offset, duration_ms))


def null_offsets(duration_ms, count=NULL_DRAWS, seed=NULL_SEED,
                 margin_ms=NULL_MARGIN_MS):
    """Draw one shared set of uniform circular offsets for all methods."""
    duration_ms = float(duration_ms)
    if not np.isfinite(duration_ms) or duration_ms <= 2 * margin_ms:
        raise ValueError('Duration is too short for the null offset range')
    if count <= 0:
        raise ValueError('Expected a positive null draw count')
    rng = np.random.default_rng(seed)
    return rng.uniform(margin_ms, duration_ms - margin_ms, size=count)


def null_summary(values):
    """Summarize descriptive negative-control match counts."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError('Expected nonempty null control values')
    if not np.all(np.isfinite(values)):
        raise ValueError('Non-finite null control value')
    return {
        'null_mean': float(values.mean()),
        'null_p05': float(np.percentile(values, 5)),
        'null_p95': float(np.percentile(values, 95)),
    }


def load_paths(path, expected_title=TITLE):
    """Load and validate the 15 saved validation paths for one song."""
    required = {'song', 'split', 'method', 'input', 'order', 'time_ms'}
    grouped = {(m, i): ([], []) for m in METHODS for i in INPUTS}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('paths.csv is missing required columns')
        for row in reader:
            if row['song'] != expected_title or row['split'] != 'validation':
                raise ValueError('paths.csv contains an unexpected song or split')
            key = (row['method'], row['input'])
            if key not in grouped:
                raise ValueError(f'Unexpected method/input: {key}')
            orders, times = grouped[key]
            orders.append(int(row['order']))
            times.append(int(row['time_ms']))
    result = {}
    for key, (orders, times) in grouped.items():
        result[key] = validate_ordered(
            orders, times, f'{key[0]}/{key[1]}', expected=PATH_COUNT)
    return result


def audit(paths, duration_ms, count=NULL_DRAWS, seed=NULL_SEED):
    """Audit paired full/muted hits and circular-shift negative controls."""
    guitar_ref, backing_ref = references(
        paths[('flux', 'no_backing')], paths[('flux', 'no_guitar')],
        UNIQUE_GAP_MS)
    refs = {
        'guitar': validate_points(guitar_ref, 'guitar reference'),
        'backing': validate_points(backing_ref, 'backing reference'),
    }
    for name, values in refs.items():
        if not len(values):
            raise ValueError(f'Empty {name} reference set')

    for method in METHODS:
        for name in INPUTS:
            paths[(method, name)] = validate_points(
                paths[(method, name)], f'{method}/{name}',
                expected=PATH_COUNT, min_gap=GAP_MS)

    offsets = null_offsets(duration_ms, count=count, seed=seed)
    rows = []
    for method in METHODS:
        full = paths[(method, 'full')]
        shifted = [circular_shift(full, offset, duration_ms)
                   for offset in offsets]
        for group, muted_input in GROUPS:
            ref = refs[group]
            muted = paths[(method, muted_input)]
            full_indices = matched_reference_indices(full, ref, TOL_MS)
            muted_indices = matched_reference_indices(muted, ref, TOL_MS)
            if len(full_indices) != matches(full, ref, TOL_MS):
                raise AssertionError(f'{method}/{group} full matches disagree')
            if len(muted_indices) != matches(muted, ref, TOL_MS):
                raise AssertionError(f'{method}/{group} muted matches disagree')
            counts = paired_counts(
                full_indices, muted_indices, len(ref))
            null_values = [matches(path, ref, TOL_MS) for path in shifted]
            row = {
                'method': method,
                'reference_group': group,
                **counts,
                **null_summary(null_values),
            }
            rows.append(row)
    if len(rows) != len(METHODS) * len(GROUPS):
        raise AssertionError('Expected one row per method and reference group')
    return rows


def write_new_csv(path, rows):
    """Write rows to a new CSV and refuse to overwrite an existing path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(archive, paths_file, output):
    """Run the validation audit and write a new CSV."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    validation = list(songs(archive, 'validation'))
    if len(validation) != 1 or validation[0][0] != TITLE:
        raise ValueError('Unexpected validation split')
    title, rate, guitar, _, _ = validation[0]
    duration_ms = len(guitar) * 1000.0 / rate
    paths = load_paths(paths_file, expected_title=title)
    rows = audit(paths, duration_ms)
    write_new_csv(output, rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sectoid', type=Path)
    cli.add_argument('paths', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Refusing to overwrite existing output')
    rows = run(args.sectoid, args.paths, args.output)
    print(len(rows), 'rows', args.output)
