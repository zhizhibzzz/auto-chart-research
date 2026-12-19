"""Common-reference motion audit for the four validation models.

Only the validation audio and archived paths are used; chart labels are never
read. Both reference groups come from the two single-stem flux paths and are
trimmed by one second at each end so every model shares the same denominator.
"""
import argparse
from bisect import bisect_left
from pathlib import Path

from guitar_teacher import references
from reproduce import write_csv
from sectoid import songs
from stem_motion import LAGS, SOURCES, shifted_mix
from teacher_motion import (METHODS, flux_path, frame_paths,
                            load_named_weights, load_saved_paths,
                            load_weights, verify_full_paths)

GROUPS = ('guitar_unique', 'backing_unique')
TOLERANCE_MS = 15
MARGIN_MS = 1000
FIELDS = ('method', 'group', 'source', 'lag_ms', 'n', 'original_here',
          'original_shifted', 'changed_here', 'changed_shifted',
          'paired_moved', 'paired_stayed')


def trim_references(references_ms, duration_ms, margin_ms=MARGIN_MS):
    """Sort references and keep the half-open [margin, duration-margin) span."""
    ordered = sorted(float(t) for t in references_ms)
    return [t for t in ordered if margin_ms <= t < duration_ms - margin_ms]


def hit_flags(picks, references_ms, lag_ms, tolerance_ms=TOLERANCE_MS):
    """Flag each reference t whose t+lag lies within +/-tolerance ms of a pick."""
    ordered = sorted(float(t) for t in picks)
    flags = []
    for t in references_ms:
        anchor = float(t) + lag_ms
        i = bisect_left(ordered, anchor)
        flags.append(any(0 <= j < len(ordered) and
                         abs(ordered[j] - anchor) <= tolerance_ms
                         for j in (i - 1, i)))
    return flags


def compare_references(original, changed, references_ms, lag_ms,
                       tolerance_ms=TOLERANCE_MS):
    """Count here/shifted reference hits and paired index intersections."""
    refs = list(references_ms)
    original_here = hit_flags(original, refs, 0, tolerance_ms)
    original_shifted = hit_flags(original, refs, lag_ms, tolerance_ms)
    changed_here = hit_flags(changed, refs, 0, tolerance_ms)
    changed_shifted = hit_flags(changed, refs, lag_ms, tolerance_ms)
    return {
        'n': len(refs),
        'original_here': sum(original_here),
        'original_shifted': sum(original_shifted),
        'changed_here': sum(changed_here),
        'changed_shifted': sum(changed_shifted),
        'paired_moved': sum(a and b for a, b in zip(original_here,
                                                    changed_shifted)),
        'paired_stayed': sum(a and b for a, b in zip(original_here,
                                                     changed_here)),
    }


def run(archive, controls_weights, teacher_dir, output):
    output = Path(output)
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
    refs = {
        'guitar_unique': trim_references(guitar_unique, duration_ms),
        'backing_unique': trim_references(backing_unique, duration_ms),
    }
    for group in GROUPS:
        if not refs[group]:
            raise ValueError(f'Empty reference group: {group}')

    original = frame_paths((guitar + backing)*.5, rate, models)
    verify_full_paths(original, saved)

    counts = {}
    for source in SOURCES:
        for lag_ms in LAGS:
            changed = frame_paths(
                shifted_mix(rate, guitar, backing, source, lag_ms),
                rate, models)
            for method in METHODS:
                for group in GROUPS:
                    counts[(method, group, source, lag_ms)] = (
                        compare_references(original[method], changed[method],
                                           refs[group], lag_ms))

    rows = []
    for method in METHODS:
        for group in GROUPS:
            for source in SOURCES:
                for lag_ms in LAGS:
                    result = counts[(method, group, source, lag_ms)]
                    if result['n'] != len(refs[group]):
                        raise ValueError('Common denominator mismatch')
                    row = {'method': method, 'group': group, 'source': source,
                           'lag_ms': lag_ms}
                    row.update(result)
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
