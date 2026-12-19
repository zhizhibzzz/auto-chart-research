"""Common-reference motion audit on the four Muldjord external songs.

Only external audio and saved model weights are read; the MIDI bytes returned by
muldjord.external are ignored and chart labels are never used. Both reference
groups come from the two single-stem flux paths and are trimmed by one second at
each end so every model shares the same denominator within each song and group.
"""
import argparse
from pathlib import Path

from common_motion import (GROUPS, TOLERANCE_MS, compare_references,
                           hit_flags, trim_references)
from guitar_teacher import references
from muldjord import external
from reproduce import write_csv
from stem_motion import LAGS, SOURCES, shifted_mix
from teacher_motion import (METHODS, flux_path, frame_paths,
                            load_named_weights, load_weights)

POSITIVE_LAG = 50
NEGATIVE_LAG = -50
FIELDS = ('song', 'method', 'group', 'source', 'lag_ms', 'n',
          'original_here', 'original_shifted', 'changed_here',
          'changed_shifted', 'paired_moved', 'paired_stayed',
          'paired_both_directions')


def paired_both_directions(original, changed_positive, changed_negative,
                           references_ms, tolerance_ms=TOLERANCE_MS):
    """Count reference indices hit at t, t+50 and t-50 by index intersection."""
    original_here = hit_flags(original, references_ms, 0, tolerance_ms)
    forward = hit_flags(changed_positive, references_ms,
                        POSITIVE_LAG, tolerance_ms)
    reverse = hit_flags(changed_negative, references_ms,
                        NEGATIVE_LAG, tolerance_ms)
    return sum(a and b and c
               for a, b, c in zip(original_here, forward, reverse))


def run(archive, controls_weights, teacher_weights, output):
    output = Path(output)
    if output.exists() or output.suffix.lower() != '.csv':
        raise FileExistsError(output)
    models = load_weights(controls_weights)
    models.update(load_named_weights(
        teacher_weights, ('teacher', 'muted_negative')))
    if set(models) != set(METHODS):
        raise ValueError('Unexpected model set')

    rows = []
    for title, rate, guitar, backing, _ in external(archive):
        duration_ms = len(guitar)*1000/rate
        guitar_flux = flux_path(guitar*.5, rate)
        backing_flux = flux_path(backing*.5, rate)
        guitar_unique, backing_unique = references(
            guitar_flux, backing_flux, 50)
        refs = {
            'guitar_unique': trim_references(guitar_unique, duration_ms),
            'backing_unique': trim_references(backing_unique, duration_ms),
        }
        for group in GROUPS:
            if not refs[group]:
                raise ValueError(f'Empty reference group: {title} {group}')

        original = frame_paths((guitar + backing)*.5, rate, models)
        if set(original) != set(METHODS):
            raise ValueError('Unexpected model paths')
        changed = {}
        for source in SOURCES:
            for lag_ms in LAGS:
                changed[(source, lag_ms)] = frame_paths(
                    shifted_mix(rate, guitar, backing, source, lag_ms),
                    rate, models)
                if set(changed[(source, lag_ms)]) != set(METHODS):
                    raise ValueError('Unexpected model paths')

        for method in METHODS:
            for group in GROUPS:
                for source in SOURCES:
                    paired = paired_both_directions(
                        original[method],
                        changed[(source, POSITIVE_LAG)][method],
                        changed[(source, NEGATIVE_LAG)][method],
                        refs[group])
                    for lag_ms in LAGS:
                        result = compare_references(
                            original[method],
                            changed[(source, lag_ms)][method],
                            refs[group], lag_ms)
                        if result['n'] != len(refs[group]):
                            raise ValueError('Common denominator mismatch')
                        row = {'song': title, 'method': method,
                               'group': group, 'source': source,
                               'lag_ms': lag_ms}
                        row.update(result)
                        row['paired_both_directions'] = paired
                        rows.append(row)

    keys = [(row['song'], row['method'], row['group'], row['source'],
             row['lag_ms']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate rows')
    for title in sorted({row['song'] for row in rows}):
        for group in GROUPS:
            denominators = {row['n'] for row in rows
                            if row['song'] == title and row['group'] == group}
            if len(denominators) != 1:
                raise ValueError('Common denominator mismatch')
    write_csv(output, rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('external', type=Path)
    cli.add_argument('controls', type=Path)
    cli.add_argument('weights', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.csv':
        cli.error('Use a new CSV path')
    result = run(args.external, args.controls, args.weights, args.output)
    print(len(result), 'rows')
