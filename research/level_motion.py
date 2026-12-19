"""Full-song RMS level control for the four-model common-reference motion audit.

Only the external audio, frozen control/teacher weights and the archived
external_motion.csv baseline are read. Chart/MIDI bytes returned by the archive
reader are ignored. The two conditions are:

* ``original``: exact original-level formula ``(guitar + backing) * .5``.
* ``gain_matched``: multiply guitar by ``rms(backing) / rms(guitar)`` so both
  stems have equal full-song RMS, then scale the synthesized mixture as a whole
  to the original mixture RMS. Scaling stays floating point and is never
  clipped.

Under each condition the original (unshifted) mixture is compared with itself
at lag 0, and guitar-only displacements of -50/+50 ms are compared against the
same condition baseline. Common reference groups are always rebuilt from the
unmodified original single stems and never changed by a condition.

The CSV has 4 songs x 2 conditions x 4 models x 2 groups x 3 variants
(unshifted, -50 ms, +50 ms) = 192 rows. The 96 original-level rows are checked
against research/data/external_motion.csv: the 64 guitar-displacement rows
match every archived field, and the 32 unshifted rows match the archived
baseline fields (n, original_here, paired_both_directions) plus the self
comparison invariants at lag 0.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from common_motion import GROUPS, compare_references, trim_references
from external_motion import (FIELDS as MOTION_FIELDS, NEGATIVE_LAG,
                             POSITIVE_LAG, paired_both_directions)
from guitar_teacher import references
from muldjord import external
from reproduce import write_csv
from stem_motion import LAGS, shifted_mix
from teacher_motion import (METHODS, flux_path, frame_paths,
                            load_named_weights, load_weights)

CONDITIONS = ('original', 'gain_matched')
GUITAR = 'guitar'
BASELINE_SOURCE = 'original'
BASELINE_LAG = 0
TOLERANCE_MS = 15
BASELINE_PATH = Path(__file__).resolve().parent / 'data' / 'external_motion.csv'
MOTION_NUMERIC_FIELDS = ('n', 'original_here', 'original_shifted',
                         'changed_here', 'changed_shifted', 'paired_moved',
                         'paired_stayed', 'paired_both_directions')
FIELDS = ('song', 'condition', 'method', 'group', 'source', 'lag_ms',
          'original_relative_db', 'guitar_gain', 'n', 'original_here',
          'original_shifted', 'changed_here', 'changed_shifted',
          'paired_moved', 'paired_stayed', 'paired_both_directions')


def rms(pcm):
    """Return finite, positive full-signal RMS without clipping."""
    audio = np.asarray(pcm, dtype=np.float64)
    if audio.size == 0:
        raise ValueError('Empty audio')
    if not np.isfinite(audio).all():
        raise ValueError('Non-finite audio')
    value = float(np.sqrt(np.mean(audio * audio)))
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError('Silent audio')
    return value


def level_metrics(guitar, backing):
    """Return original 20*log10(rms(g)/rms(b)) and guitar gain rms(b)/rms(g)."""
    rms_guitar = rms(guitar)
    rms_backing = rms(backing)
    relative_db = float(20.0 * np.log10(rms_guitar / rms_backing))
    guitar_gain = rms_backing / rms_guitar
    return relative_db, guitar_gain


def original_mix(guitar, backing):
    """Exact original external_motion mixture formula."""
    return (guitar + backing) * .5


def condition_mix(condition, guitar, backing, gain=None):
    """Synthesize the unshifted mixture for one level condition."""
    if condition == 'original':
        return original_mix(guitar, backing)
    if condition == 'gain_matched':
        if gain is None:
            _, gain = level_metrics(guitar, backing)
        guitar64 = np.asarray(guitar, dtype=np.float64)
        backing64 = np.asarray(backing, dtype=np.float64)
        target_rms = rms(original_mix(guitar, backing))
        mixed = (guitar64 * float(gain) + backing64) * .5
        return mixed * (target_rms / rms(mixed))
    raise ValueError(f'Unknown condition: {condition}')


def condition_shifted_mix(condition, rate, guitar, backing, lag_ms, gain=None):
    """Synthesize a guitar-only shifted mixture for one level condition."""
    if condition == 'original':
        return shifted_mix(rate, guitar, backing, GUITAR, lag_ms)
    if condition == 'gain_matched':
        if gain is None:
            _, gain = level_metrics(guitar, backing)
        guitar64 = np.asarray(guitar, dtype=np.float64) * float(gain)
        backing64 = np.asarray(backing, dtype=np.float64)
        target_rms = rms(original_mix(guitar, backing))
        mixed = shifted_mix(rate, guitar64, backing64, GUITAR, lag_ms)
        return mixed * (target_rms / rms(mixed))
    raise ValueError(f'Unknown condition: {condition}')


def _load_archive_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(MOTION_FIELDS):
            raise ValueError('Unexpected archived motion columns')
        return list(reader)


def verify_original_baseline(rows, baseline_path=BASELINE_PATH):
    """Check the 96 original-level rows against archived external_motion.csv."""
    archived = _load_archive_rows(baseline_path)
    archived_keys = {}
    for row in archived:
        key = (row['song'], row['method'], row['group'],
               row['source'], int(row['lag_ms']))
        if key in archived_keys:
            raise ValueError(f'Duplicate archived row: {key}')
        archived_keys[key] = row

    checked = 0
    for row in rows:
        if row['condition'] != 'original':
            continue
        key = (row['song'], row['method'], row['group'],
               row['source'], int(row['lag_ms']))
        if row['source'] == GUITAR and int(row['lag_ms']) in LAGS:
            archived_row = archived_keys.get(key)
            if archived_row is None:
                raise ValueError(f'Missing archived row: {key}')
            for field in MOTION_NUMERIC_FIELDS:
                if int(row[field]) != int(archived_row[field]):
                    raise ValueError(f'Baseline mismatch: {key} {field}')
            checked += 1
        elif (row['source'] == BASELINE_SOURCE and
              int(row['lag_ms']) == BASELINE_LAG):
            candidates = [
                value for candidate_key, value in archived_keys.items()
                if candidate_key[:3] == key[:3] and
                candidate_key[3] == GUITAR and
                candidate_key[4] in LAGS
            ]
            if len(candidates) != len(LAGS):
                raise ValueError(f'Missing archived guitar rows: {key[:3]}')
            for field in ('n', 'original_here', 'paired_both_directions'):
                values = {int(candidate[field]) for candidate in candidates}
                if len(values) != 1 or int(row[field]) != next(iter(values)):
                    raise ValueError(f'Baseline mismatch: {key[:3]} {field}')
            # The unshifted baseline compares the same path at lag 0.
            hit = int(row['original_here'])
            for field in ('original_shifted', 'changed_here', 'changed_shifted',
                          'paired_moved', 'paired_stayed'):
                if int(row[field]) != hit:
                    raise ValueError(
                        f'Unshifted baseline invariant: {key[:3]} {field}')
            checked += 1
        else:
            raise ValueError(f'Unexpected original-level row: {key}')
    if checked != 96:
        raise ValueError(f'Expected 96 original-level rows, got {checked}')
    return checked


def run(archive, controls_weights, teacher_weights, output,
        baseline_path=BASELINE_PATH):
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
        relative_db, guitar_gain = level_metrics(guitar, backing)
        duration_ms = len(guitar) * 1000 / rate
        guitar_flux = flux_path(guitar * .5, rate)
        backing_flux = flux_path(backing * .5, rate)
        guitar_unique, backing_unique = references(
            guitar_flux, backing_flux, 50)
        refs = {
            'guitar_unique': trim_references(guitar_unique, duration_ms),
            'backing_unique': trim_references(backing_unique, duration_ms),
        }
        for group in GROUPS:
            if not refs[group]:
                raise ValueError(f'Empty reference group: {title} {group}')

        for condition in CONDITIONS:
            original = frame_paths(
                condition_mix(condition, guitar, backing, guitar_gain),
                rate, models)
            if set(original) != set(METHODS):
                raise ValueError('Unexpected model paths')
            changed = {}
            for lag_ms in LAGS:
                changed[lag_ms] = frame_paths(
                    condition_shifted_mix(
                        condition, rate, guitar, backing, lag_ms,
                        guitar_gain),
                    rate, models)
                if set(changed[lag_ms]) != set(METHODS):
                    raise ValueError('Unexpected model paths')

            for method in METHODS:
                for group in GROUPS:
                    paired = paired_both_directions(
                        original[method],
                        changed[POSITIVE_LAG][method],
                        changed[NEGATIVE_LAG][method],
                        refs[group])
                    base = compare_references(
                        original[method], original[method], refs[group],
                        BASELINE_LAG)
                    if base['n'] != len(refs[group]):
                        raise ValueError('Common denominator mismatch')
                    row = {
                        'song': title, 'condition': condition,
                        'method': method, 'group': group,
                        'source': BASELINE_SOURCE, 'lag_ms': BASELINE_LAG,
                        'original_relative_db': relative_db,
                        'guitar_gain': guitar_gain,
                    }
                    row.update(base)
                    row['paired_both_directions'] = paired
                    rows.append(row)

                    for lag_ms in LAGS:
                        result = compare_references(
                            original[method], changed[lag_ms][method],
                            refs[group], lag_ms)
                        if result['n'] != len(refs[group]):
                            raise ValueError('Common denominator mismatch')
                        row = {
                            'song': title, 'condition': condition,
                            'method': method, 'group': group,
                            'source': GUITAR, 'lag_ms': lag_ms,
                            'original_relative_db': relative_db,
                            'guitar_gain': guitar_gain,
                        }
                        row.update(result)
                        row['paired_both_directions'] = paired
                        rows.append(row)

    keys = [(row['song'], row['condition'], row['method'], row['group'],
             row['source'], row['lag_ms']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate rows')
    if len(rows) != 192:
        raise ValueError(f'Expected 192 rows, got {len(rows)}')
    for title in sorted({row['song'] for row in rows}):
        for condition in CONDITIONS:
            for group in GROUPS:
                denominators = {
                    row['n'] for row in rows
                    if row['song'] == title and
                    row['condition'] == condition and row['group'] == group
                }
                if len(denominators) != 1:
                    raise ValueError('Common denominator mismatch')

    verify_original_baseline(rows, baseline_path)
    write_csv(output, rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('external', type=Path)
    cli.add_argument('controls', type=Path)
    cli.add_argument('teacher', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.csv':
        cli.error('Use a new CSV path')
    result = run(args.external, args.controls, args.teacher, args.output)
    print(len(result), 'rows')
