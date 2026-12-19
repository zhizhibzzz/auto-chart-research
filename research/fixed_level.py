"""Fixed relative guitar level audit at 0 dB and -6 dB on four external songs.

Reuses ``level_motion.condition_mix`` / ``condition_shifted_mix`` in the
``gain_matched`` branch with the guitar gain passed explicitly as
``rms(backing) / rms(guitar) * 10 ** (target_db / 20)``.  Only original-stem
flux references, frozen weights and external audio are read; chart/MIDI bytes
returned by the archive reader are ignored.  Guitar-only displacements are
-50/+50 ms with a closed +/-15 ms tolerance.

Outputs:
* A 128-row summary CSV (4 songs x 4 methods x 2 groups x 2 levels x 2 lags).
  Rows contain target dB, actual gain, actual relative dB, the eight standard
  counts, five bidirectional transition counts, and all 64 (= 2**6) joint
  hit-pattern count fields ``pattern_000000`` .. ``pattern_111111``.  The six
  pattern bits are ordered as ``(level 0 dB here, -50 window, +50 window;
  level -6 dB here, -50 window, +50 window)`` where a shifted-window hit means
  the shifted mixture's path hits the reference at t+lag.  Zero-dB rows are
  checked field by field against the 64 archived ``gain_matched`` guitar
  displacement rows in research/data/level_motion.csv.
* A per-reference CSV with song/method/group/index/t and the hit flags at both
  levels.  Besides the six core flags, four extra flags per level make every
  standard summary count independently checkable from the per-reference rows.
  The three-way intersection at each level equals ``paired_both_directions``;
  cross-level bidirectional counts give retained/lost/gained when moving from
  0 dB to -6 dB.  Existing outputs are never overwritten.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from common_motion import GROUPS, compare_references, hit_flags, trim_references
from external_motion import paired_both_directions
from guitar_teacher import references
from level_motion import (FIELDS as LEVEL_MOTION_FIELDS, condition_mix,
                          condition_shifted_mix, level_metrics, original_mix,
                          rms)
from muldjord import TITLES, external
from stem_motion import LAGS
from teacher_motion import (METHODS, flux_path, frame_paths,
                            load_named_weights, load_weights)

TARGET_DBS = (0, -6)
DB_PREFIX = {0: 'db0', -6: 'dbm6'}
TOLERANCE_MS = 15
BASELINE_PATH = Path(__file__).resolve().parent / 'data' / 'level_motion.csv'

CORE_FLAG_FIELDS = ('db0_here', 'db0_shift_neg', 'db0_shift_pos',
                    'dbm6_here', 'dbm6_shift_neg', 'dbm6_shift_pos')
EXTRA_FLAG_FIELDS = ('db0_orig_shift_neg', 'db0_orig_shift_pos',
                     'db0_changed_here_neg', 'db0_changed_here_pos',
                     'dbm6_orig_shift_neg', 'dbm6_orig_shift_pos',
                     'dbm6_changed_here_neg', 'dbm6_changed_here_pos')
REFERENCE_FIELDS = (('song', 'method', 'group', 'index', 't') +
                    CORE_FLAG_FIELDS + EXTRA_FLAG_FIELDS)

COUNT_FIELDS = ('n', 'original_here', 'original_shifted', 'changed_here',
                'changed_shifted', 'paired_moved', 'paired_stayed',
                'paired_both_directions')
PAIR_FIELDS = ('bidir_0db', 'bidir_m6db', 'bidir_retained',
               'bidir_lost', 'bidir_gained')
PATTERN_BITS = tuple(f'{value:06b}' for value in range(64))
PATTERN_FIELDS = tuple(f'pattern_{bits}' for bits in PATTERN_BITS)
FIELDS = (('song', 'method', 'group', 'target_db', 'lag_ms',
           'original_relative_db', 'actual_gain', 'actual_relative_db') +
          COUNT_FIELDS + PAIR_FIELDS + PATTERN_FIELDS)


def fixed_gain(guitar, backing, target_db):
    """Return rms(b)/rms(g) * 10**(target_db/20) for a fixed target level."""
    if target_db not in TARGET_DBS:
        raise ValueError(f'Unsupported target level: {target_db}')
    _, matched_gain = level_metrics(guitar, backing)
    gain = float(matched_gain * 10.0 ** (float(target_db) / 20.0))
    if not np.isfinite(gain) or gain <= 0.0:
        raise ValueError('Invalid guitar gain')
    return gain


def level_reference_flags(base_picks, shifted_by_lag, references_ms,
                          tolerance_ms=TOLERANCE_MS):
    """Return per-reference hit flags for one level and one method."""
    if set(shifted_by_lag) != set(LAGS):
        raise ValueError('Expected both displacement lags')
    negative = shifted_by_lag[LAGS[0]]
    positive = shifted_by_lag[LAGS[1]]
    return {
        'here': hit_flags(base_picks, references_ms, 0, tolerance_ms),
        'shift_neg': hit_flags(negative, references_ms, LAGS[0],
                               tolerance_ms),
        'shift_pos': hit_flags(positive, references_ms, LAGS[1],
                               tolerance_ms),
        'orig_shift_neg': hit_flags(base_picks, references_ms, LAGS[0],
                                    tolerance_ms),
        'orig_shift_pos': hit_flags(base_picks, references_ms, LAGS[1],
                                    tolerance_ms),
        'changed_here_neg': hit_flags(negative, references_ms, 0,
                                      tolerance_ms),
        'changed_here_pos': hit_flags(positive, references_ms, 0,
                                      tolerance_ms),
    }


def summarize_level_flags(flags, lag_ms):
    """Recompute the eight standard count fields from per-reference flags."""
    if lag_ms not in LAGS:
        raise ValueError(f'Unsupported lag: {lag_ms}')
    if lag_ms == LAGS[0]:
        shift_key, orig_key, changed_key = (
            'shift_neg', 'orig_shift_neg', 'changed_here_neg')
    else:
        shift_key, orig_key, changed_key = (
            'shift_pos', 'orig_shift_pos', 'changed_here_pos')
    keys = ('here', 'shift_neg', 'shift_pos', shift_key, orig_key,
            changed_key)
    values = [list(flags[key]) for key in keys]
    if len({len(value) for value in values}) != 1:
        raise ValueError('Flag length mismatch')
    here = values[0]
    shift_neg = values[1]
    shift_pos = values[2]
    original_shifted = values[4]
    changed_here = values[5]
    changed_shifted = values[3]
    return {
        'n': len(here),
        'original_here': sum(bool(value) for value in here),
        'original_shifted': sum(bool(value) for value in original_shifted),
        'changed_here': sum(bool(value) for value in changed_here),
        'changed_shifted': sum(bool(value) for value in changed_shifted),
        'paired_moved': sum(bool(a) and bool(b)
                            for a, b in zip(here, changed_shifted)),
        'paired_stayed': sum(bool(a) and bool(b)
                             for a, b in zip(here, changed_here)),
        'paired_both_directions': sum(
            bool(a) and bool(b) and bool(c)
            for a, b, c in zip(here, shift_neg, shift_pos)),
    }


def _core_flags_from_level_flags(flags_by_db):
    """Build the six core flag columns from per-level flag dictionaries."""
    result = {}
    for target_db in TARGET_DBS:
        prefix = DB_PREFIX[target_db]
        flags = flags_by_db[target_db]
        result[f'{prefix}_here'] = [int(bool(value))
                                    for value in flags['here']]
        result[f'{prefix}_shift_neg'] = [int(bool(value))
                                         for value in flags['shift_neg']]
        result[f'{prefix}_shift_pos'] = [int(bool(value))
                                         for value in flags['shift_pos']]
    return result


def count_patterns(core_flags):
    """Count all 64 joint patterns of the six core per-reference flags."""
    lengths = {len(core_flags[field]) for field in CORE_FLAG_FIELDS}
    if len(lengths) != 1:
        raise ValueError('Core flag length mismatch')
    counts = {bits: 0 for bits in PATTERN_BITS}
    n = next(iter(lengths), 0)
    for index in range(n):
        bits = ''.join('1' if bool(core_flags[field][index]) else '0'
                       for field in CORE_FLAG_FIELDS)
        counts[bits] += 1
    return counts


def bidirectional_changes(core_flags):
    """Count bidirectional hits and 0->-6 retained/lost/gained transitions."""
    lengths = {len(core_flags[field]) for field in CORE_FLAG_FIELDS}
    if len(lengths) != 1:
        raise ValueError('Core flag length mismatch')
    both_0db = 0
    both_m6db = 0
    retained = 0
    lost = 0
    gained = 0
    n = next(iter(lengths), 0)
    for index in range(n):
        hit0 = (bool(core_flags['db0_here'][index]) and
                bool(core_flags['db0_shift_neg'][index]) and
                bool(core_flags['db0_shift_pos'][index]))
        hit6 = (bool(core_flags['dbm6_here'][index]) and
                bool(core_flags['dbm6_shift_neg'][index]) and
                bool(core_flags['dbm6_shift_pos'][index]))
        both_0db += int(hit0)
        both_m6db += int(hit6)
        retained += int(hit0 and hit6)
        lost += int(hit0 and not hit6)
        gained += int(not hit0 and hit6)
    return {
        'bidir_0db': both_0db,
        'bidir_m6db': both_m6db,
        'bidir_retained': retained,
        'bidir_lost': lost,
        'bidir_gained': gained,
    }


def reference_rows_for_group(song, method, group, references_ms,
                             flags_by_db):
    """Build per-reference rows in the fixed field order."""
    n = len(references_ms)
    for target_db in TARGET_DBS:
        for key, values in flags_by_db[target_db].items():
            if len(values) != n:
                raise ValueError(f'Flag length mismatch: {key}')
    rows = []
    for index, t in enumerate(references_ms):
        values = {'song': song, 'method': method, 'group': group,
                  'index': index, 't': float(t)}
        for target_db in TARGET_DBS:
            prefix = DB_PREFIX[target_db]
            flags = flags_by_db[target_db]
            for field in CORE_FLAG_FIELDS:
                if field.startswith(prefix + '_'):
                    values[field] = int(bool(flags[field[len(prefix) + 1:]]
                                             [index]))
            for field in EXTRA_FLAG_FIELDS:
                if field.startswith(prefix + '_'):
                    values[field] = int(bool(flags[field[len(prefix) + 1:]]
                                             [index]))
        rows.append({field: values[field] for field in REFERENCE_FIELDS})
    return rows


def _level_flags_from_reference_rows(rows, target_db):
    prefix = DB_PREFIX[target_db]
    mapping = {
        'here': 'here', 'shift_neg': 'shift_neg',
        'shift_pos': 'shift_pos', 'orig_shift_neg': 'orig_shift_neg',
        'orig_shift_pos': 'orig_shift_pos',
        'changed_here_neg': 'changed_here_neg',
        'changed_here_pos': 'changed_here_pos',
    }
    return {name: [int(row[f'{prefix}_{column}']) for row in rows]
            for name, column in mapping.items()}


def _core_from_reference_rows(rows):
    return {field: [int(row[field]) for row in rows]
            for field in CORE_FLAG_FIELDS}


def verify_reference_aggregation(rows, reference_rows):
    """Check per-reference flags reproduce every summary count and pattern."""
    grouped = {}
    for row in reference_rows:
        key = (row['song'], row['method'], row['group'])
        grouped.setdefault(key, []).append(row)
    for key, group_rows in grouped.items():
        group_rows.sort(key=lambda row: int(row['index']))
        indices = [int(row['index']) for row in group_rows]
        if indices != list(range(len(group_rows))):
            raise ValueError(f'Reference index mismatch: {key}')
        times = [float(row['t']) for row in group_rows]
        if any(not np.isfinite(t) for t in times):
            raise ValueError(f'Non-finite reference time: {key}')
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError(f'Unsorted or duplicate reference times: {key}')

    seen = set()
    for row in rows:
        key = (row['song'], row['method'], row['group'])
        group_rows = grouped.get(key)
        if not group_rows:
            raise ValueError(f'Missing reference rows: {key}')
        prefix = DB_PREFIX[int(row['target_db'])]
        for field in CORE_FLAG_FIELDS + EXTRA_FLAG_FIELDS:
            for ref_row in group_rows:
                value = ref_row[field]
                if isinstance(value, bool):
                    value = int(value)
                if int(value) not in (0, 1):
                    raise ValueError(f'Non-binary flag: {key} {field}')
        level_flags = _level_flags_from_reference_rows(
            group_rows, int(row['target_db']))
        expected_counts = summarize_level_flags(
            level_flags, int(row['lag_ms']))
        for field in COUNT_FIELDS:
            if int(row[field]) != expected_counts[field]:
                raise ValueError(
                    f'Reference aggregation mismatch: {key} {field}')
        core = _core_from_reference_rows(group_rows)
        expected_patterns = count_patterns(core)
        for bits, value in expected_patterns.items():
            if int(row[f'pattern_{bits}']) != value:
                raise ValueError(
                    f'Pattern count mismatch: {key} pattern_{bits}')
        expected_pairs = bidirectional_changes(core)
        for field in PAIR_FIELDS:
            if int(row[field]) != expected_pairs[field]:
                raise ValueError(
                    f'Bidirectional count mismatch: {key} {field}')
        if int(row['paired_both_directions']) != (
                expected_pairs['bidir_0db'] if int(row['target_db']) == 0
                else expected_pairs['bidir_m6db']):
            raise ValueError(
                f'Three-way intersection mismatch: {key} {row["lag_ms"]}')
        seen.add(key)
    if seen != set(grouped):
        raise ValueError('Reference rows without summary rows')


def verify_zero_db_baseline(rows, baseline_path=BASELINE_PATH):
    """Check all 64 zero-dB displacement rows against archived 27 baseline."""
    archived = {}
    with Path(baseline_path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(LEVEL_MOTION_FIELDS):
            raise ValueError('Unexpected archived level-motion columns')
        for line, raw in enumerate(reader, 2):
            if (raw['condition'] != 'gain_matched' or
                    raw['source'] != 'guitar'):
                continue
            try:
                lag_ms = int(raw['lag_ms'])
                parsed_counts = {field: int(raw[field])
                                 for field in COUNT_FIELDS}
                relative_db = float(raw['original_relative_db'])
                guitar_gain = float(raw['guitar_gain'])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f'Malformed archived row on line {line}') from exc
            if lag_ms not in LAGS:
                raise ValueError(f'Unexpected archived lag on line {line}')
            key = (raw['song'], raw['method'], raw['group'], lag_ms)
            if key in archived:
                raise ValueError(f'Duplicate archived row: {key}')
            archived[key] = {
                'counts': parsed_counts,
                'original_relative_db': relative_db,
                'guitar_gain': guitar_gain,
            }
    if len(archived) != 64:
        raise ValueError(
            f'Expected 64 archived gain_matched displacement rows, '
            f'got {len(archived)}')

    checked = 0
    zero_keys = set()
    for row in rows:
        if int(row['target_db']) != 0:
            continue
        key = (row['song'], row['method'], row['group'],
               int(row['lag_ms']))
        if key in zero_keys:
            raise ValueError(f'Duplicate zero-dB row: {key}')
        zero_keys.add(key)
        baseline = archived.get(key)
        if baseline is None:
            raise ValueError(f'Missing archived zero-dB row: {key}')
        for field in COUNT_FIELDS:
            if int(row[field]) != baseline['counts'][field]:
                raise ValueError(
                    f'Zero-dB baseline mismatch: {key} {field}')
        if float(row['original_relative_db']) != baseline['original_relative_db']:
            raise ValueError(
                f'Zero-dB baseline mismatch: {key} original_relative_db')
        if float(row['actual_gain']) != baseline['guitar_gain']:
            raise ValueError(
                f'Zero-dB baseline mismatch: {key} actual_gain')
        checked += 1
    if checked != 64 or zero_keys != set(archived):
        raise ValueError(
            f'Expected 64 zero-dB baseline matches, checked {checked}')
    return checked


def verify_grid(rows, reference_rows):
    """Validate the 128-key summary grid, denominators and flag totals."""
    if len(rows) != 128:
        raise ValueError(f'Expected 128 summary rows, got {len(rows)}')
    expected = {(song, method, group, target_db, lag_ms)
                for song in TITLES for method in METHODS
                for group in GROUPS for target_db in TARGET_DBS
                for lag_ms in LAGS}
    keys = {(row['song'], row['method'], row['group'],
             int(row['target_db']), int(row['lag_ms'])) for row in rows}
    if len(keys) != len(rows) or keys != expected:
        raise ValueError('Summary key grid is incomplete or duplicated')
    for row in rows:
        if list(row) != list(FIELDS):
            raise ValueError('Unexpected summary field order')
        for field in COUNT_FIELDS:
            value = int(row[field])
            if value < 0 or value > int(row['n']):
                raise ValueError(f'Count outside denominator: {field}')
        for field in PAIR_FIELDS:
            value = int(row[field])
            if value < 0 or value > int(row['n']):
                raise ValueError(f'Pair count outside denominator: {field}')
        pattern_values = [int(row[field]) for field in PATTERN_FIELDS]
        if any(value < 0 for value in pattern_values):
            raise ValueError('Negative pattern count')
        if sum(pattern_values) != int(row['n']):
            raise ValueError('Pattern counts do not sum to n')
        n = int(row['n'])
        if not (0 <= int(row['paired_moved']) <=
                min(int(row['original_here']), int(row['changed_shifted']))):
            raise ValueError('paired_moved bound violated')
        if not (0 <= int(row['paired_stayed']) <=
                min(int(row['original_here']), int(row['changed_here']))):
            raise ValueError('paired_stayed bound violated')
        if int(row['paired_both_directions']) > int(row['paired_moved']):
            raise ValueError('Bidirectional count exceeds paired_moved')
        patterns = {bits: int(row[f'pattern_{bits}'])
                    for bits in PATTERN_BITS}
        pair = bidirectional_changes_from_patterns(patterns)
        for field in PAIR_FIELDS:
            if int(row[field]) != pair[field]:
                raise ValueError(f'Stored pair field mismatch: {field}')
        expected_bidir = pair['bidir_0db'] if int(row['target_db']) == 0 \
            else pair['bidir_m6db']
        if int(row['paired_both_directions']) != expected_bidir:
            raise ValueError('Paired-both/three-way mismatch')
        if not np.isfinite(float(row['original_relative_db'])):
            raise ValueError('Non-finite original_relative_db')
        if not np.isfinite(float(row['actual_gain'])) or \
                float(row['actual_gain']) <= 0.0:
            raise ValueError('Invalid actual_gain')
        if abs(float(row['actual_relative_db']) -
               int(row['target_db'])) > 1e-9:
            raise ValueError('Relative level mismatch')
        if n <= 0:
            raise ValueError('Nonpositive denominator')

    # Denominators, patterns, and bidirectional fields are invariant within
    # each song/method/group and across levels/lags.
    by_song_group = {}
    by_group_method = {}
    for row in rows:
        n = int(row['n'])
        by_song_group.setdefault((row['song'], row['group']), set()).add(n)
        by_group_method.setdefault(
            (row['song'], row['method'], row['group']), []).append(row)
    if any(len(values) != 1 for values in by_song_group.values()):
        raise ValueError('Denominator mismatch within song/group')
    for key, group_rows in by_group_method.items():
        if len(group_rows) != 4:
            raise ValueError(f'Expected 4 rows per {key}')
        signatures = {
            tuple(int(row[field]) for field in PATTERN_FIELDS)
            for row in group_rows
        }
        if len(signatures) != 1:
            raise ValueError(f'Pattern counts vary within {key}')
        for field in ('n',) + PAIR_FIELDS:
            if len({int(row[field]) for row in group_rows}) != 1:
                raise ValueError(f'{field} varies within {key}')

    # Per-reference CSV grid and denominators.
    ref_groups = {}
    for row in reference_rows:
        key = (row['song'], row['method'], row['group'])
        ref_groups.setdefault(key, []).append(row)
    denominator = {}
    for (song, group), values in by_song_group.items():
        denominator[(song, group)] = next(iter(values))
    expected_ref_count = sum(
        denominator[(song, group)]
        for song in TITLES for method in METHODS for group in GROUPS)
    if len(reference_rows) != expected_ref_count:
        raise ValueError('Unexpected number of reference rows')
    unique_ref_keys = {(row['song'], row['method'], row['group'],
                        int(row['index'])) for row in reference_rows}
    if len(unique_ref_keys) != len(reference_rows):
        raise ValueError('Duplicate reference rows')
    for song in TITLES:
        for group in GROUPS:
            n = denominator[(song, group)]
            reference_times = None
            for method in METHODS:
                key = (song, method, group)
                group_rows = sorted(ref_groups.get(key, []),
                                    key=lambda row: int(row['index']))
                if len(group_rows) != n:
                    raise ValueError(f'Reference denominator mismatch: {key}')
                if [int(row['index']) for row in group_rows] != list(range(n)):
                    raise ValueError(f'Reference index grid mismatch: {key}')
                times = [float(row['t']) for row in group_rows]
                if reference_times is None:
                    reference_times = times
                elif times != reference_times:
                    raise ValueError(f'Reference times differ by method: {key}')
    if set(ref_groups) != {
            (song, method, group) for song in TITLES
            for method in METHODS for group in GROUPS}:
        raise ValueError('Reference group grid incomplete')
    verify_reference_aggregation(rows, reference_rows)


def bidirectional_changes_from_patterns(patterns):
    """Derive bidirectional counts from a 64-cell pattern count mapping."""
    both_0db = sum(count for bits, count in patterns.items()
                   if bits[:3] == '111')
    both_m6db = sum(count for bits, count in patterns.items()
                    if bits[3:] == '111')
    retained = patterns['111111']
    return {
        'bidir_0db': both_0db,
        'bidir_m6db': both_m6db,
        'bidir_retained': retained,
        'bidir_lost': both_0db - retained,
        'bidir_gained': both_m6db - retained,
    }


def write_new_csv(path, rows, fields):
    """Write a new BOM UTF-8 CSV with LF endings; refuse existing paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _validate_outputs(output, references_output):
    output = Path(output)
    references_output = Path(references_output)
    if output.exists() or output.suffix.lower() != '.csv':
        raise FileExistsError(output)
    if references_output.exists() or references_output.suffix.lower() != '.csv':
        raise FileExistsError(references_output)
    if output.resolve() == references_output.resolve():
        raise FileExistsError('Summary and reference outputs must differ')
    return output, references_output


def run(archive, controls_weights, teacher_weights, output, references_output,
        baseline_path=BASELINE_PATH):
    """Run the fixed-level audit and write new summary/reference CSVs."""
    output, references_output = _validate_outputs(output, references_output)
    models = load_weights(controls_weights)
    models.update(load_named_weights(
        teacher_weights, ('teacher', 'muted_negative')))
    if set(models) != set(METHODS):
        raise ValueError('Unexpected model set')

    rows = []
    reference_rows = []
    for title, rate, guitar, backing, _ in external(archive):
        original_relative_db, _ = level_metrics(guitar, backing)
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

        original_rms = rms(original_mix(guitar, backing))
        guitar64 = np.asarray(guitar, dtype=np.float64)
        backing64 = np.asarray(backing, dtype=np.float64)
        levels = {}
        for target_db in TARGET_DBS:
            gain = fixed_gain(guitar, backing, target_db)
            actual_relative_db = float(
                20.0 * np.log10(rms(guitar64 * gain) / rms(backing64)))
            if abs(actual_relative_db - float(target_db)) > 1e-9:
                raise ValueError(
                    f'Relative level mismatch: {title} {target_db} dB')
            base_mix = condition_mix('gain_matched', guitar, backing, gain)
            if (not np.issubdtype(np.asarray(base_mix).dtype, np.floating) or
                    not np.isfinite(base_mix).all() or
                    not np.isclose(rms(base_mix), original_rms,
                                   rtol=1e-12, atol=1e-12)):
                raise ValueError(f'Base RMS not restored: {title} {target_db}')
            base_paths = frame_paths(base_mix, rate, models)
            if set(base_paths) != set(METHODS):
                raise ValueError('Unexpected model paths')
            shifted_paths = {}
            for lag_ms in LAGS:
                shifted = condition_shifted_mix(
                    'gain_matched', rate, guitar, backing, lag_ms, gain)
                if (not np.issubdtype(np.asarray(shifted).dtype,
                                      np.floating) or
                        not np.isfinite(shifted).all() or
                        not np.isclose(rms(shifted), original_rms,
                                       rtol=1e-12, atol=1e-12)):
                    raise ValueError(
                        f'Shifted RMS not restored: {title} {target_db} '
                        f'{lag_ms}')
                paths = frame_paths(shifted, rate, models)
                if set(paths) != set(METHODS):
                    raise ValueError('Unexpected model paths')
                shifted_paths[lag_ms] = paths
            levels[target_db] = {
                'gain': gain,
                'actual_relative_db': actual_relative_db,
                'base': base_paths,
                'shifted': shifted_paths,
            }

        for method in METHODS:
            for group in GROUPS:
                flags_by_db = {}
                for target_db in TARGET_DBS:
                    flags_by_db[target_db] = level_reference_flags(
                        levels[target_db]['base'][method],
                        {lag_ms: levels[target_db]['shifted'][lag_ms][method]
                         for lag_ms in LAGS},
                        refs[group], TOLERANCE_MS)
                core = _core_flags_from_level_flags(flags_by_db)
                patterns = count_patterns(core)
                transitions = bidirectional_changes(core)
                reference_rows.extend(reference_rows_for_group(
                    title, method, group, refs[group], flags_by_db))

                for target_db in TARGET_DBS:
                    expected_bidir = transitions[
                        'bidir_0db' if target_db == 0 else 'bidir_m6db']
                    for lag_ms in LAGS:
                        result = compare_references(
                            levels[target_db]['base'][method],
                            levels[target_db]['shifted'][lag_ms][method],
                            refs[group], lag_ms, TOLERANCE_MS)
                        from_flags = summarize_level_flags(
                            flags_by_db[target_db], lag_ms)
                        if result != {field: from_flags[field]
                                      for field in result}:
                            raise ValueError(
                                f'Flag summary mismatch: {title} {method} '
                                f'{group} {target_db} {lag_ms}')
                        if result['n'] != len(refs[group]):
                            raise ValueError('Common denominator mismatch')
                        if from_flags['paired_both_directions'] != \
                                expected_bidir:
                            raise ValueError(
                                'Three-way intersection mismatch')
                        direct_bidir = paired_both_directions(
                            levels[target_db]['base'][method],
                            levels[target_db]['shifted'][LAGS[1]][method],
                            levels[target_db]['shifted'][LAGS[0]][method],
                            refs[group], TOLERANCE_MS)
                        if direct_bidir != expected_bidir:
                            raise ValueError(
                                'Paired-both computation mismatch')
                        row = {
                            'song': title, 'method': method,
                            'group': group, 'target_db': target_db,
                            'lag_ms': lag_ms,
                            'original_relative_db': original_relative_db,
                            'actual_gain': levels[target_db]['gain'],
                            'actual_relative_db':
                                levels[target_db]['actual_relative_db'],
                        }
                        row.update(result)
                        row['paired_both_directions'] = expected_bidir
                        row.update(transitions)
                        row.update({f'pattern_{bits}': patterns[bits]
                                    for bits in PATTERN_BITS})
                        rows.append(row)
        print(title, flush=True)

    verify_grid(rows, reference_rows)
    verify_zero_db_baseline(rows, baseline_path)
    # Exclusive creation keeps an existing file or race from being overwritten.
    write_new_csv(output, rows, FIELDS)
    write_new_csv(references_output, reference_rows, REFERENCE_FIELDS)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('external', type=Path)
    cli.add_argument('controls', type=Path)
    cli.add_argument('teacher', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('references', type=Path)
    cli.add_argument('--baseline', type=Path, default=BASELINE_PATH)
    args = cli.parse_args()
    try:
        _validate_outputs(args.output, args.references)
    except FileExistsError as exc:
        cli.error(f'Use new CSV paths; refusing to overwrite: {exc}')
    result = run(args.external, args.controls, args.teacher, args.output,
                 args.references, args.baseline)
    print(len(result), 'rows')
