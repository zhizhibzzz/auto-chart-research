"""Synthetic tests for fixed relative level, RMS, boundaries, grid and flags."""

import copy
import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fixed_level
from fixed_level import (COUNT_FIELDS, CORE_FLAG_FIELDS, FIELDS, PAIR_FIELDS,
                         PATTERN_BITS, PATTERN_FIELDS, REFERENCE_FIELDS,
                         TARGET_DBS, bidirectional_changes,
                         bidirectional_changes_from_patterns, condition_mix,
                         condition_shifted_mix, count_patterns, fixed_gain,
                         level_reference_flags, reference_rows_for_group,
                         run, summarize_level_flags,
                         verify_reference_aggregation,
                         verify_zero_db_baseline)
from level_motion import FIELDS as LEVEL_MOTION_FIELDS, level_metrics, original_mix, rms
from muldjord import TITLES
from stem_motion import LAGS
from teacher_motion import METHODS


def _sine_pair(rate=8000, amplitude_guitar=0.08, amplitude_backing=0.25):
    t = np.arange(rate, dtype=np.float64) / rate
    guitar = np.column_stack((
        amplitude_guitar * np.sin(2 * np.pi * 220 * t),
        amplitude_guitar * np.cos(2 * np.pi * 330 * t),
    ))
    backing = np.column_stack((
        amplitude_backing * np.sin(2 * np.pi * 110 * t),
        amplitude_backing * np.sin(2 * np.pi * 440 * t),
    ))
    return rate, guitar, backing


def _synthetic_archived_rows():
    rows = []
    for song_index, song in enumerate(TITLES):
        for method in METHODS:
            for group in ('guitar_unique', 'backing_unique'):
                for lag in LAGS:
                    rows.append({
                        'song': song, 'condition': 'gain_matched',
                        'method': method, 'group': group,
                        'source': 'guitar', 'lag_ms': lag,
                        'original_relative_db': -5.5 - song_index,
                        'guitar_gain': 1.5 + song_index,
                        'n': 10, 'original_here': 3,
                        'original_shifted': 2, 'changed_here': 3,
                        'changed_shifted': 4 if lag > 0 else 1,
                        'paired_moved': 2 if lag > 0 else 1,
                        'paired_stayed': 2,
                        'paired_both_directions': 0,
                    })
    return rows


def _zero_rows_from_archived(archived):
    rows = []
    for raw in archived:
        row = {
            'song': raw['song'], 'method': raw['method'],
            'group': raw['group'], 'target_db': 0,
            'lag_ms': raw['lag_ms'],
            'original_relative_db': raw['original_relative_db'],
            'actual_gain': raw['guitar_gain'],
        }
        for field in COUNT_FIELDS:
            row[field] = raw[field]
        rows.append(row)
    return rows


class FixedLevelTests(unittest.TestCase):
    def test_fixed_gain_relative_level_rms_restoration_and_no_clipping(self):
        rate, guitar, backing = _sine_pair()
        original_db, equal_gain = level_metrics(guitar, backing)
        original_rms = rms(original_mix(guitar, backing))
        for target_db, factor in ((0, 1.0),
                                  (-6, 10.0 ** (-6.0 / 20.0))):
            with self.subTest(target_db=target_db):
                gain = fixed_gain(guitar, backing, target_db)
                self.assertAlmostEqual(gain, equal_gain * factor, places=14)
                guitar64 = guitar.astype(np.float64)
                backing64 = backing.astype(np.float64)
                self.assertAlmostEqual(
                    rms(guitar64 * gain) / rms(backing64), factor,
                    places=12)
                actual_db = 20 * math.log10(
                    rms(guitar64 * gain) / rms(backing64))
                self.assertAlmostEqual(actual_db, target_db, places=11)
                matched = condition_mix(
                    'gain_matched', guitar, backing, gain)
                self.assertEqual(matched.dtype, np.float64)
                self.assertAlmostEqual(rms(matched), original_rms, places=12)
                for lag in LAGS:
                    shifted = condition_shifted_mix(
                        'gain_matched', rate, guitar, backing, lag, gain)
                    self.assertEqual(shifted.dtype, np.float64)
                    self.assertAlmostEqual(
                        rms(shifted), original_rms, places=12)
        self.assertEqual(fixed_gain(guitar, backing, 0),
                         level_metrics(guitar, backing)[1])
        self.assertAlmostEqual(
            fixed_gain(guitar, backing, -6),
            fixed_gain(guitar, backing, 0) * 10 ** (-6 / 20), places=14)
        for bad in (-3, 3, 6, -12, 0.5):
            with self.assertRaises(ValueError):
                fixed_gain(guitar, backing, bad)

        # Float levels above full scale remain unclipped at both fixed levels.
        loud_guitar = np.full((16, 2), 2.0, dtype=np.float64)
        loud_backing = np.full((16, 2), 4.0, dtype=np.float64)
        for target_db in TARGET_DBS:
            gain = fixed_gain(loud_guitar, loud_backing, target_db)
            matched = condition_mix(
                'gain_matched', loud_guitar, loud_backing, gain)
            self.assertEqual(matched.dtype, np.float64)
            self.assertGreater(float(matched.max()), 1.0)
            self.assertAlmostEqual(
                rms(matched), rms(original_mix(loud_guitar, loud_backing)),
                places=12)
        with self.assertRaises(ValueError):
            fixed_gain(np.zeros((8, 2)), np.ones((8, 2)), 0)

    def test_closed_15ms_boundaries_and_index_intersection(self):
        refs = [1000.0, 2000.0, 3000.0]
        base = [1015, 1984, 3000]
        shifted = {
            -50: [935, 1934, 2950],
            50: [1065, 2066, 3050],
        }
        flags = level_reference_flags(base, shifted, refs)
        self.assertEqual(flags['here'], [True, False, True])
        self.assertEqual(flags['shift_neg'], [True, False, True])
        self.assertEqual(flags['shift_pos'], [True, False, True])
        self.assertEqual(flags['orig_shift_neg'], [False, False, False])
        self.assertEqual(flags['orig_shift_pos'], [False, False, False])
        self.assertEqual(flags['changed_here_neg'],
                         [False, False, False])
        self.assertEqual(flags['changed_here_pos'],
                         [False, False, False])
        negative = summarize_level_flags(flags, -50)
        positive = summarize_level_flags(flags, 50)
        self.assertEqual(negative, {
            'n': 3, 'original_here': 2, 'original_shifted': 0,
            'changed_here': 0, 'changed_shifted': 2,
            'paired_moved': 2, 'paired_stayed': 0,
            'paired_both_directions': 2,
        })
        self.assertEqual(positive['changed_shifted'], 2)
        self.assertEqual(positive['paired_moved'], 2)
        self.assertEqual(positive['paired_both_directions'], 2)
        self.assertAlmostEqual(flags['here'][0], True)
        # 16 ms misses at each of the three windows; 15 ms is inclusive.
        shifted_16 = {-50: [934, 1950, 2950], 50: [1066, 2050, 3050]}
        flags_16 = level_reference_flags(
            [1016, 2000, 3000], shifted_16, [1000.0, 2000.0, 3000.0])
        self.assertEqual(flags_16['here'], [False, True, True])
        self.assertEqual(flags_16['shift_neg'], [False, True, True])
        self.assertEqual(flags_16['shift_pos'], [False, True, True])

        # Hits in +50 at one reference and -50 at another do not add.
        refs2 = [1000.0, 2000.0]
        base2 = [1000, 2000]
        shifted2 = {-50: [1950], 50: [1050]}
        flags2 = level_reference_flags(base2, shifted2, refs2)
        self.assertEqual(flags2['shift_neg'], [False, True])
        self.assertEqual(flags2['shift_pos'], [True, False])
        summary_neg = summarize_level_flags(flags2, -50)
        summary_pos = summarize_level_flags(flags2, 50)
        self.assertEqual(summary_neg['paired_moved'], 1)
        self.assertEqual(summary_pos['paired_moved'], 1)
        self.assertEqual(summary_neg['paired_both_directions'], 0)
        self.assertEqual(summary_pos['paired_both_directions'], 0)
        with self.assertRaises(ValueError):
            level_reference_flags(base2, {-50: [1000]}, refs2)
        with self.assertRaises(ValueError):
            summarize_level_flags(flags2, 0)

    def test_all_64_patterns_and_bidirectional_transitions(self):
        core = {
            'db0_here': [1, 1, 0, 0, 1],
            'db0_shift_neg': [1, 1, 1, 0, 1],
            'db0_shift_pos': [1, 1, 0, 0, 1],
            'dbm6_here': [1, 1, 1, 0, 0],
            'dbm6_shift_neg': [1, 0, 1, 0, 0],
            'dbm6_shift_pos': [1, 0, 1, 0, 0],
        }
        patterns = count_patterns(core)
        self.assertEqual(len(patterns), 64)
        self.assertEqual(sum(patterns.values()), 5)
        self.assertEqual(patterns['111111'], 1)
        self.assertEqual(patterns['111100'], 1)
        self.assertEqual(patterns['010111'], 1)
        self.assertEqual(patterns['000000'], 1)
        self.assertEqual(patterns['111000'], 1)
        changes = bidirectional_changes(core)
        self.assertEqual(changes, {
            'bidir_0db': 3, 'bidir_m6db': 2,
            'bidir_retained': 1, 'bidir_lost': 2,
            'bidir_gained': 1,
        })
        self.assertEqual(changes, bidirectional_changes_from_patterns(patterns))
        self.assertEqual(changes['bidir_retained'] +
                         changes['bidir_lost'], changes['bidir_0db'])
        self.assertEqual(changes['bidir_retained'] +
                         changes['bidir_gained'], changes['bidir_m6db'])
        with self.assertRaises(ValueError):
            count_patterns({**core, 'db0_here': [1]})
        with self.assertRaises(ValueError):
            bidirectional_changes({**core, 'db0_here': [1]})

    def test_original_level_baseline_64_rows_verify_and_mismatch_rejected(self):
        archived = _synthetic_archived_rows()
        zero_rows = _zero_rows_from_archived(archived)
        self.assertEqual(len(zero_rows), 64)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            baseline = directory / 'level_motion.csv'
            all_rows = archived + [{
                **archived[0], 'condition': 'original', 'source': 'guitar',
            }]
            with baseline.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=LEVEL_MOTION_FIELDS)
                writer.writeheader()
                writer.writerows(all_rows)
            self.assertEqual(
                verify_zero_db_baseline(zero_rows, baseline), 64)

            mutated = copy.deepcopy(zero_rows)
            mutated[0]['changed_shifted'] += 1
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(mutated, baseline)
            mutated = copy.deepcopy(zero_rows)
            mutated[0]['actual_gain'] += 0.1
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(mutated, baseline)
            mutated = copy.deepcopy(zero_rows)
            mutated[0]['original_relative_db'] += 1e-12
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(mutated, baseline)
            mutated = copy.deepcopy(zero_rows)
            mutated.pop()
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(mutated, baseline)
            bad_columns = directory / 'bad.csv'
            with bad_columns.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['song'])
                writer.writeheader()
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(zero_rows, bad_columns)
            short_baseline = directory / 'short.csv'
            with short_baseline.open('w', encoding='utf-8-sig',
                                     newline='') as handle:
                writer = csv.DictWriter(handle,
                                        fieldnames=LEVEL_MOTION_FIELDS)
                writer.writeheader()
                writer.writerows(archived[:-1])
            with self.assertRaises(ValueError):
                verify_zero_db_baseline(zero_rows, short_baseline)

    def test_existing_or_non_csv_outputs_are_rejected_without_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            existing_summary = directory / 'existing.csv'
            existing_summary.write_text('keep', encoding='utf-8')
            new_refs = directory / 'new-refs.csv'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'c.npz',
                    directory / 't.npz', existing_summary, new_refs)
            self.assertEqual(existing_summary.read_text(encoding='utf-8'),
                             'keep')
            self.assertFalse(new_refs.exists())

            existing_refs = directory / 'existing-refs.csv'
            existing_refs.write_text('keep-refs', encoding='utf-8')
            new_summary = directory / 'new-summary.csv'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'c.npz',
                    directory / 't.npz', new_summary, existing_refs)
            self.assertFalse(new_summary.exists())
            self.assertEqual(existing_refs.read_text(encoding='utf-8'),
                             'keep-refs')

            wrong_output = directory / 'output.txt'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'c.npz',
                    directory / 't.npz', wrong_output, new_refs)
            self.assertFalse(wrong_output.exists())
            self.assertFalse(new_refs.exists())

            wrong_refs = directory / 'refs.txt'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'c.npz',
                    directory / 't.npz', new_summary, wrong_refs)
            self.assertFalse(new_summary.exists())
            self.assertFalse(wrong_refs.exists())

            same = directory / 'same.csv'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'c.npz',
                    directory / 't.npz', same, same)
            self.assertFalse(same.exists())

    def test_run_grid_references_and_explicit_gain_arguments(self):
        corpus = [
            (title, 1000,
             np.full((6000, 2), 0.1 * (index + 1), dtype=np.float32),
             np.full((6000, 2), 0.2 * (index + 1), dtype=np.float32),
             b'midi')
            for index, title in enumerate(TITLES)
        ]
        guitar_refs = [1000.0, 2000.0, 3000.0, 4000.0]
        backing_refs = [1500.0, 2500.0, 3500.0, 4500.0]
        pick_map = {
            'frame': [1000, 1050, 1500, 1950, 2050, 3000, 4000],
            'displaced': [1015, 1500, 2000, 2050, 3050, 3550, 4500],
            'teacher': [1000, 1500, 2000, 3000, 3500, 4000, 4500],
            'muted_negative': [950, 1500, 2450, 2500, 3990, 4500],
        }
        real_mix = fixed_level.condition_mix
        real_shift = fixed_level.condition_shifted_mix
        mix_calls = []
        shift_calls = []

        def spy_mix(condition, guitar, backing, gain=None):
            mix_calls.append((condition, gain))
            return real_mix(condition, guitar, backing, gain)

        def spy_shift(condition, rate, guitar, backing, lag_ms, gain=None):
            shift_calls.append((condition, lag_ms, gain))
            return real_shift(condition, rate, guitar, backing, lag_ms, gain)

        def fake_frame_paths(pcm, rate, models):
            return {name: list(picks) for name, picks in pick_map.items()}

        def fake_controls(path):
            return {'frame': object(), 'displaced': object()}

        def fake_named(path, names):
            return {name: object() for name in names}

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            output = directory / 'fixed_level.csv'
            refs_output = directory / 'references.csv'
            with patch.object(fixed_level, 'external', return_value=corpus), \
                    patch.object(fixed_level, 'flux_path',
                                 return_value=[]), \
                    patch.object(fixed_level, 'references',
                                 return_value=(guitar_refs, backing_refs)), \
                    patch.object(fixed_level, 'frame_paths',
                                 side_effect=fake_frame_paths), \
                    patch.object(fixed_level, 'load_weights',
                                 side_effect=fake_controls), \
                    patch.object(fixed_level, 'load_named_weights',
                                 side_effect=fake_named), \
                    patch.object(fixed_level, 'condition_mix',
                                 side_effect=spy_mix), \
                    patch.object(fixed_level, 'condition_shifted_mix',
                                 side_effect=spy_shift), \
                    patch.object(fixed_level, 'verify_zero_db_baseline',
                                 return_value=64) as verify:
                rows = run('dummy.tar.gz', directory / 'controls.npz',
                           directory / 'teacher.npz', output, refs_output)
                verify.assert_called_once()
                baseline_arg = verify.call_args.args[0]
                self.assertEqual(len(baseline_arg), 128)
            self.assertTrue(output.exists())
            self.assertTrue(refs_output.exists())

            with output.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), FIELDS)
                csv_rows = list(reader)
            self.assertEqual(len(csv_rows), 128)
            self.assertEqual(len(rows), 128)
            self.assertEqual(list(rows[0]), list(FIELDS))
            keys = {(row['song'], row['method'], row['group'],
                     row['target_db'], row['lag_ms']) for row in rows}
            expected_keys = {
                (song, method, group, target_db, lag_ms)
                for song in TITLES for method in METHODS
                for group in ('guitar_unique', 'backing_unique')
                for target_db in TARGET_DBS for lag_ms in LAGS
            }
            self.assertEqual(keys, expected_keys)
            self.assertEqual(len(keys), 128)
            self.assertEqual(len(PATTERN_FIELDS), 64)
            self.assertEqual(len(PATTERN_BITS), 64)
            self.assertEqual(sum(row['target_db'] == 0 for row in rows), 64)
            self.assertEqual(sum(row['target_db'] == -6 for row in rows), 64)

            expected_gain_0 = 2.0
            expected_gain_m6 = 2.0 * 10 ** (-6 / 20)
            for row in rows:
                self.assertEqual(row['n'], 4)
                self.assertEqual(sum(int(row[field])
                                     for field in PATTERN_FIELDS), 4)
                self.assertAlmostEqual(row['original_relative_db'],
                                       20 * math.log10(0.5), places=10)
                expected_gain = (expected_gain_0 if row['target_db'] == 0
                                 else expected_gain_m6)
                self.assertAlmostEqual(row['actual_gain'], expected_gain,
                                       places=12)
                self.assertAlmostEqual(
                    row['actual_relative_db'], row['target_db'], places=9)
                self.assertIn(row['paired_both_directions'],
                              (row['bidir_0db'], row['bidir_m6db']))
                for field in COUNT_FIELDS + PAIR_FIELDS:
                    self.assertGreaterEqual(int(row[field]), 0)
                    self.assertLessEqual(int(row[field]), 4)
                for field in PATTERN_FIELDS:
                    self.assertGreaterEqual(int(row[field]), 0)

            with refs_output.open(encoding='utf-8-sig',
                                  newline='') as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), REFERENCE_FIELDS)
                reference_rows = list(reader)
            self.assertEqual(len(reference_rows), 128)
            ref_groups = {}
            for row in reference_rows:
                ref_groups.setdefault(
                    (row['song'], row['method'], row['group']), []).append(row)
            self.assertEqual(len(ref_groups), 32)
            for (song, method, group), group_rows in ref_groups.items():
                group_rows.sort(key=lambda row: int(row['index']))
                self.assertEqual([int(row['index']) for row in group_rows],
                                 [0, 1, 2, 3])
                expected_times = (guitar_refs if group == 'guitar_unique'
                                  else backing_refs)
                self.assertEqual([float(row['t']) for row in group_rows],
                                 expected_times)
                for row in group_rows:
                    for field in CORE_FLAG_FIELDS:
                        self.assertIn(row[field], ('0', '1'))

        # Both level branches were called with explicit gain, 0 and -6 dB.
        self.assertEqual(len(mix_calls), 8)
        self.assertEqual(len(shift_calls), 16)
        self.assertTrue(all(condition == 'gain_matched'
                            for condition, _ in mix_calls))
        self.assertTrue(all(condition == 'gain_matched'
                            for condition, _, _ in shift_calls))
        self.assertTrue(all(gain is not None for _, gain in mix_calls))
        self.assertTrue(all(gain is not None
                            for _, _, gain in shift_calls))
        for _, gain in mix_calls:
            self.assertTrue(
                math.isclose(gain, expected_gain_0, rel_tol=1e-12) or
                math.isclose(gain, expected_gain_m6, rel_tol=1e-12))
        for _, _, gain in shift_calls:
            self.assertTrue(
                math.isclose(gain, expected_gain_0, rel_tol=1e-12) or
                math.isclose(gain, expected_gain_m6, rel_tol=1e-12))

    def test_reference_aggregation_detects_summary_tampering(self):
        # Minimal two-reference fixture with distinct core flags at both levels.
        flags_by_db = {
            0: {
                'here': [True, True],
                'shift_neg': [True, False],
                'shift_pos': [True, True],
                'orig_shift_neg': [False, False],
                'orig_shift_pos': [False, False],
                'changed_here_neg': [False, False],
                'changed_here_pos': [False, False],
            },
            -6: {
                'here': [True, True],
                'shift_neg': [True, True],
                'shift_pos': [True, False],
                'orig_shift_neg': [False, False],
                'orig_shift_pos': [False, False],
                'changed_here_neg': [False, False],
                'changed_here_pos': [False, False],
            },
        }
        reference_rows = reference_rows_for_group(
            'armygeddon', 'teacher', 'guitar_unique',
            [1000.0, 2000.0], flags_by_db)
        self.assertEqual(len(reference_rows), 2)
        self.assertEqual(list(reference_rows[0]), list(REFERENCE_FIELDS))
        core = {
            'db0_here': [1, 1], 'db0_shift_neg': [1, 0],
            'db0_shift_pos': [1, 1], 'dbm6_here': [1, 1],
            'dbm6_shift_neg': [1, 1], 'dbm6_shift_pos': [1, 0],
        }
        patterns = count_patterns(core)
        transitions = bidirectional_changes(core)
        rows = []
        for target_db in TARGET_DBS:
            for lag_ms in LAGS:
                counts = summarize_level_flags(
                    flags_by_db[target_db], lag_ms)
                row = {
                    'song': 'armygeddon', 'method': 'teacher',
                    'group': 'guitar_unique', 'target_db': target_db,
                    'lag_ms': lag_ms, 'original_relative_db': -5.5,
                    'actual_gain': 1.5, 'actual_relative_db': -5.5 + target_db,
                }
                row.update(counts)
                row.update(transitions)
                row.update({f'pattern_{bits}': patterns[bits]
                            for bits in PATTERN_BITS})
                rows.append(row)
        verify_reference_aggregation(rows, reference_rows)
        tampered = copy.deepcopy(rows)
        tampered[0]['paired_both_directions'] += 1
        with self.assertRaises(ValueError):
            verify_reference_aggregation(tampered, reference_rows)
        tampered = copy.deepcopy(rows)
        tampered[1]['pattern_111111'] += 1
        with self.assertRaises(ValueError):
            verify_reference_aggregation(tampered, reference_rows)
        tampered = copy.deepcopy(rows)
        tampered[2]['bidir_retained'] += 1
        with self.assertRaises(ValueError):
            verify_reference_aggregation(tampered, reference_rows)


if __name__ == '__main__':
    unittest.main()
