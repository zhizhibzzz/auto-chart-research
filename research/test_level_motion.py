"""Synthetic tests for level matching, silence rejection and boundaries."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import level_motion
from common_motion import compare_references, trim_references
from external_motion import FIELDS as MOTION_FIELDS, METHODS
from level_motion import (CONDITIONS, FIELDS, condition_mix,
                          condition_shifted_mix, level_metrics, rms, run,
                          verify_original_baseline)
from reproduce import write_csv
from stem_motion import LAGS, shifted_mix


class LevelMotionTests(unittest.TestCase):
    def test_original_formula_and_gain_matching_restore_mix_rms(self):
        rate = 8000
        t = np.arange(rate, dtype=np.float64) / rate
        guitar = np.column_stack((
            0.08 * np.sin(2 * np.pi * 220 * t),
            0.06 * np.cos(2 * np.pi * 330 * t),
        ))
        backing = np.column_stack((
            0.25 * np.sin(2 * np.pi * 110 * t),
            0.20 * np.sin(2 * np.pi * 440 * t),
        ))
        original = condition_mix('original', guitar, backing)
        np.testing.assert_array_equal(original, (guitar + backing) * .5)

        relative_db, gain = level_metrics(guitar, backing)
        self.assertAlmostEqual(
            relative_db, 20 * np.log10(rms(guitar) / rms(backing)), places=12)
        self.assertAlmostEqual(gain, rms(backing) / rms(guitar), places=12)
        self.assertAlmostEqual(rms(guitar * gain), rms(backing), places=12)

        matched = condition_mix('gain_matched', guitar, backing, gain)
        self.assertEqual(matched.dtype, np.float64)
        self.assertAlmostEqual(rms(matched), rms(original), places=12)
        for lag in LAGS:
            shifted = condition_shifted_mix(
                'gain_matched', rate, guitar, backing, lag, gain)
            self.assertEqual(shifted.dtype, np.float64)
            self.assertAlmostEqual(rms(shifted), rms(original), places=12)
            original_shifted = condition_shifted_mix(
                'original', rate, guitar, backing, lag)
            np.testing.assert_array_equal(
                original_shifted,
                shifted_mix(rate, guitar, backing, 'guitar', lag))

    def test_float_levels_are_not_clipped(self):
        guitar = np.full((16, 2), 2.0, dtype=np.float64)
        backing = np.full((16, 2), 4.0, dtype=np.float64)
        original = condition_mix('original', guitar, backing)
        matched = condition_mix('gain_matched', guitar, backing)
        self.assertGreater(original.max(), 1.0)
        self.assertGreater(matched.max(), 1.0)
        self.assertEqual(matched.dtype, np.float64)
        self.assertAlmostEqual(rms(matched), rms(original), places=12)

    def test_silent_or_invalid_audio_is_rejected(self):
        silent = np.zeros((64, 2), dtype=np.float64)
        loud = np.ones((64, 2), dtype=np.float64)
        for guitar, backing in ((silent, loud), (loud, silent),
                                (silent, silent)):
            with self.subTest(case='stem silent'):
                with self.assertRaises(ValueError):
                    level_metrics(guitar, backing)
                with self.assertRaises(ValueError):
                    condition_mix('gain_matched', guitar, backing)
        # Nonzero stems can still cancel to a silent common mix.
        with self.assertRaises(ValueError):
            condition_mix('gain_matched', loud, -loud)
        for bad in (np.zeros((0, 2)), np.full((4, 2), np.nan),
                    np.full((4, 2), np.inf)):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    rms(bad)

    def test_shift_lag_boundaries_and_condition_validation(self):
        rate = 1000
        guitar = np.zeros((300, 2), dtype=np.float64)
        guitar[100] = 1.0
        backing = np.zeros_like(guitar)
        positive = condition_shifted_mix(
            'original', rate, guitar, backing, 50)
        negative = condition_shifted_mix(
            'original', rate, guitar, backing, -50)
        np.testing.assert_array_equal(np.flatnonzero(positive[:, 0]), [150])
        np.testing.assert_array_equal(np.flatnonzero(negative[:, 0]), [50])
        self.assertEqual(positive[150, 0], 0.5)
        self.assertEqual(negative[50, 0], 0.5)
        with self.assertRaises(ValueError):
            condition_mix('unknown', guitar, backing)
        with self.assertRaises(ValueError):
            condition_shifted_mix('unknown', rate, guitar, backing, 50)

    def test_common_reference_trim_and_tolerance_boundaries(self):
        self.assertEqual(
            trim_references([999, 1000, 1500, 2999, 3000, 4000], 4000),
            [1000.0, 1500.0, 2999.0])
        result = compare_references(
            [1015, 1066], [1065, 1115],
            [1000, 1050], 50, tolerance_ms=15)
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['original_here'], 1)
        self.assertEqual(result['original_shifted'], 0)
        self.assertEqual(result['changed_here'], 1)
        self.assertEqual(result['changed_shifted'], 2)
        self.assertEqual(result['paired_moved'], 1)

    def test_existing_or_non_csv_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            existing = directory / 'existing.csv'
            existing.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'controls.npz',
                    directory / 'teacher.npz', existing)
            self.assertEqual(existing.read_text(encoding='utf-8'), 'keep')
            wrong = directory / 'output.txt'
            with self.assertRaises(FileExistsError):
                run(directory / 'missing.tar.gz', directory / 'controls.npz',
                    directory / 'teacher.npz', wrong)
            self.assertFalse(wrong.exists())

    def _synthetic_archive_rows(self):
        songs = ('armygeddon', 'chaos_god',
                 'internal_degeneration', 'mutilated_mime')
        groups = ('guitar_unique', 'backing_unique')
        rows = []
        for song in songs:
            for method in METHODS:
                for group in groups:
                    for lag in LAGS:
                        rows.append({
                            'song': song, 'method': method,
                            'group': group, 'source': 'guitar',
                            'lag_ms': lag, 'n': 2, 'original_here': 1,
                            'original_shifted': 1 if lag > 0 else 0,
                            'changed_here': 1,
                            'changed_shifted': 2 if lag > 0 else 1,
                            'paired_moved': 1, 'paired_stayed': 1,
                            'paired_both_directions': 1,
                        })
        return rows

    def test_original_level_96_rows_verify_and_mismatch_is_rejected(self):
        archived = self._synthetic_archive_rows()
        new_rows = []
        for archived_row in archived:
            key = {name: archived_row[name]
                   for name in ('song', 'method', 'group')}
            if archived_row['lag_ms'] == LAGS[0]:
                new_rows.append({
                    **key, 'condition': 'original', 'source': 'original',
                    'lag_ms': 0, 'n': 2, 'original_here': 1,
                    'original_shifted': 1, 'changed_here': 1,
                    'changed_shifted': 1, 'paired_moved': 1,
                    'paired_stayed': 1, 'paired_both_directions': 1,
                })
            new_rows.append({
                **key, 'condition': 'original', 'source': 'guitar',
                'lag_ms': archived_row['lag_ms'],
                'n': archived_row['n'],
                'original_here': archived_row['original_here'],
                'original_shifted': archived_row['original_shifted'],
                'changed_here': archived_row['changed_here'],
                'changed_shifted': archived_row['changed_shifted'],
                'paired_moved': archived_row['paired_moved'],
                'paired_stayed': archived_row['paired_stayed'],
                'paired_both_directions':
                    archived_row['paired_both_directions'],
            })
        self.assertEqual(len(new_rows), 96)
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / 'external_motion.csv'
            write_csv(baseline, archived)
            self.assertEqual(
                verify_original_baseline(new_rows, baseline), 96)
            new_rows[1]['changed_shifted'] += 1
            with self.assertRaises(ValueError):
                verify_original_baseline(new_rows, baseline)

    def test_run_rows_columns_conditions_and_symmetric_pairs(self):
        titles = ('armygeddon', 'chaos_god',
                  'internal_degeneration', 'mutilated_mime')
        corpus = [
            (title, 1000,
             np.full((6000, 2), 0.1 * (i + 1), dtype=np.float32),
             np.full((6000, 2), 0.2 * (i + 1), dtype=np.float32),
             b'midi')
            for i, title in enumerate(titles)
        ]

        def fake_frame_paths(pcm, rate, models):
            return {name: [1000, 2000, 3000, 4000]
                    for name in METHODS}

        def fake_controls(path):
            return {'frame': object(), 'displaced': object()}

        def fake_named(path, names):
            return {name: object() for name in names}

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            output = directory / 'level_motion.csv'
            with patch.object(level_motion, 'external',
                              return_value=corpus), \
                    patch.object(level_motion, 'flux_path',
                                 return_value=[]), \
                    patch.object(level_motion, 'references',
                                 return_value=(
                                     [1000, 2000, 3000, 4000],
                                     [1500, 2500, 3500, 4500])), \
                    patch.object(level_motion, 'frame_paths',
                                 side_effect=fake_frame_paths), \
                    patch.object(level_motion, 'load_weights',
                                 side_effect=fake_controls), \
                    patch.object(level_motion, 'load_named_weights',
                                 side_effect=fake_named), \
                    patch.object(level_motion, 'verify_original_baseline',
                                 return_value=96) as verify:
                rows = run('dummy.tar.gz', directory / 'controls.npz',
                           directory / 'teacher.npz', output)
                verify.assert_called_once()
            self.assertTrue(output.exists())

        self.assertEqual(len(rows), 192)
        self.assertEqual(list(rows[0]), list(FIELDS))
        keys = {(row['song'], row['condition'], row['method'],
                 row['group'], row['source'], row['lag_ms'])
                for row in rows}
        self.assertEqual(len(keys), 192)
        for condition in CONDITIONS:
            subset = [row for row in rows if row['condition'] == condition]
            self.assertEqual(len(subset), 96)
            self.assertEqual(
                sum(row['source'] == 'original' for row in subset), 32)
            self.assertEqual(
                sum(row['source'] == 'guitar' for row in subset), 64)
        by_key = {}
        for row in rows:
            self.assertAlmostEqual(row['original_relative_db'],
                                   20 * np.log10(0.5), places=10)
            self.assertAlmostEqual(row['guitar_gain'], 2.0, places=12)
            key = (row['song'], row['condition'], row['method'],
                   row['group'])
            by_key.setdefault(key, []).append(row)
        self.assertEqual(len(by_key), 64)
        for group_rows in by_key.values():
            self.assertEqual(
                {row['source'] for row in group_rows}, {'original', 'guitar'})
            self.assertEqual(
                sorted(row['lag_ms'] for row in group_rows), [-50, 0, 50])
            paired = {row['paired_both_directions'] for row in group_rows}
            self.assertEqual(len(paired), 1)
            self.assertTrue(all(row['n'] == 4 for row in group_rows))

        # MOTION_FIELDS remains the archived column contract reused by output.
        self.assertTrue(set(MOTION_FIELDS) <= set(FIELDS))


if __name__ == '__main__':
    unittest.main()
