"""Synthetic boundary, intersection and protocol tests for external_motion."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import external_motion
from external_motion import FIELDS, METHODS, paired_both_directions, run


class ExternalMotionTests(unittest.TestCase):
    def test_paired_both_directions_uses_index_intersection(self):
        refs = [1000, 1500, 2000, 2500, 3000]
        original = [1000, 1500, 2000, 2500]
        changed_positive = [1050, 1550, 2550, 3050]
        changed_negative = [950, 1950, 2450, 2950]
        # Original hits indices 0..3; +50 hits 0,1,3,4; -50 hits 0,2,3,4.
        # Only indices 0 and 3 satisfy all three conditions.
        self.assertEqual(
            paired_both_directions(
                original, changed_positive, changed_negative, refs),
            2)
        # Forward-only and reverse-only hits on different indices do not add.
        self.assertEqual(
            paired_both_directions(
                [1000, 1500], [1050], [1450], [1000, 1500]),
            0)

    def test_paired_both_directions_tolerance_is_closed_at_15ms(self):
        refs = [1000]
        cases = (
            ('exact', [1000], [1050], [950], 1),
            ('original +15', [1015], [1050], [950], 1),
            ('original +16', [1016], [1050], [950], 0),
            ('original -15', [985], [1050], [950], 1),
            ('original -16', [984], [1050], [950], 0),
            ('forward +15', [1000], [1065], [950], 1),
            ('forward +16', [1000], [1066], [950], 0),
            ('forward -15', [1000], [1035], [950], 1),
            ('forward -16', [1000], [1034], [950], 0),
            ('reverse +15', [1000], [1050], [965], 1),
            ('reverse +16', [1000], [1050], [966], 0),
            ('reverse -15', [1000], [1050], [935], 1),
            ('reverse -16', [1000], [1050], [934], 0),
            ('missing original', [], [1050], [950], 0),
            ('missing forward', [1000], [], [950], 0),
            ('missing reverse', [1000], [1050], [], 0),
        )
        for label, original, positive, negative, expected in cases:
            with self.subTest(label=label):
                self.assertEqual(
                    paired_both_directions(
                        original, positive, negative, refs),
                    expected)

    def test_multiple_picks_near_one_reference_count_once(self):
        refs = [1000, 2000]
        original = [990, 1010]
        changed_positive = [1035, 1065, 2050]
        changed_negative = [935, 965, 1950]
        self.assertEqual(
            paired_both_directions(
                original, changed_positive, changed_negative, refs),
            1)

    def test_run_rows_columns_denominator_and_direction_symmetry(self):
        corpus = [
            (title, 1000, np.zeros((4000, 2)), np.zeros((4000, 2)), b'midi')
            for title in (
                'armygeddon', 'chaos_god',
                'internal_degeneration', 'mutilated_mime')
        ]

        def fake_frame_paths(pcm, rate, models):
            if isinstance(pcm, tuple) and pcm[0] == 'changed':
                picks = [1050] if pcm[2] == 50 else [950]
            else:
                picks = [1000]
            return {name: list(picks) for name in METHODS}

        def fake_shifted_mix(rate, guitar, backing, source, lag_ms):
            return ('changed', source, lag_ms)

        def fake_controls(path):
            return {'frame': object(), 'displaced': object()}

        def fake_named(path, names):
            return {name: object() for name in names}

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            output = directory/'external_motion.csv'
            with patch.object(external_motion, 'external',
                              return_value=corpus), \
                    patch.object(external_motion, 'flux_path',
                                 return_value=[]), \
                    patch.object(external_motion, 'references',
                                 return_value=([1000, 1500], [1000, 1500])), \
                    patch.object(external_motion, 'frame_paths',
                                 side_effect=fake_frame_paths), \
                    patch.object(external_motion, 'shifted_mix',
                                 side_effect=fake_shifted_mix), \
                    patch.object(external_motion, 'load_weights',
                                 side_effect=fake_controls), \
                    patch.object(external_motion, 'load_named_weights',
                                 side_effect=fake_named):
                rows = run('dummy.tar.gz', directory/'controls.npz',
                           directory/'teacher.npz', output)
            self.assertTrue(output.exists())

        self.assertEqual(len(rows), 192)
        self.assertEqual(list(rows[0]), list(FIELDS))
        keys = {(row['song'], row['method'], row['group'],
                 row['source'], row['lag_ms']) for row in rows}
        self.assertEqual(len(keys), 192)
        denominators = {}
        for row in rows:
            key = (row['song'], row['group'])
            denominators.setdefault(key, set()).add(row['n'])
            self.assertEqual(row['n'], 2)
            self.assertEqual(row['paired_both_directions'], 1)
            self.assertLessEqual(row['paired_both_directions'],
                                 row['original_here'])
            self.assertLessEqual(row['paired_both_directions'],
                                 row['changed_shifted'])
        self.assertTrue(all(len(values) == 1
                            for values in denominators.values()))
        by_pair = {}
        for row in rows:
            key = (row['song'], row['method'], row['group'], row['source'])
            by_pair.setdefault(key, {})[row['lag_ms']] = row
        self.assertEqual(len(by_pair), 96)
        for pair in by_pair.values():
            self.assertEqual(set(pair), {-50, 50})
            self.assertEqual(pair[-50]['paired_both_directions'],
                             pair[50]['paired_both_directions'])

    def test_existing_or_non_csv_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            existing = directory/'existing.csv'
            existing.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                run(directory/'missing.tar.gz', directory/'controls.npz',
                    directory/'teacher.npz', existing)
            self.assertEqual(existing.read_text(encoding='utf-8'), 'keep')
            wrong_suffix = directory/'output.txt'
            with self.assertRaises(FileExistsError):
                run(directory/'missing.tar.gz', directory/'controls.npz',
                    directory/'teacher.npz', wrong_suffix)
            self.assertFalse(wrong_suffix.exists())


if __name__ == '__main__':
    unittest.main()
