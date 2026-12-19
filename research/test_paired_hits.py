"""Unit tests for paired_hits boundaries, set identities, and ring shifts."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import paired_hits as ph


class BoundaryTests(unittest.TestCase):
    def test_tolerance_is_inclusive_and_symmetric(self):
        self.assertEqual(ph.matched_reference_indices([125], [100], 25), {0})
        self.assertEqual(ph.matched_reference_indices([75], [100], 25), {0})
        self.assertEqual(ph.matched_reference_indices([125.001], [100], 25), set())
        self.assertEqual(ph.matched_reference_indices([74.999], [100], 25), set())
        self.assertEqual(ph.matched_reference_indices([100], [100], 0), {0})
        self.assertEqual(ph.matched_reference_indices([100.001], [100], 0), set())

    def test_empty_and_multiple_matches(self):
        self.assertEqual(ph.matched_reference_indices([], [100], 25), set())
        self.assertEqual(ph.matched_reference_indices([100], [], 25), set())
        self.assertEqual(
            ph.matched_reference_indices([100, 250], [125, 225], 25),
            {0, 1})
        with self.assertRaises(ValueError):
            ph.matched_reference_indices([5], [0, 10], 10)
        with self.assertRaises(ValueError):
            ph.matched_reference_indices([0, 10], [5], 10)

    def test_point_gap_count_and_order(self):
        ph.validate_points([0, 100, 200], 'ok', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_points([0, 99.999, 200], 'gap', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_points([0, 100], 'count', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_points([0, 200, 100], 'unsorted', expected=3)

    def test_saved_input_order_and_gap(self):
        ph.validate_ordered([0, 1, 2], [0, 100, 200], 'ok', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_ordered([0, 2, 1], [0, 100, 200], 'order', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_ordered([0, 1], [0, 100], 'count', expected=3)
        with self.assertRaises(ValueError):
            ph.validate_ordered([0, 1, 2], [0, 99, 200], 'gap', expected=3)


class IdentityTests(unittest.TestCase):
    def test_paired_set_identities_and_net_change(self):
        full = {0, 1, 2, 3}
        muted = {2, 3, 4}
        counts = ph.paired_counts(full, muted, 5)
        self.assertEqual(counts, {
            'full': 4, 'muted': 3, 'kept': 2, 'lost': 2,
            'gained': 1, 'reference': 5,
        })
        self.assertEqual(counts['full'], counts['kept'] + counts['lost'])
        self.assertEqual(counts['muted'], counts['kept'] + counts['gained'])
        self.assertEqual(counts['muted'] - counts['full'],
                         counts['gained'] - counts['lost'])
        self.assertEqual(len(full | muted),
                         counts['kept'] + counts['lost'] + counts['gained'])

    def test_paired_rejects_out_of_range_indices(self):
        with self.assertRaises(ValueError):
            ph.paired_counts({0}, {1}, 1)
        with self.assertRaises(ValueError):
            ph.paired_counts(set(), {0}, 0)

    def test_net_change_can_be_zero_with_churn(self):
        counts = ph.paired_counts({0, 1}, {1, 2}, 3)
        self.assertEqual(counts['muted'] - counts['full'], 0)
        self.assertEqual(counts['kept'], 1)
        self.assertEqual(counts['lost'], 1)
        self.assertEqual(counts['gained'], 1)


class CircularShiftTests(unittest.TestCase):
    def test_wrap_and_linear_sort(self):
        shifted = ph.circular_shift([1000, 3000, 9000], 2500, 10000)
        np.testing.assert_allclose(shifted, [1500, 3500, 5500])
        self.assertTrue(np.all(np.diff(shifted) >= 0))
        np.testing.assert_allclose(
            ph.circular_shift([1000, 3000, 9000], 10000, 10000),
            [1000, 3000, 9000])

    def test_null_offsets_seed_range_and_shared_draws(self):
        duration = 100000.0
        offsets = ph.null_offsets(duration)
        self.assertEqual(len(offsets), 200)
        self.assertTrue(np.all(offsets >= 5000.0))
        self.assertTrue(np.all(offsets <= duration - 5000.0))
        np.testing.assert_array_equal(offsets, ph.null_offsets(duration))
        self.assertEqual(ph.NULL_SEED, 20261218)
        with self.assertRaises(ValueError):
            ph.null_offsets(10000.0)
        with self.assertRaises(ValueError):
            ph.null_offsets(duration, count=0)

    def test_circular_shift_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            ph.circular_shift([0], 1, 0)
        with self.assertRaises(ValueError):
            ph.circular_shift([0], np.nan, 100)

    def test_null_summary_percentiles(self):
        summary = ph.null_summary(np.arange(200))
        self.assertAlmostEqual(summary['null_mean'], 99.5)
        self.assertAlmostEqual(summary['null_p05'], 9.95)
        self.assertAlmostEqual(summary['null_p95'], 189.05)
        with self.assertRaises(ValueError):
            ph.null_summary([])

    def test_write_new_csv_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'paired.csv'
            row = {
                'method': 'flux', 'reference_group': 'guitar',
                'full': 1, 'muted': 0, 'kept': 0, 'lost': 1,
                'gained': 0, 'reference': 2, 'null_mean': 0.5,
                'null_p05': 0.0, 'null_p95': 1.0,
            }
            ph.write_new_csv(output, [row])
            original = output.read_bytes()
            self.assertTrue(original.startswith(b'\xef\xbb\xbf'))
            with output.open(encoding='utf-8-sig', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['method'], 'flux')
            with self.assertRaises(FileExistsError):
                ph.write_new_csv(output, [row])
            self.assertEqual(output.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
