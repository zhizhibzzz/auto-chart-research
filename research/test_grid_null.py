"""Unit tests for the exhaustive 10 ms grid-null audit."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import grid_null as gn
from onsets import matches


class GridSetupTests(unittest.TestCase):
    def test_duration_rounds_up_to_10ms(self):
        self.assertEqual(gn.grid_length_ms(143679.16099773243), 143680)
        self.assertEqual(gn.grid_length_ms(143680.0), 143680)
        self.assertEqual(gn.grid_length_ms(143680.001), 143690)
        self.assertEqual(gn.grid_length_ms(10), 10)
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                gn.grid_length_ms(bad)

    def test_closed_offsets_include_both_endpoints(self):
        offsets = gn.grid_offsets(143680)
        self.assertEqual(len(offsets), 13369)
        self.assertEqual(int(offsets[0]), 5000)
        self.assertEqual(int(offsets[-1]), 138680)
        np.testing.assert_array_equal(offsets, np.arange(5000, 138681, 10))
        self.assertTrue(np.all(offsets % gn.GRID_MS == 0))

    def test_offsets_reject_invalid_ranges_and_alignment(self):
        with self.assertRaises(ValueError):
            gn.grid_offsets(10000)
        with self.assertRaises(ValueError):
            gn.grid_offsets(143675)
        with self.assertRaises(ValueError):
            gn.grid_offsets(143680, margin_ms=5005)
        with self.assertRaises(ValueError):
            gn.grid_offsets(143680, step_ms=0)
        with self.assertRaises(ValueError):
            gn.grid_offsets(143680.5)


class RingValidationTests(unittest.TestCase):
    def test_accepts_strict_gaps_above_50(self):
        points = gn.validate_ring_points([100, 151, 300], 'ok', 1000)
        np.testing.assert_array_equal(points, [100, 151, 300])
        np.testing.assert_array_equal(
            gn.validate_ring_points([], 'empty', 1000), [])

    def test_rejects_linear_gap_at_most_50(self):
        with self.assertRaises(ValueError):
            gn.validate_ring_points([100, 150, 300], 'gap50', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([100, 149.999, 300], 'gap49.999', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([300, 100, 200], 'unsorted', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([100, 100, 300], 'duplicate', 1000)

    def test_rejects_wrap_gap_at_most_50(self):
        with self.assertRaises(ValueError):
            gn.validate_ring_points([10, 960], 'wrap50', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([10, 961], 'wrap49', 1000)
        gn.validate_ring_points([10, 959], 'wrap51', 1000)

    def test_rejects_invalid_shape_finiteness_and_range(self):
        with self.assertRaises(ValueError):
            gn.validate_ring_points([[100]], 'dim', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([100, np.nan, 300], 'nan', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([-1, 100, 300], 'negative', 1000)
        with self.assertRaises(ValueError):
            gn.validate_ring_points([100, 300, 1000], 'length', 1000)

    def test_grid_counts_rejects_bad_full_or_reference_gaps(self):
        full = [100, 400, 700]
        reference = [200, 625, 875]
        offsets = np.array([500])
        with self.assertRaises(ValueError):
            gn.grid_hit_counts([100, 150, 300], reference, 1000, offsets)
        with self.assertRaises(ValueError):
            gn.grid_hit_counts(full, [10, 960], 1000, offsets)


class GridCountTests(unittest.TestCase):
    def setUp(self):
        self.length = 1000
        self.full = [100, 400, 700]
        self.reference = [200, 625, 875]

    def test_inclusive_boundaries_and_wraparound(self):
        offsets = np.array([500, 510, 520, 490, 480, 470])
        counts = gn.grid_hit_counts(
            self.full, self.reference, self.length, offsets, 25)
        # Offset 500 includes differences 475 and 525 exactly and a wrap match
        # (700 + 500) mod 1000 = 200. 520 excludes 475; 470 excludes 500/525.
        np.testing.assert_array_equal(counts, [3, 2, 2, 2, 2, 1])
        naive = np.array([
            matches(gn.shift_on_grid(self.full, offset, self.length),
                    self.reference, 25)
            for offset in offsets
        ])
        np.testing.assert_array_equal(counts, naive)
        shifted = gn.shift_on_grid(self.full, 500, self.length)
        np.testing.assert_allclose(shifted, [200, 600, 900])

    def test_just_outside_tolerance_is_excluded(self):
        reference = [200, 625.01, 875]
        counts = gn.grid_hit_counts(
            self.full, reference, self.length, [500], 25)
        self.assertEqual(int(counts[0]), 2)
        shifted = gn.shift_on_grid(self.full, 500, self.length)
        self.assertEqual(matches(shifted, reference, 25), 2)

    def test_matches_naive_on_sampled_offsets(self):
        offsets = np.arange(5000, 138681, 10)
        full = np.array([5000, 50000, 90000, 138000], dtype=float)
        reference = np.array([7000, 50200, 90200, 138000], dtype=float)
        counts = gn.grid_hit_counts(
            full, reference, 143680, offsets, 25)
        checked = gn.verify_grid_samples(
            full, reference, 143680, offsets, counts, 25)
        self.assertEqual(checked, 7)
        sampled = gn.sampled_offsets(offsets)
        self.assertEqual(sampled[0], 5000)
        self.assertEqual(sampled[-1], 138680)

    def test_verify_samples_catches_tampered_count(self):
        offsets = np.array([500, 510])
        counts = gn.grid_hit_counts(
            self.full, self.reference, self.length, offsets, 25)
        gn.verify_grid_samples(
            self.full, self.reference, self.length, offsets, counts, 25)
        bad = counts.copy()
        bad[0] += 1
        with self.assertRaises(AssertionError):
            gn.verify_grid_samples(
                self.full, self.reference, self.length, offsets, bad, 25)

    def test_residue_preserved_and_off_grid_rejected(self):
        full = [100, 405, 700]
        shifted = gn.shift_on_grid(full, 500, 1000)
        np.testing.assert_array_equal(
            np.sort(np.mod(shifted, 10)), np.sort(np.mod(full, 10)))
        self.assertTrue(np.any(np.mod(shifted, 10) == 5))
        with self.assertRaises(ValueError):
            gn.shift_on_grid(full, 505, 1000)
        with self.assertRaises(ValueError):
            gn.shift_on_grid(full, 500, 1005)

    def test_offset_windows_must_stay_inside_ring(self):
        with self.assertRaises(ValueError):
            gn.grid_hit_counts(
                self.full, self.reference, self.length, [0], 25)
        with self.assertRaises(ValueError):
            gn.grid_hit_counts(
                self.full, self.reference, self.length, [980], 25)

    def test_summary_mean_and_percentiles(self):
        summary = gn.summarize_grid([1, 2, 3, 4, 5])
        self.assertAlmostEqual(summary['mean'], 3.0)
        self.assertAlmostEqual(summary['p05'], 1.2)
        self.assertAlmostEqual(summary['p95'], 4.8)
        for bad in ([], [1, 2, np.nan]):
            with self.assertRaises(ValueError):
                gn.summarize_grid(bad)
        with self.assertRaises(ValueError):
            gn.summarize_grid([[1, 2]])


class OutputTests(unittest.TestCase):
    def test_write_new_csv_fields_bom_and_no_overwrite(self):
        row = {'method': 'flux', 'reference_group': 'guitar', 'hits': 33,
               'offsets': 13369, 'mean': 43.5872, 'p05': 25.0, 'p95': 69.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.csv'
            gn.write_new_csv(path, [row])
            original = path.read_bytes()
            self.assertTrue(original.startswith(b'\xef\xbb\xbf'))
            with path.open(encoding='utf-8-sig', newline='') as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, list(gn.FIELDS))
                rows = list(reader)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['method'], 'flux')
            self.assertEqual(rows[0]['hits'], '33')
            with self.assertRaises(FileExistsError):
                gn.write_new_csv(path, [row])
            self.assertEqual(path.read_bytes(), original)

    def test_run_refuses_existing_output_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.csv'
            path.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                gn.run('missing.tar.gz', 'missing.csv', path)
            self.assertEqual(path.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
