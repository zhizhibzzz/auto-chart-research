"""Synthetic tests for common_motion trimming, boundaries and intersections."""

import random
import unittest

from common_motion import compare_references, hit_flags, trim_references


class CommonMotionTests(unittest.TestCase):
    def test_trim_keeps_half_open_one_second_margins(self):
        refs = [0, 999, 1000, 1500, 2999, 3000, 4000]
        self.assertEqual(trim_references(refs, 4000),
                         [1000.0, 1500.0, 2999.0])
        self.assertEqual(trim_references([999, 3000], 4000), [])
        self.assertEqual(trim_references([], 4000), [])
        self.assertEqual(trim_references([3000, 1000, 2000], 5000),
                         [1000.0, 2000.0, 3000.0])

    def test_hit_window_is_closed_at_15ms_and_excludes_16ms(self):
        self.assertEqual(hit_flags([1485, 1515], [1500], 0), [True])
        self.assertEqual(hit_flags([1484, 1516], [1500], 0), [False])
        self.assertEqual(hit_flags([1535, 1565], [1500], 50), [True])
        self.assertEqual(hit_flags([1534, 1566], [1500], 50), [False])
        self.assertEqual(hit_flags([1435, 1465], [1500], -50), [True])
        self.assertEqual(hit_flags([1434, 1466], [1500], -50), [False])
        self.assertEqual(hit_flags([], [1000, 1500], 50), [False, False])
        self.assertEqual(hit_flags([1000], [], 50), [])

    def test_baseline_same_paths_preserves_counts_and_intersections(self):
        refs = [1000, 1500]
        original = [1000, 1050, 1500, 1550]
        result = compare_references(original, list(original), refs, 50)
        self.assertEqual(result, {
            'n': 2,
            'original_here': 2,
            'original_shifted': 2,
            'changed_here': 2,
            'changed_shifted': 2,
            'paired_moved': 2,
            'paired_stayed': 2,
        })
        changed = []
        result = compare_references(original, changed, refs, 50)
        self.assertEqual(result, {
            'n': 2,
            'original_here': 2,
            'original_shifted': 2,
            'changed_here': 0,
            'changed_shifted': 0,
            'paired_moved': 0,
            'paired_stayed': 0,
        })

    def test_moved_and_stayed_use_index_intersections(self):
        refs = [1000, 1500, 2000, 2500, 3000]
        original = [1000, 1500, 2000, 2500]
        changed = [1500, 2050, 2500, 2550, 3000, 3050]
        result = compare_references(original, changed, refs, 50)
        self.assertEqual(result, {
            'n': 5,
            'original_here': 4,
            'original_shifted': 0,
            'changed_here': 3,
            'changed_shifted': 3,
            'paired_moved': 2,
            'paired_stayed': 2,
        })

    def test_negative_lag_uses_t_minus_50(self):
        result = compare_references(
            [1000], [950, 1450], [1000, 1500], -50)
        self.assertEqual(result, {
            'n': 2,
            'original_here': 1,
            'original_shifted': 0,
            'changed_here': 0,
            'changed_shifted': 2,
            'paired_moved': 1,
            'paired_stayed': 0,
        })

    def test_random_small_against_naive_index_sets(self):
        rng = random.Random(20261218)
        tolerance = 15
        for trial in range(150):
            duration = rng.randint(2500, 6000)
            refs = sorted(rng.sample(range(900, duration), rng.randint(0, 8)))
            original = sorted(rng.sample(range(0, duration), rng.randint(0, 8)))
            changed = sorted(rng.sample(range(0, duration), rng.randint(0, 8)))
            lag = rng.choice((-50, 50))
            original_here = {
                i for i, t in enumerate(refs)
                if any(abs(p - t) <= tolerance for p in original)}
            original_shifted = {
                i for i, t in enumerate(refs)
                if any(abs(p - (t + lag)) <= tolerance for p in original)}
            changed_here = {
                i for i, t in enumerate(refs)
                if any(abs(p - t) <= tolerance for p in changed)}
            changed_shifted = {
                i for i, t in enumerate(refs)
                if any(abs(p - (t + lag)) <= tolerance for p in changed)}
            expected = {
                'n': len(refs),
                'original_here': len(original_here),
                'original_shifted': len(original_shifted),
                'changed_here': len(changed_here),
                'changed_shifted': len(changed_shifted),
                'paired_moved': len(original_here & changed_shifted),
                'paired_stayed': len(original_here & changed_here),
            }
            with self.subTest(trial=trial, refs=refs, original=original,
                              changed=changed, lag=lag):
                self.assertEqual(
                    compare_references(original, changed, refs, lag),
                    expected)


if __name__ == '__main__':
    unittest.main()
