"""Synthetic tests for teacher_motion classification and group accounting."""

import unittest

from teacher_motion import classify_anchors, measure_groups


class TeacherMotionTests(unittest.TestCase):
    def test_classification_boundaries_and_anchor_window(self):
        original = [999, 1000, 1025, 1026, 1525, 1526, 1975, 1974, 2475,
                    2474, 3000]
        groups = classify_anchors(
            original, 4000, [1000, 2000], [1500, 2500], 25)
        self.assertEqual(groups['all'],
                         [1000, 1025, 1026, 1525, 1526, 1975, 1974, 2475, 2474])
        self.assertEqual(groups['guitar_unique'], [1000, 1025, 1975])
        self.assertEqual(groups['backing_unique'], [1525, 2475])
        self.assertEqual(groups['other'], [1026, 1526, 1974, 2474])

    def test_overlapping_references_are_rejected(self):
        with self.assertRaises(AssertionError):
            classify_anchors([1020], 4000, [1000], [1040], 25)
        with self.assertRaises(AssertionError):
            classify_anchors([1025], 4000, [1000], [1040], 25)

    def test_groups_partition_and_sum_to_all(self):
        original = [999, 1000, 1100, 1200, 1500, 2000, 3000]
        changed = [1000, 1150, 1250, 1550, 2050]
        result = measure_groups(original, changed, 50, 4000,
                                [1000, 1500], [2000], 25)
        self.assertEqual(result['all'], {
            'anchors': 5, 'stationary': 1, 'moved': 4,
            'neither': 0, 'both': 0})
        self.assertEqual(result['guitar_unique'], {
            'anchors': 2, 'stationary': 1, 'moved': 1,
            'neither': 0, 'both': 0})
        self.assertEqual(result['backing_unique'], {
            'anchors': 1, 'stationary': 0, 'moved': 1,
            'neither': 0, 'both': 0})
        self.assertEqual(result['other'], {
            'anchors': 2, 'stationary': 0, 'moved': 2,
            'neither': 0, 'both': 0})
        for field in ('anchors', 'stationary', 'moved', 'neither', 'both'):
            self.assertEqual(
                sum(result[name][field]
                    for name in ('guitar_unique', 'backing_unique', 'other')),
                result['all'][field])

    def test_negative_lag_group_consistency(self):
        original = [1000, 1200, 1400, 1600]
        changed = [990, 1100, 1350, 1550]
        result = measure_groups(original, changed, -50, 4000,
                                [1000, 1400], [1200, 1600], 25)
        self.assertEqual(result['all']['anchors'], 4)
        for field in ('anchors', 'stationary', 'moved', 'neither', 'both'):
            self.assertEqual(
                sum(result[name][field]
                    for name in ('guitar_unique', 'backing_unique', 'other')),
                result['all'][field])


if __name__ == '__main__':
    unittest.main()
