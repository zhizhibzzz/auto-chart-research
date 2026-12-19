import unittest
from unittest.mock import patch

import numpy as np

from guitar_teacher import (paths_for, references, targets, train,
                            unique_points, window_peaks)


class GuitarTeacherTest(unittest.TestCase):
    def test_closed_window(self):
        env = np.zeros(30)
        env[6] = 2.
        self.assertEqual(window_peaks(env, 11)[5], 2.)  # 35 ms endpoint
        env[6] = 0.
        env[12] = 3.
        self.assertEqual(window_peaks(env, 11)[5], 3.)  # 65 ms endpoint
        env[12] = 0.
        env[5] = 7.
        env[13] = 9.
        self.assertEqual(window_peaks(env, 11)[5], 0.)  # 30 and 70 ms outside

    def test_boundary_padding(self):
        peaks = window_peaks(np.array([1., 2., 3., 4.]), 5)
        np.testing.assert_array_equal(peaks, [3., 4., 4., 4., 0.])
        np.testing.assert_array_equal(window_peaks([], 3), [0., 0., 0.])
        np.testing.assert_array_equal(window_peaks([1., 2.], 0), [])
        with self.assertRaises(ValueError):
            window_peaks(np.zeros((2, 2)), 1)
        with self.assertRaises(ValueError):
            window_peaks([1.], -1)

    def test_target_median_and_floor(self):
        peaks = window_peaks(np.array([1., 0., 0., 0., 0., 0., 0., 0., 0.]), 5)
        np.testing.assert_array_equal(peaks, [1., 1., 1., 0., 0.])
        np.testing.assert_allclose(targets(np.array([1.] + [0.]*8), 5),
                                   np.log1p([1., 1., 1., 0., 0.]))
        floor = targets(np.array([5.]), 7)
        self.assertEqual(floor[0], np.log1p(5./1e-8))
        np.testing.assert_array_equal(floor[1:3], floor[0])
        np.testing.assert_array_equal(floor[3:], 0.)
        np.testing.assert_array_equal(targets([], 0), [])

    def test_unique_references(self):
        guitar = [0, 100, 200, 300, 400, 500]
        backing = [95, 405]
        g_unique, b_unique = references(guitar, backing, 50)
        np.testing.assert_array_equal(g_unique, [0, 200, 300, 500])
        self.assertEqual(len(b_unique), 0)
        self.assertEqual(len(unique_points([100], [50], 50)), 0)
        np.testing.assert_array_equal(unique_points([100], [49], 50), [100])
        self.assertEqual(len(unique_points([100], [51], 50)), 0)
        g_unique, b_unique = references([0, 1000], [500], 50)
        np.testing.assert_array_equal(g_unique, [0, 1000])
        np.testing.assert_array_equal(b_unique, [500])
        self.assertFalse(set(g_unique) & set(b_unique))
        self.assertGreater(np.min(abs(g_unique[:, None]-np.asarray([500]))), 50)
        self.assertGreater(np.min(abs(b_unique[:, None]-np.asarray([0, 1000]))), 50)
        np.testing.assert_array_equal(unique_points([10, 20], [], 50), [10, 20])
        g_unique, b_unique = references([0, 100, 200], [0, 100, 200], 50)
        self.assertEqual((len(g_unique), len(b_unique)), (0, 0))

    def test_synthetic_paths(self):
        pcm = np.random.default_rng(11).normal(size=(64000, 2))
        rate = 16000
        dim = 672
        models = {name: (np.zeros(dim), np.ones(dim))
                  for name in ('frame', 'displaced', 'teacher', 'muted_negative')}
        paths = paths_for(pcm, rate, models)
        self.assertEqual(set(paths), set(models) | {'flux'})
        budget = int(len(pcm)*3/rate)
        for picks in paths.values():
            self.assertEqual(len(picks), budget)
            self.assertTrue(all(0 <= t < len(pcm)*1000/rate for t in picks))
            self.assertTrue(all(b-a >= 100 for a, b in zip(picks, picks[1:])))

    def test_train_only_uses_training_split_and_audio(self):
        pcm = np.random.default_rng(5).normal(size=(16000, 2))
        backing = np.random.default_rng(6).normal(size=(16000, 2))
        rows = [('synthetic', 16000, pcm, backing, None)]
        with patch('guitar_teacher.songs', return_value=rows) as source:
            models = train('archive')
        source.assert_called_once_with('archive', 'train')
        self.assertEqual(set(models), {'teacher', 'muted_negative'})
        for value in models.values():
            self.assertEqual(np.stack(value).shape, (2, 672))
            self.assertTrue(np.isfinite(np.stack(value)).all())


if __name__ == '__main__':
    unittest.main()
