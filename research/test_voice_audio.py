"""Unit tests for research/voice_audio.py."""
import unittest

import numpy as np

from voice_audio import features, peaks


class FeaturesTests(unittest.TestCase):
    RATES = (16000, 44100, 48000)

    def test_one_second_of_silence(self):
        column_counts = set()
        for rate in self.RATES:
            with self.subTest(rate=rate):
                pcm = np.zeros((rate, 1), dtype=np.float64)
                result = features(pcm, rate)
                self.assertEqual(result.ndim, 2)
                self.assertEqual(result.shape[0], 100)
                self.assertGreater(result.shape[1], 0)
                self.assertTrue(np.isfinite(result).all())
                column_counts.add(result.shape[1])
        self.assertEqual(len(column_counts), 1)

    def test_duplicated_stereo_matches_mono(self):
        for rate in self.RATES:
            with self.subTest(rate=rate):
                t = np.arange(rate, dtype=np.float64) / rate
                mono = np.sin(2 * np.pi * 440 * t)[:, None]
                stereo = np.repeat(mono, 2, axis=1)
                mono_result = features(mono, rate)
                stereo_result = features(stereo, rate)
                self.assertEqual(mono_result.shape, stereo_result.shape)
                self.assertEqual(mono_result.shape[0], 100)
                self.assertTrue(np.allclose(mono_result, stereo_result))


class PeaksTests(unittest.TestCase):
    def assert_integer_indices(self, result):
        self.assertEqual(result.ndim, 1)
        self.assertTrue(np.issubdtype(result.dtype, np.integer))

    def test_first_and_last_frames_can_be_peaks(self):
        scores = np.array([0.8, 0.2, 0.1, 0.1, 0.2, 0.7], dtype=np.float64)
        result = peaks(scores, 0.5)
        self.assert_integer_indices(result)
        np.testing.assert_array_equal(result, [0, 5])

    def test_short_clip_still_enforces_minimum_distance(self):
        result = peaks(np.array([0.8, 0.2, 0.1, 0.2, 0.7]), 0.5)
        np.testing.assert_array_equal(result, [0])

    def test_below_threshold(self):
        scores = np.array([0.0, 0.2, 0.0, 0.49, 0.0], dtype=np.float64)
        result = peaks(scores, 0.5)
        self.assert_integer_indices(result)
        np.testing.assert_array_equal(result, [])

    def test_conflicting_peaks_three_frames_apart_keep_stronger(self):
        weak_earlier = np.array(
            [0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        strong_earlier = np.array(
            [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        for scores, expected in ((weak_earlier, [6]), (strong_earlier, [3])):
            with self.subTest(expected=expected):
                result = peaks(scores, 0.5)
                self.assert_integer_indices(result)
                np.testing.assert_array_equal(result, expected)

    def test_peaks_six_frames_apart_are_both_kept(self):
        scores = np.array(
            [0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0],
            dtype=np.float64,
        )
        result = peaks(scores, 0.5)
        self.assert_integer_indices(result)
        np.testing.assert_array_equal(result, [2, 8])


if __name__ == "__main__":
    unittest.main()

