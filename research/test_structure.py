"""Unit tests for research/structure.py sections()."""
import unittest

import numpy as np

from structure import sections

RATES = (16000, 44100, 48000)


def boundaries(result):
    return [(row['start_ms'], row['end_ms']) for row in result]


def expected_end_ms(pcm, rate):
    return max(1, round(len(pcm) * 1000 / rate))


def tone_trio(rate):
    """Three 6-second sine segments with distinct spectra (18 s total)."""
    t = np.arange(18 * rate, dtype=np.float64) / rate
    frequency = np.where(t < 6, 440.0, np.where(t < 12, 1000.0, 2500.0))
    return (0.5 * np.sin(2 * np.pi * frequency * t))[:, None]


class SectionsTests(unittest.TestCase):
    def assert_valid_boundaries(self, result, pcm, rate):
        """Sections start at 0, end at the clip end, and meet without gaps."""
        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)
        edges = boundaries(result)
        end = expected_end_ms(pcm, rate)
        self.assertEqual(edges[0][0], 0)
        self.assertEqual(edges[-1][1], end)
        for index, (start, stop) in enumerate(edges):
            self.assertLess(start, stop)
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(stop, end)
            if index:
                self.assertEqual(edges[index - 1][1], start)

    def test_silence_has_at_least_one_section(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                pcm = np.zeros((10 * rate, 1), dtype=np.float64)
                result = sections(pcm, rate)
                self.assertGreaterEqual(len(result), 1)
                self.assert_valid_boundaries(result, pcm, rate)
                self.assertEqual(boundaries(result), [(0, 10000)])

    def test_short_clips_have_at_least_one_section(self):
        rng = np.random.default_rng(20261218)
        for rate in RATES:
            for ms in (1, 5, 20, 49, 100, 1000):
                with self.subTest(rate=rate, ms=ms):
                    pcm = rng.uniform(-0.5, 0.5, (round(rate * ms / 1000), 1))
                    result = sections(pcm, rate)
                    self.assertGreaterEqual(len(result), 1)
                    self.assert_valid_boundaries(result, pcm, rate)

    def test_end_ms_matches_clip_duration(self):
        cases = (
            (16000, 10 * 16000),
            (16000, 10001),
            (44100, 12345),
            (44100, 3 * 44100),
            (48000, 7 * 48000 + 17),
        )
        for rate, length in cases:
            with self.subTest(rate=rate, length=length):
                t = np.arange(length, dtype=np.float64) / rate
                pcm = (0.4 * np.sin(2 * np.pi * 330 * t))[:, None]
                result = sections(pcm, rate)
                self.assert_valid_boundaries(result, pcm, rate)
                self.assertEqual(result[0]['start_ms'], 0)
                self.assertEqual(result[-1]['end_ms'], round(length * 1000 / rate))

    def test_three_six_second_tones_detect_boundaries(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                pcm = tone_trio(rate)
                result = sections(pcm, rate)
                self.assert_valid_boundaries(result, pcm, rate)
                cuts = [row['start_ms'] for row in result[1:]]
                for target in (6000, 12000):
                    self.assertTrue(
                        any(abs(cut - target) <= 500 for cut in cuts),
                        msg=f'No boundary within 0.5 s of {target} ms: {cuts}',
                    )

    def test_duplicated_stereo_matches_mono_boundaries(self):
        for rate in RATES:
            signals = {
                'silence': np.zeros((2 * rate, 1), dtype=np.float64),
                'tones': tone_trio(rate),
            }
            for name, mono in signals.items():
                with self.subTest(rate=rate, signal=name):
                    stereo = np.repeat(mono, 2, axis=1)
                    mono_result = sections(mono, rate)
                    stereo_result = sections(stereo, rate)
                    self.assert_valid_boundaries(mono_result, mono, rate)
                    self.assert_valid_boundaries(stereo_result, stereo, rate)
                    self.assertEqual(boundaries(mono_result), boundaries(stereo_result))

    def test_antiphase_stereo_does_not_cancel(self):
        for rate in RATES:
            mono = tone_trio(rate)
            antiphase = np.column_stack([mono[:, 0], -mono[:, 0]])
            with self.subTest(rate=rate):
                mono_result = sections(mono, rate)
                anti_result = sections(antiphase, rate)
                self.assert_valid_boundaries(anti_result, antiphase, rate)
                self.assertEqual(boundaries(anti_result), boundaries(mono_result))
                cuts = [row['start_ms'] for row in anti_result[1:]]
                for target in (6000, 12000):
                    self.assertTrue(
                        any(abs(cut - target) <= 500 for cut in cuts),
                        msg=f'Antiphase cut missing near {target} ms: {cuts}',
                    )
                for mono_row, anti_row in zip(mono_result, anti_result):
                    self.assertAlmostEqual(anti_row['level_db'], mono_row['level_db'], places=3)
                    self.assertGreater(anti_row['level_db'], -60.0)


if __name__ == "__main__":
    unittest.main()
