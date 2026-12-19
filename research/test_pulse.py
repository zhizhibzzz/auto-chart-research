"""Unit tests for research/pulse.py."""
import math
import statistics
import unittest
from numbers import Real

import numpy as np

from pulse import estimate

RATES = (44100, 48000)
BPM = 120.0
DURATION_S = 16.0
OFFSET_MS = 137.0


def make_pulse_track(rate, duration=DURATION_S, bpm=BPM, offset_ms=OFFSET_MS):
    """Build a mono (n, 1) float64 click track and its true beat times in ms."""
    frames = int(round(duration * rate))
    duration_ms = frames * 1000.0 / rate
    pcm = np.zeros((frames, 1), dtype=np.float64)

    pulse_frames = max(1, int(round(0.006 * rate)))
    t = np.arange(pulse_frames, dtype=np.float64) / rate
    rng = np.random.default_rng(20261218)
    carrier = rng.standard_normal(pulse_frames)
    carrier /= np.max(np.abs(carrier))
    pulse = 0.8 * carrier * np.exp(-t / 0.0015)

    period_ms = 60000.0 / bpm
    true_beats_ms = []
    beat_ms = offset_ms
    while beat_ms < duration_ms:
        start = int(round(beat_ms * rate / 1000.0))
        if start >= frames:
            break
        end = min(frames, start + pulse_frames)
        pcm[start:end, 0] += pulse[: end - start]
        true_beats_ms.append(beat_ms)
        beat_ms += period_ms
    return pcm, true_beats_ms


class PulseTestCase(unittest.TestCase):
    def assert_contract(self, result):
        self.assertIsInstance(result, dict)
        self.assertIn("bpm", result)
        self.assertIn("beats_ms", result)
        beats = result["beats_ms"]
        self.assertIsInstance(beats, list)
        for beat in beats:
            self.assertIsInstance(beat, Real)
            self.assertNotIsInstance(beat, bool)
            self.assertTrue(math.isfinite(float(beat)))
        if beats:
            self.assertIsInstance(result["bpm"], Real)
            self.assertNotIsInstance(result["bpm"], bool)
            self.assertTrue(math.isfinite(float(result["bpm"])))
        else:
            self.assertIsNone(result["bpm"])

    def assert_matches_tempo(self, result, rate, frames, true_beats_ms):
        self.assert_contract(result)
        beats = result["beats_ms"]
        self.assertTrue(beats)
        self.assertLess(abs(float(result["bpm"]) - BPM) / BPM, 0.01)

        duration_ms = frames * 1000.0 / rate
        for earlier, later in zip(beats, beats[1:]):
            self.assertLess(float(earlier), float(later))
        for beat in beats:
            self.assertGreaterEqual(float(beat), 0.0)
            self.assertLessEqual(float(beat), duration_ms)

        errors = [
            min(abs(float(beat) - true_beat) for true_beat in true_beats_ms)
            for beat in beats
        ]
        self.assertLess(statistics.median(errors), 25.0)

    def assert_same_result(self, first, second):
        if first["bpm"] is None:
            self.assertIsNone(second["bpm"])
        else:
            self.assertIsNotNone(second["bpm"])
            self.assertAlmostEqual(float(first["bpm"]), float(second["bpm"]), delta=1e-6)
        self.assertEqual(len(first["beats_ms"]), len(second["beats_ms"]))
        for left, right in zip(first["beats_ms"], second["beats_ms"]):
            self.assertAlmostEqual(float(left), float(right), delta=1e-6)


class EstimateTests(PulseTestCase):
    def test_synthetic_120_bpm_pulses(self):
        for rate in RATES:
            with self.subTest(rate=rate):
                mono, true_beats_ms = make_pulse_track(rate)
                result = estimate(mono, rate)
                self.assert_matches_tempo(
                    result, rate, mono.shape[0], true_beats_ms
                )

    def test_duplicated_and_inverted_stereo_match_mono(self):
        rate = 44100
        mono, true_beats_ms = make_pulse_track(rate)
        duplicated = np.concatenate([mono, mono], axis=1)
        inverted = np.concatenate([mono, -mono], axis=1)

        mono_result = estimate(mono, rate)
        duplicated_result = estimate(duplicated, rate)
        inverted_result = estimate(inverted, rate)

        for name, result in (
            ("mono", mono_result),
            ("duplicated", duplicated_result),
            ("inverted", inverted_result),
        ):
            with self.subTest(channel_layout=name):
                self.assert_matches_tempo(
                    result, rate, mono.shape[0], true_beats_ms
                )

        self.assert_same_result(duplicated_result, inverted_result)
        self.assert_same_result(mono_result, duplicated_result)
        self.assert_same_result(mono_result, inverted_result)

    def test_silence_returns_no_beats(self):
        rate = 44100
        for channels in (1, 2):
            with self.subTest(channels=channels):
                silent = np.zeros((rate * 8, channels), dtype=np.float64)
                result = estimate(silent, rate)
                self.assert_contract(result)
                self.assertIsNone(result["bpm"])
                self.assertEqual(result["beats_ms"], [])

    def test_shorter_than_two_seconds_returns_no_beats(self):
        rate = 44100
        for duration in (0.25, 1.0, 1.99):
            for channels in (1, 2):
                with self.subTest(duration=duration, channels=channels):
                    mono, true_beats_ms = make_pulse_track(rate, duration=duration)
                    self.assertTrue(true_beats_ms)
                    self.assertLess(mono.shape[0], 2 * rate)
                    pcm = np.repeat(mono, channels, axis=1)
                    result = estimate(pcm, rate)
                    self.assert_contract(result)
                    self.assertIsNone(result["bpm"])
                    self.assertEqual(result["beats_ms"], [])


if __name__ == "__main__":
    unittest.main()
