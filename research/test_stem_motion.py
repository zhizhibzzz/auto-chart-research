"""Synthetic tests for stem_motion.measure."""

import random
import unittest

from stem_motion import measure


TOLERANCE_MS = 15
MARGIN_MS = 1000


def counts(anchors, stationary, moved, neither, both):
    return {
        "anchors": anchors,
        "stationary": stationary,
        "moved": moved,
        "neither": neither,
        "both": both,
    }


def naive_measure(original, changed, lag_ms, duration_ms):
    """Linear scan over changed for every anchor and target."""
    anchors = [
        t for t in original
        if MARGIN_MS <= t < duration_ms - MARGIN_MS
    ]

    def hit(target):
        return any(abs(c - target) <= TOLERANCE_MS for c in changed)

    stationary = 0
    moved = 0
    neither = 0
    both = 0
    for t in anchors:
        at_original = hit(t)
        at_shifted = hit(t + lag_ms)
        stationary += int(at_original)
        moved += int(at_shifted)
        both += int(at_original and at_shifted)
        neither += int(not at_original and not at_shifted)
    return counts(len(anchors), stationary, moved, neither, both)


class StemMotionMeasureTests(unittest.TestCase):
    def test_positive_50ms_lag(self):
        result = measure(
            [1000, 1500, 2000],
            [1050, 1550, 2050],
            50,
            5000,
        )
        self.assertEqual(result, counts(3, 0, 3, 0, 0))

    def test_negative_50ms_lag(self):
        result = measure(
            [1000, 1500],
            [950, 1450],
            -50,
            3000,
        )
        self.assertEqual(result, counts(2, 0, 2, 0, 0))

    def test_original_window_clips_but_changed_does_not(self):
        original = [1000, 1999]
        for lag, changed in (
            (-50, [950, 1949]),
            (50, [1050, 2049]),
        ):
            with self.subTest(lag=lag):
                self.assertEqual(
                    measure(original, changed, lag, 3000),
                    counts(2, 0, 2, 0, 0),
                )

        for outside, changed in (
            (999, [950]),
            (2000, [1949]),
        ):
            with self.subTest(outside=outside):
                # A point just outside the original window would match if
                # included, but the half-open [1000, duration - 1000) filter
                # must drop it.
                self.assertEqual(
                    measure([outside], changed, -50, 3000),
                    counts(0, 0, 0, 0, 0),
                )

    def test_empty_inputs(self):
        self.assertEqual(measure([], [], 50, 4000), counts(0, 0, 0, 0, 0))
        self.assertEqual(
            measure([], [1050], 50, 4000),
            counts(0, 0, 0, 0, 0),
        )
        self.assertEqual(
            measure([1000, 1500], [], 50, 4000),
            counts(2, 0, 0, 2, 0),
        )
        self.assertEqual(
            measure([999, 3000], [950, 2950], 50, 4000),
            counts(0, 0, 0, 0, 0),
        )

    def test_tolerance_is_closed_at_15ms_and_excludes_16ms(self):
        anchor = 1500
        duration = 4000
        hit_stationary = counts(1, 1, 0, 0, 0)
        hit_moved = counts(1, 0, 1, 0, 0)
        missed = counts(1, 0, 0, 1, 0)

        for lag in (-50, 50):
            target = anchor + lag
            cases = (
                ("stationary -15", [anchor - 15], hit_stationary),
                ("stationary +15", [anchor + 15], hit_stationary),
                ("stationary -16", [anchor - 16], missed),
                ("stationary +16", [anchor + 16], missed),
                ("moved -15", [target - 15], hit_moved),
                ("moved +15", [target + 15], hit_moved),
                ("moved -16", [target - 16], missed),
                ("moved +16", [target + 16], missed),
            )
            for label, changed, expected in cases:
                with self.subTest(label=label, lag=lag):
                    self.assertEqual(
                        measure([anchor], changed, lag, duration),
                        expected,
                    )

    def test_adjacent_100ms_anchors_change_independently(self):
        result = measure(
            [1000, 1100, 1200],
            [1050, 1150, 1250],
            50,
            3000,
        )
        self.assertEqual(result, counts(3, 0, 3, 0, 0))

        result = measure(
            [1000, 1100, 1200, 1300],
            [1000, 1150, 1300],
            50,
            4000,
        )
        self.assertEqual(result, counts(4, 2, 1, 1, 0))

    def test_both_is_included_in_stationary_and_moved(self):
        result = measure(
            [1000, 1200, 1400, 1600],
            [1010, 1200, 1430, 1650],
            20,
            4000,
        )
        self.assertEqual(result, counts(4, 2, 2, 1, 1))

    def test_negative_lag_can_mark_both(self):
        result = measure([1200], [1190], -20, 3000)
        self.assertEqual(result, counts(1, 1, 1, 0, 1))

    def test_zero_lag_marks_every_hit_as_both(self):
        result = measure([1000, 1300, 1600], [1000, 1315], 0, 4000)
        self.assertEqual(result, counts(3, 2, 2, 1, 2))

    def test_random_small_against_naive_enumeration(self):
        rng = random.Random(20261218)
        lags = (-50, -20, 0, 20, 50)
        offsets = (-50, -30, -20, -16, -15, 0, 15, 16, 20, 30, 50)

        for trial in range(250):
            duration = rng.randint(2500, 5000)
            original = []
            t = rng.randint(800, 1200)
            for _ in range(rng.randint(0, 7)):
                original.append(t)
                t += rng.randint(100, 350)

            lag = rng.choice(lags)
            candidates = []
            shifted_cases = (
                lag - 16,
                lag - 15,
                lag,
                lag + 15,
                lag + 16,
            )
            for t in original:
                if rng.random() < 0.75:
                    delta = rng.choice(offsets + shifted_cases)
                    candidates.append(t + delta)
            for _ in range(rng.randint(0, 3)):
                candidates.append(rng.randint(0, duration + 500))

            changed = []
            for c in sorted(set(candidates)):
                if not changed or c - changed[-1] >= 100:
                    changed.append(c)

            expected = naive_measure(original, changed, lag, duration)
            with self.subTest(
                trial=trial,
                original=original,
                changed=changed,
                lag=lag,
                duration=duration,
            ):
                self.assertEqual(
                    measure(original, changed, lag, duration),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
