import random
import unittest

from pick_audio import choose


SPACINGS = (60, 100, 180)
BONUS_WINDOW_MS = 500


def objective(indices, times, families, scores, bonus):
    picked = sorted(indices)
    value = float(sum(scores[i] for i in picked))
    for left, right in zip(picked, picked[1:]):
        if (families[left] == families[right]
                and times[right] - times[left] <= BONUS_WINDOW_MS):
            value += bonus
    return len(picked), value


def brute_best(times, families, scores, budget, bonus, spacing):
    n = len(times)
    best_count = 0
    best_value = 0.0
    for mask in range(1 << n):
        picked = [i for i in range(n) if mask & (1 << i)]
        if len(picked) > budget:
            continue
        if any(times[right] - times[left] < spacing
               for left, right in zip(picked, picked[1:])):
            continue
        count, value = objective(picked, times, families, scores, bonus)
        if count > best_count or (count == best_count and value > best_value):
            best_count, best_value = count, value
    return best_count, best_value


class ChooseSpacingTests(unittest.TestCase):
    def assertOptimal(self, result, times, families, scores, budget, bonus,
                      spacing):
        self.assertIsInstance(result, list)
        for index in result:
            self.assertIsInstance(index, int)
            self.assertNotIsInstance(index, bool)
            self.assertTrue(0 <= index < len(times))
        self.assertEqual(len(result), len(set(result)))

        picked = sorted(result)
        self.assertLessEqual(len(picked), budget)
        for left, right in zip(picked, picked[1:]):
            self.assertGreaterEqual(times[right] - times[left], spacing)

        count, value = objective(picked, times, families, scores, bonus)
        best_count, best_value = brute_best(
            times, families, scores, budget, bonus, spacing)
        self.assertEqual(count, best_count)
        self.assertAlmostEqual(value, best_value, places=9)

    def test_legacy_five_argument_call_uses_60ms_spacing(self):
        times = [0, 59, 60]
        families = ['a', 'a', 'a']
        scores = [1.0, 5.0, 1.0]
        result = choose(times, families, scores, 2, 0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 0, 60)

        times = [0, 59, 60, 119, 120, 180, 500, 560]
        families = ['a', 'a', 'b', 'a', 'a', 'a', 'a', 'a']
        scores = [3.0, 9.0, 4.0, 8.0, 2.0, 7.0, 5.0, 6.0]
        legacy = choose(times, families, scores, 4, 2.5)
        explicit = choose(times, families, scores, 4, 2.5, spacing=60)
        self.assertEqual(legacy, explicit)
        self.assertOptimal(legacy, times, families, scores, 4, 2.5, 60)

    def test_spacing_zero_or_negative_raises_value_error(self):
        times = [0, 60, 120]
        families = ['a', 'b', 'a']
        scores = [1.0, 2.0, 3.0]
        for spacing in (0, -1, -60, -180):
            with self.subTest(spacing=spacing):
                with self.assertRaises(ValueError):
                    choose(times, families, scores, 2, 1.0, spacing=spacing)

    def test_exact_spacing_boundary_allows_all_events(self):
        for spacing in SPACINGS:
            with self.subTest(spacing=spacing):
                times = [0, spacing, 2 * spacing]
                families = ['a', 'a', 'a']
                scores = [1.0, 1.0, 1.0]
                result = choose(
                    times, families, scores, 3, 10.0, spacing=spacing)
                self.assertEqual(sorted(result), [0, 1, 2])
                self.assertOptimal(
                    result, times, families, scores, 3, 10.0, spacing)

    def test_one_millisecond_below_spacing_is_rejected(self):
        for spacing in SPACINGS:
            with self.subTest(spacing=spacing):
                times = [0, spacing - 1]
                families = ['a', 'a']
                scores = [3.0, 7.0]
                result = choose(
                    times, families, scores, 2, 100.0, spacing=spacing)
                self.assertEqual(sorted(result), [1])
                self.assertOptimal(
                    result, times, families, scores, 2, 100.0, spacing)

    def test_custom_spacing_changes_feasible_selection(self):
        times = [0, 100, 200]
        families = ['a', 'b', 'c']
        scores = [5.0, 4.0, 3.0]
        expected = {60: [0, 1, 2], 100: [0, 1, 2], 180: [0, 2]}
        for spacing in SPACINGS:
            with self.subTest(spacing=spacing):
                result = choose(
                    times, families, scores, 3, 0.0, spacing=spacing)
                self.assertEqual(sorted(result), expected[spacing])
                self.assertOptimal(
                    result, times, families, scores, 3, 0.0, spacing)

        # A higher-scoring middle event cannot beat two compatible neighbours
        # when cardinality is the primary objective.
        times = [0, 100, 200]
        families = ['a', 'a', 'a']
        scores = [1.0, 100.0, 1.0]
        result = choose(times, families, scores, 2, 0.0, spacing=180)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 0.0, 180)

    def test_continuation_bonus_uses_500ms_window_for_each_spacing(self):
        for spacing in SPACINGS:
            with self.subTest(spacing=spacing, boundary='500ms'):
                times = [0, 500, 500 + spacing - 1]
                families = ['a', 'a', 'a']
                scores = [4.0, 4.0, 5.0]
                result = choose(
                    times, families, scores, 2, 10.0, spacing=spacing)
                self.assertEqual(sorted(result), [0, 1])
                self.assertOptimal(
                    result, times, families, scores, 2, 10.0, spacing)

            with self.subTest(spacing=spacing, boundary='501ms'):
                times = [0, 501, 501 + spacing - 1]
                families = ['a', 'a', 'a']
                scores = [4.0, 4.0, 5.0]
                result = choose(
                    times, families, scores, 2, 10.0, spacing=spacing)
                self.assertEqual(sorted(result), [0, 2])
                self.assertOptimal(
                    result, times, families, scores, 2, 10.0, spacing)

    def test_continuation_bonus_links_consecutive_selected_events(self):
        times = [0, 180, 360]
        families = ['a', 'b', 'a']
        scores = [1.0, 5.0, 1.0]
        result = choose(times, families, scores, 2, 10.0, spacing=180)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 10.0, 180)

    def test_random_exhaustive_small(self):
        rng = random.Random(20261218)
        steps = (15, 30, 59, 60, 61, 99, 100, 101, 179, 180, 181,
                 240, 250, 360, 499, 500, 501)
        offsets = (0, 0, 59, 60, 61, 99, 100, 101, 179, 180, 181,
                   500, 501)

        for trial in range(240):
            n = trial % 10
            time_mode = rng.randrange(4)
            if time_mode == 0:
                times = sorted(rng.randint(0, 900) for _ in range(n))
            elif time_mode == 1:
                t = rng.choice((0, 60, 250))
                times = []
                for _ in range(n):
                    t += rng.choice(steps)
                    times.append(t)
            elif time_mode == 2:
                times = sorted(rng.randint(0, 300) for _ in range(n))
            else:
                base = rng.randint(0, 120)
                times = sorted(base + rng.choice(offsets)
                               for _ in range(n))

            family_mode = rng.randrange(4)
            if family_mode == 0:
                pool = ('a',)
            elif family_mode == 1:
                pool = ('a', 'b')
            elif family_mode == 2:
                pool = ('lead', 'bass', 'piano')
            else:
                pool = ('f0', 'f1', 'f2', 'f3')
            families = [rng.choice(pool) for _ in range(n)]

            score_mode = rng.randrange(3)
            if score_mode == 0:
                scores = [rng.randint(1, 9) for _ in range(n)]
            elif score_mode == 1:
                scores = [rng.choice((0.5, 1.0, 1.5, 2.5, 4.0, 7.25))
                          for _ in range(n)]
            else:
                scores = [rng.randint(0, 8) * 0.25 for _ in range(n)]

            budget = rng.randint(0, n + 2)
            if rng.random() < 0.1:
                budget = 0
            elif rng.random() < 0.1:
                budget = n + 5

            bonus = rng.choice((0, 0.25, 0.5, 1.0, 2.5, 4.0,
                                7.5, 15.0, 30.0))

            for spacing in SPACINGS:
                with self.subTest(
                        trial=trial, spacing=spacing, times=times,
                        families=families, scores=scores, budget=budget,
                        bonus=bonus):
                    result = choose(
                        times, families, scores, budget, bonus,
                        spacing=spacing)
                    self.assertOptimal(
                        result, times, families, scores, budget, bonus,
                        spacing)


if __name__ == '__main__':
    unittest.main()
