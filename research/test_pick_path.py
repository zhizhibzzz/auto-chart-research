import random
import unittest

from pick_audio import choose


SPACING_MS = 60
BONUS_WINDOW_MS = 500


def objective(indices, times, families, scores, bonus):
    picked = sorted(indices)
    value = sum(scores[i] for i in picked)
    for left, right in zip(picked, picked[1:]):
        if (families[left] == families[right]
                and times[right] - times[left] <= BONUS_WINDOW_MS):
            value += bonus
    return len(picked), value


def brute_best(times, families, scores, budget, bonus):
    n = len(times)
    best_count = 0
    best_value = 0
    for mask in range(1 << n):
        picked = [i for i in range(n) if mask & (1 << i)]
        if len(picked) > budget:
            continue
        if any(times[b] - times[a] < SPACING_MS
               for a, b in zip(picked, picked[1:])):
            continue
        count, value = objective(picked, times, families, scores, bonus)
        if count > best_count or (count == best_count and value > best_value):
            best_count, best_value = count, value
    return best_count, best_value


class PickAudioTests(unittest.TestCase):
    def assertOptimal(self, result, times, families, scores, budget, bonus):
        self.assertIsInstance(result, list)
        for index in result:
            self.assertIsInstance(index, int)
            self.assertNotIsInstance(index, bool)
            self.assertTrue(0 <= index < len(times))
        self.assertEqual(len(result), len(set(result)))

        picked = sorted(result)
        self.assertLessEqual(len(picked), budget)
        for left, right in zip(picked, picked[1:]):
            self.assertGreaterEqual(times[right] - times[left], SPACING_MS)

        count, value = objective(picked, times, families, scores, bonus)
        best_count, best_value = brute_best(
            times, families, scores, budget, bonus)
        self.assertEqual(count, best_count)
        self.assertAlmostEqual(value, best_value, places=9)

    def test_empty_input(self):
        for budget in (0, 1, 4):
            for bonus in (0, 0.5, 12.0):
                result = choose([], [], [], budget, bonus)
                self.assertEqual(result, [])
                self.assertOptimal(result, [], [], [], budget, bonus)

    def test_budget_zero_selects_nothing(self):
        times = [0, 100, 200]
        families = ['a', 'a', 'a']
        scores = [5, 9, 3]
        for bonus in (0, 2.5, 100.0):
            result = choose(times, families, scores, 0, bonus)
            self.assertEqual(result, [])
            self.assertOptimal(result, times, families, scores, 0, bonus)

    def test_single_event(self):
        self.assertEqual(choose([42], ['solo'], [3.5], 1, 0), [0])
        self.assertEqual(choose([42], ['solo'], [3.5], 9, 100.0), [0])

    def test_budget_above_input_size(self):
        times = [0, 120, 700]
        families = ['a', 'b', 'a']
        scores = [4, 3, 2]
        result = choose(times, families, scores, 10, 2.0)
        self.assertEqual(sorted(result), [0, 1, 2])
        self.assertOptimal(result, times, families, scores, 10, 2.0)

    def test_min_spacing_boundary(self):
        # 59 ms apart: only the higher-scoring event can be selected.
        times = [0, 59]
        families = ['a', 'a']
        scores = [10, 20]
        result = choose(times, families, scores, 2, 100.0)
        self.assertEqual(result, [1])
        self.assertOptimal(result, times, families, scores, 2, 100.0)

        # Exactly 60 ms apart: both may be selected.
        times = [0, 60]
        result = choose(times, families, scores, 2, 5.0)
        self.assertEqual(sorted(result), [0, 1])
        self.assertOptimal(result, times, families, scores, 2, 5.0)

        # Three events 60 ms apart are all compatible.
        times = [0, 60, 120]
        families = ['a', 'a', 'a']
        scores = [5, 5, 5]
        result = choose(times, families, scores, 3, 1.0)
        self.assertEqual(sorted(result), [0, 1, 2])
        self.assertOptimal(result, times, families, scores, 3, 1.0)

        # 0 and 60 are compatible; either neighbour of the middle 30 ms is not.
        times = [0, 30, 60]
        result = choose(times, families, scores, 3, 1.0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 3, 1.0)

    def test_duplicate_timestamps(self):
        times = [100, 100, 100]
        families = ['a', 'b', 'c']
        scores = [1, 9, 4]
        result = choose(times, families, scores, 3, 25.0)
        self.assertEqual(result, [1])
        self.assertOptimal(result, times, families, scores, 3, 25.0)

        # At the tied timestamp pick the event that earns a later family bonus.
        times = [0, 0, 60]
        families = ['a', 'b', 'a']
        scores = [5, 4, 1]
        result = choose(times, families, scores, 2, 50.0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 50.0)

    def test_budget_limit(self):
        times = [0, 100, 200, 300, 400]
        families = ['a'] * 5
        scores = [1, 2, 3, 4, 5]
        result = choose(times, families, scores, 3, 0)
        self.assertEqual(sorted(result), [2, 3, 4])
        self.assertOptimal(result, times, families, scores, 3, 0)

        result = choose(times, families, scores, 2, 0)
        self.assertEqual(sorted(result), [3, 4])
        self.assertOptimal(result, times, families, scores, 2, 0)

    def test_budget_larger_than_feasible_count(self):
        times = [0, 59, 118]
        families = ['a', 'a', 'a']
        scores = [1, 10, 1]
        result = choose(times, families, scores, 5, 0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 5, 0)

    def test_bonus_window_boundaries(self):
        families = ['a', 'a', 'a']
        scores = [5, 5, 1]

        # Exactly 500 ms earns the bonus.
        times = [0, 500, 600]
        result = choose(times, families, scores, 2, 10.0)
        self.assertEqual(sorted(result), [0, 1])
        self.assertOptimal(result, times, families, scores, 2, 10.0)

        # 501 ms does not earn it.
        times = [0, 501, 600]
        result = choose(times, families, scores, 2, 10.0)
        self.assertEqual(sorted(result), [1, 2])
        self.assertOptimal(result, times, families, scores, 2, 10.0)

    def test_bonus_counts_consecutive_selected_pairs(self):
        # Skipping a middle event still makes its selected neighbours adjacent.
        times = [0, 100, 200]
        families = ['a', 'b', 'a']
        scores = [1, 5, 5]
        result = choose(times, families, scores, 2, 10.0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 10.0)

        # Three selected events in one run earn a bonus per qualifying pair.
        times = [0, 100, 600, 700]
        families = ['a'] * 4
        scores = [1, 1, 10, 10]
        result = choose(times, families, scores, 3, 15.0)
        self.assertEqual(sorted(result), [1, 2, 3])
        self.assertOptimal(result, times, families, scores, 3, 15.0)

    def test_bonus_requires_same_family(self):
        times = [0, 100, 200]
        families = ['a', 'b', 'a']
        scores = [4, 9, 4]
        result = choose(times, families, scores, 2, 10.0)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 10.0)

    def test_zero_bonus_uses_score_sum_tiebreak(self):
        times = [0, 100, 200]
        families = ['a'] * 3
        scores = [9, 10, 1]
        result = choose(times, families, scores, 2, 0)
        self.assertEqual(sorted(result), [0, 1])
        self.assertOptimal(result, times, families, scores, 2, 0)

    def test_fractional_scores_and_bonus(self):
        times = [0, 100, 200]
        families = ['a', 'b', 'a']
        scores = [1.0, 5.0, 5.0]
        result = choose(times, families, scores, 2, 4.5)
        self.assertEqual(sorted(result), [0, 2])
        self.assertOptimal(result, times, families, scores, 2, 4.5)

        # Equal optimum at bonus 4.0: either selection is acceptable.
        result = choose(times, families, scores, 2, 4.0)
        self.assertOptimal(result, times, families, scores, 2, 4.0)

    def test_random_exhaustive_small(self):
        rng = random.Random(20261218)
        steps = [0, 0, 15, 30, 45, 59, 60, 61, 90, 120,
                 180, 250, 300, 480, 499, 500, 501, 600]

        for trial in range(300):
            n = rng.randint(0, 10)
            mode = trial % 3
            if mode == 0:
                times = sorted(rng.randint(0, 800) for _ in range(n))
            elif mode == 1:
                t = rng.choice([0, 80, 250])
                times = []
                for _ in range(n):
                    t += rng.choice(steps)
                    times.append(t)
            else:
                times = sorted(rng.randint(0, 260) for _ in range(n))

            family_mode = rng.randrange(4)
            if family_mode == 0:
                pool = ['a', 'b']
            elif family_mode == 1:
                pool = ['lead']
            elif family_mode == 2:
                pool = ['鼓', 'bass', 'piano']
            else:
                pool = ['f0', 'f1', 'f2', 'f3']
            families = [rng.choice(pool) for _ in range(n)]

            score_mode = rng.randrange(3)
            if score_mode == 0:
                scores = [rng.randint(1, 9) for _ in range(n)]
            elif score_mode == 1:
                scores = [rng.choice([0.5, 1.0, 1.5, 2.5, 4.0, 7.25])
                          for _ in range(n)]
            else:
                scores = [rng.randint(1, 4) * 0.25 for _ in range(n)]

            budget = rng.randint(0, n + 2)
            if rng.random() < 0.1:
                budget = 0
            bonus = rng.choice([0, 0.25, 0.5, 1.0, 2.5, 4.0, 7.5, 15.0, 30.0])

            with self.subTest(trial=trial, times=times, families=families,
                              scores=scores, budget=budget, bonus=bonus):
                result = choose(times, families, scores, budget, bonus)
                self.assertOptimal(result, times, families, scores, budget, bonus)


if __name__ == '__main__':
    unittest.main()
