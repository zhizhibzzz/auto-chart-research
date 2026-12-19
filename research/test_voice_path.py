import itertools
import math
import random
import unittest

from voice_path import best_path


WINDOW_MS = 500
DEFAULT_BONUS = 0.15


def path_value(times, pools, bonus, path):
    total = sum(pools[i][name] for i, name in enumerate(path))
    for i in range(1, len(path)):
        if path[i] == path[i - 1] and times[i] - times[i - 1] <= WINDOW_MS:
            total += bonus
    return total


def brute_best(times, pools, bonus):
    choices = [tuple(pool) for pool in pools]
    best = -math.inf
    for path in itertools.product(*choices):
        value = path_value(times, pools, bonus, path)
        if value > best:
            best = value
    return best


class VoicePathTests(unittest.TestCase):
    def assert_optimal(self, times, pools, bonus=DEFAULT_BONUS):
        out = best_path(times, pools, bonus)
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), len(times))
        for i, name in enumerate(out):
            self.assertIsInstance(name, str)
            self.assertIn(name, pools[i])

        value = path_value(times, pools, bonus, out)
        best = brute_best(times, pools, bonus)
        tol = 1e-9 * max(1.0, abs(value), abs(best))
        self.assertAlmostEqual(value, best, delta=tol)
        return out

    def test_empty(self):
        for bonus in (0.0, DEFAULT_BONUS, 10.0):
            with self.subTest(bonus=bonus):
                self.assertEqual(best_path([], [], bonus), [])
                self.assert_optimal([], [], bonus)
        self.assertEqual(best_path([], []), [])

    def test_single_position(self):
        pools = [{'bass': -1.0, 'lead': 0.9, 'piano': 0.2}]
        for bonus in (0.0, DEFAULT_BONUS, 100.0):
            with self.subTest(bonus=bonus):
                self.assertEqual(
                    self.assert_optimal([1234], pools, bonus), ['lead'])
        self.assertEqual(best_path([42], [{'solo': -3.5}]), ['solo'])

    def test_default_bonus_is_015(self):
        low_switch_gain = [
            {'a': 0.30, 'b': 0.0},
            {'a': 0.0, 'b': 0.14},
        ]
        # With the 0.15 default, ['a', 'a'] scores 0.45 at 500 ms, beating
        # ['a', 'b'] at 0.44. At 501 ms the bonus is gone and the switch wins.
        self.assertEqual(best_path([0, 500], low_switch_gain), ['a', 'a'])
        self.assertEqual(best_path([0, 501], low_switch_gain), ['a', 'b'])
        self.assertEqual(
            self.assert_optimal([0, 500], low_switch_gain, 0.15),
            ['a', 'a'],
        )

        high_switch_gain = [
            {'a': 0.30, 'b': 0.0},
            {'a': 0.0, 'b': 0.16},
        ]
        # A 0.16 switch advantage is still larger than the 0.15 bonus.
        self.assertEqual(best_path([0, 500], high_switch_gain), ['a', 'b'])
        self.assertEqual(
            self.assert_optimal([0, 500], high_switch_gain, 0.15),
            ['a', 'b'],
        )

    def test_500ms_window_boundary(self):
        pools = [{'a': 0.6, 'b': 0.0}, {'a': 0.0, 'b': 0.4}]
        # Up to 500 ms, ['a', 'a'] scores 1.6, beating ['b', 'b'] at 1.4
        # and ['a', 'b'] at 1.0. Past 500 ms no bonus applies, so the
        # highest raw-score path ['a', 'b'] wins at 1.0.
        cases = [
            ([0, 499], ['a', 'a']),
            ([0, 500], ['a', 'a']),
            ([1000, 1500], ['a', 'a']),
            ([0, 501], ['a', 'b']),
            ([1000, 1501], ['a', 'b']),
        ]
        for times, expected in cases:
            with self.subTest(times=times):
                self.assertEqual(
                    self.assert_optimal(times, pools, 1.0), expected)

    def test_bonus_accumulates_for_each_qualifying_adjacent_pair(self):
        pools = [
            {'a': 0.0, 'b': 0.9},
            {'a': 0.0},
            {'a': 0.0, 'b': 0.9},
        ]
        times = [0, 400, 800]
        out = self.assert_optimal(times, pools, 1.0)
        self.assertEqual(out, ['a', 'a', 'a'])
        self.assertAlmostEqual(
            path_value(times, pools, 1.0, out), 2.0, places=9)

        # The second gap is 501 ms, so its pair earns no bonus.
        times = [0, 400, 901]
        out = self.assert_optimal(times, pools, 1.0)
        self.assertEqual(out, ['a', 'a', 'b'])
        self.assertAlmostEqual(
            path_value(times, pools, 1.0, out), 1.9, places=9)

    def test_zero_bonus_selects_each_position_independently(self):
        times = [0, 100, 200, 700]
        pools = [
            {'lead': 2.0, 'bass': 1.0},
            {'bass': 1.5, 'lead': -0.5},
            {'lead': -2.0, 'bass': -1.0},
            {'lead': 0.75, 'bass': 0.75},
        ]
        out = self.assert_optimal(times, pools, 0.0)
        self.assertEqual(out[:3], ['lead', 'bass', 'bass'])
        self.assertIn(out[3], ('lead', 'bass'))

    def test_negative_scores_still_choose_every_position(self):
        times = [0, 100]
        pools = [
            {'a': -5.0, 'b': -2.0},
            {'a': -1.0, 'b': -3.0},
        ]
        out = self.assert_optimal(times, pools, 0.5)
        self.assertEqual(out, ['b', 'a'])
        self.assertAlmostEqual(
            path_value(times, pools, 0.5, out), -3.0, places=9)

        out = self.assert_optimal(times, pools, 3.0)
        self.assertEqual(out, ['b', 'b'])
        self.assertAlmostEqual(
            path_value(times, pools, 3.0, out), -2.0, places=9)

    def test_fractional_scores_and_non_ascii_family_names(self):
        times = [250, 700, 1250, 1750]
        pools = [
            {'鼓': 0.22, 'bass': 0.5, 'lead': 0.1},
            {'鼓': 0.4, 'bass': 0.0, 'lead': 0.3},
            {'鼓': 0.1, 'bass': 0.9, 'lead': 0.4},
            {'鼓': 0.6, 'bass': 0.2, 'lead': 0.5},
        ]
        out = self.assert_optimal(times, pools, 0.3)
        self.assertEqual(out, ['鼓', '鼓', 'bass', '鼓'])
        self.assertAlmostEqual(
            path_value(times, pools, 0.3, out), 2.42, places=9)

    def test_ties_accept_any_optimal_path(self):
        times = [0, 100]
        pools = [{'a': 0.5, 'b': 0.0}, {'a': 0.0, 'b': 0.25}]
        # ['a', 'a'] (stay bonus) and ['a', 'b'] (higher raw score) both 0.75.
        out = self.assert_optimal(times, pools, 0.25)
        self.assertIn(out, (['a', 'a'], ['a', 'b']))
        self.assertAlmostEqual(
            path_value(times, pools, 0.25, out), 0.75, places=9)

        # At exactly 500 ms and bonus 0.10, three paths tie at 0.20.
        times = [0, 500]
        pools = [{'a': 0.1, 'b': 0.0}, {'a': 0.0, 'b': 0.1}]
        out = self.assert_optimal(times, pools, 0.1)
        self.assertIn(out, (['a', 'a'], ['a', 'b'], ['b', 'b']))
        self.assertAlmostEqual(
            path_value(times, pools, 0.1, out), 0.2, places=9)

        out = self.assert_optimal(
            [10], [{'lead': 1.0, 'bass': 1.0}], 0.15)
        self.assertIn(out, (['lead'], ['bass']))

        times = [0, 100, 200]
        pools = [{'a': 0.0, 'b': 0.0} for _ in range(3)]
        out = self.assert_optimal(times, pools, 0.0)
        self.assertAlmostEqual(
            path_value(times, pools, 0.0, out), 0.0, places=9)

    def test_random_small_against_brute_force(self):
        rng = random.Random(20261218)
        gaps = [1, 17, 100, 250, 499, 500, 501, 750, 1000]
        bonuses = [0.0, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5]
        families = ['lead', 'bass', 'piano', '鼓']
        for trial in range(250):
            n = rng.randint(0, 7)
            times = []
            t = rng.randint(0, 3000)
            for i in range(n):
                if i:
                    t += rng.choice(gaps)
                times.append(t)

            pools = []
            for _ in range(n):
                k = rng.randint(1, 4)
                names = rng.sample(families, k)
                pools.append({
                    name: round(rng.uniform(-2.0, 2.0), 3)
                    for name in names
                })

            bonus = rng.choice(bonuses)
            with self.subTest(
                    trial=trial, times=times, pools=pools, bonus=bonus):
                self.assert_optimal(times, pools, bonus)

    def test_random_ties_on_small_grid(self):
        rng = random.Random(97531)
        gaps = [1, 250, 499, 500, 501, 1000]
        values = [0.0, 0.05, 0.10, 0.15, 0.25]
        bonuses = [0.0, 0.05, 0.10, 0.15, 0.25]
        families = ['a', 'b', 'c']
        for trial in range(200):
            n = rng.randint(0, 6)
            times = []
            t = rng.choice([0, 100, 1000])
            for i in range(n):
                if i:
                    t += rng.choice(gaps)
                times.append(t)

            pools = []
            for _ in range(n):
                k = rng.randint(1, 3)
                names = rng.sample(families, k)
                pools.append({name: rng.choice(values) for name in names})

            bonus = rng.choice(bonuses)
            with self.subTest(
                    trial=trial, times=times, pools=pools, bonus=bonus):
                self.assert_optimal(times, pools, bonus)


if __name__ == '__main__':
    unittest.main()
