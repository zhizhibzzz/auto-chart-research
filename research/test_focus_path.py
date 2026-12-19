import random
import unittest

from focus import states


WINDOW_MS = 1000


def path_value(times, evidence, cost, path):
    total = sum(s * e for s, e in zip(path, evidence))
    for i in range(1, len(path)):
        if path[i] != path[i - 1] and times[i] - times[i - 1] <= WINDOW_MS:
            total -= cost
    return total


def brute_best(times, evidence, cost):
    n = len(times)
    best = None
    for mask in range(1 << n):
        path = [(mask >> i) & 1 for i in range(n)]
        value = path_value(times, evidence, cost, path)
        if best is None or value > best:
            best = value
    return best


class FocusPathTests(unittest.TestCase):
    def assert_optimal(self, times, evidence, cost):
        out = states(times, evidence, cost)
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), len(times))
        for s in out:
            self.assertIs(type(s), int)
            self.assertIn(s, (0, 1))
        value = path_value(times, evidence, cost, out)
        best = brute_best(times, evidence, cost)
        tol = 1e-9 * max(1.0, abs(best), abs(value))
        self.assertAlmostEqual(value, best, delta=tol)
        return out

    def test_empty(self):
        self.assertEqual(states([], [], 0.5), [])
        self.assertEqual(states([], [], 0.0), [])
        self.assertEqual(states([], [], 10.0), [])

    def test_single_item_first_state_has_no_cost(self):
        self.assertEqual(states([0], [0.25], 100.0), [1])
        self.assertEqual(states([0], [-0.25], 100.0), [0])
        out = self.assert_optimal([5], [0.0], 3.0)
        self.assertEqual(path_value([5], [0.0], 3.0, out), 0.0)
        self.assertEqual(self.assert_optimal([0, 2000], [0.2, 0.3], 100.0),
                         [1, 1])
        self.assertEqual(self.assert_optimal([0, 2000], [0.3, -0.2], 100.0),
                         [1, 0])

    def test_exact_1000ms_boundary(self):
        # At exactly 1000 ms the switch is charged, so staying in state 1
        # (-0.4 + 0.8 = 0.4) beats switching (0.8 - 0.5 = 0.3).
        self.assertEqual(states([0, 1000], [-0.4, 0.8], 0.5), [1, 1])
        # At 1001 ms the switch is free, so the negative first item is dropped.
        self.assertEqual(states([0, 1001], [-0.4, 0.8], 0.5), [0, 1])
        self.assert_optimal([0, 1000], [-0.4, 0.8], 0.5)
        self.assert_optimal([0, 999], [-0.4, 0.8], 0.5)

    def test_isolated_evidence_beyond_1000ms(self):
        times = [0, 1001, 2003, 3004]
        self.assertEqual(
            states(times, [-1.0, 0.4, -0.1, 2.5], 5.0), [0, 1, 0, 1])
        self.assert_optimal(times, [-1.0, 0.4, -0.1, 2.5], 5.0)
        # A run of gaps <= 1000 is one block, separated by a >1000 gap.
        times = [0, 200, 1201, 1401]
        evidence = [-0.5, 0.9, -0.4, 0.3]
        self.assertEqual(states(times, evidence, 0.8), [1, 1, 0, 0])
        self.assert_optimal(times, evidence, 0.8)

    def test_zero_cost_decides_each_item_independently(self):
        times = [0, 100, 200, 300, 1400]
        evidence = [0.4, -0.3, 0.0, 0.2, -0.9]
        out = self.assert_optimal(times, evidence, 0.0)
        self.assertEqual(out[0], 1)
        self.assertEqual(out[1], 0)
        self.assertIn(out[2], (0, 1))
        self.assertEqual(out[3], 1)
        self.assertEqual(out[4], 0)
        self.assertAlmostEqual(
            path_value(times, evidence, 0.0, out), 0.6, places=9)

    def test_large_cost_keeps_connected_chain_uniform(self):
        times = [0, 400, 800, 1200]
        evidence = [-0.1, 0.6, -0.2, 0.1]
        self.assertEqual(states(times, evidence, 10.0), [1, 1, 1, 1])
        self.assert_optimal(times, evidence, 10.0)
        times = [0, 500, 1000]
        evidence = [0.5, -0.7, 0.1]
        self.assertEqual(states(times, evidence, 10.0), [0, 0, 0])
        self.assert_optimal(times, evidence, 10.0)

    def test_switch_cost_per_transition_not_distance(self):
        times = [0, 500, 1000, 1500]
        evidence = [1.0, -1.0, 1.0, -1.0]
        self.assertEqual(states(times, evidence, 0.2), [1, 0, 1, 0])
        self.assert_optimal(times, evidence, 0.2)

    def test_ties_accept_any_optimal_path(self):
        out = self.assert_optimal([0, 100], [0.0, 0.0], 0.0)
        self.assertEqual(path_value([0, 100], [0.0, 0.0], 0.0, out), 0.0)
        times = [0, 1000]
        evidence = [-1.0, 1.0]
        out = self.assert_optimal(times, evidence, 2.0)
        self.assertAlmostEqual(
            path_value(times, evidence, 2.0, out), 0.0, places=9)
        times = [0, 500, 1000]
        evidence = [0.5, -0.5, 0.5]
        out = self.assert_optimal(times, evidence, 1.0)
        self.assertAlmostEqual(
            path_value(times, evidence, 1.0, out), 0.5, places=9)

    def test_random_small_against_brute_force(self):
        rng = random.Random(20261218)
        gaps = [1, 50, 250, 500, 999, 1000, 1001, 1500, 3000]
        costs = [0.0, 0.05, 0.3, 0.75, 1.5, 4.0]
        for _ in range(300):
            n = rng.randint(1, 9)
            times = [rng.randint(0, 20)]
            for _ in range(n - 1):
                times.append(times[-1] + rng.choice(gaps))
            evidence = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(n)]
            cost = rng.choice(costs)
            self.assert_optimal(times, evidence, cost)

    def test_random_ties_on_small_integer_grid(self):
        rng = random.Random(97531)
        gaps = [1, 500, 1000, 1001, 2000]
        costs = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        for _ in range(200):
            n = rng.randint(1, 8)
            times = [rng.randint(0, 5)]
            for _ in range(n - 1):
                times.append(times[-1] + rng.choice(gaps))
            evidence = [float(rng.randint(-3, 3)) for _ in range(n)]
            cost = rng.choice(costs)
            self.assert_optimal(times, evidence, cost)


if __name__ == '__main__':
    unittest.main()
