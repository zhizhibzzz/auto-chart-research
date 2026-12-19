"""Unit tests for research/onsets.py (standard library only)."""
import random
import unittest

from onsets import matches


def brute_force(pred, ref, tol):
    """Exhaustive maximum one-to-one matching for small inputs."""
    best = 0

    def search(i, used, count):
        nonlocal best
        if count + (len(pred) - i) <= best:
            return
        if i == len(pred):
            best = max(best, count)
            return
        search(i + 1, used, count)  # leave pred[i] unmatched
        for j, value in enumerate(ref):
            if not (used >> j) & 1 and abs(pred[i] - value) <= tol:
                search(i + 1, used | (1 << j), count + 1)

    search(0, 0, 0)
    return best


class MatchesTests(unittest.TestCase):
    def test_empty_inputs(self):
        for pred, ref in (([], []), ([0, 10], []), ([], [0, 10])):
            with self.subTest(pred=pred, ref=ref):
                result = matches(pred, ref, 5)
                self.assertEqual(result, 0)
                self.assertIs(type(result), int)

    def test_single_pair(self):
        self.assertEqual(matches([100], [100], 0), 1)
        self.assertEqual(matches([100], [110], 10), 1)
        self.assertEqual(matches([100], [200], 10), 0)
        self.assertIs(type(matches([100], [100], 0)), int)
        self.assertIs(type(matches([100], [200], 10)), int)

    def test_tolerance_boundary(self):
        # Tolerance is inclusive on both sides.
        self.assertEqual(matches([100], [125], 25), 1)
        self.assertEqual(matches([100], [126], 25), 0)
        self.assertEqual(matches([100], [75], 25), 1)
        self.assertEqual(matches([100], [74], 25), 0)

    def test_zero_tolerance_requires_exact_equal(self):
        self.assertEqual(matches([5, 9, 5], [5, 5, 9], 0), 3)
        self.assertEqual(matches([5], [6], 0), 0)
        self.assertEqual(matches([5], [4], 0), 0)

    def test_unsorted_inputs(self):
        pred = [300, 0, 200, 100]
        ref = [250, 105, 10, 190]
        # Matches 0-10, 100-105, 200-190; 300 has no partner within 10 ms.
        self.assertEqual(matches(pred, ref, 10), 3)
        self.assertEqual(matches(list(reversed(pred)), list(reversed(ref)), 10), 3)
        self.assertEqual(matches(sorted(pred), sorted(ref), 10), 3)

    def test_no_double_counting_with_duplicates(self):
        self.assertEqual(matches([100, 100], [100, 100], 0), 2)
        self.assertEqual(matches([100, 100, 100], [101, 99], 1), 2)
        self.assertEqual(matches([100], [100, 100, 101], 1), 1)
        self.assertEqual(matches([0, 1, 2], [2], 5), 1)
        self.assertEqual(matches([0], [1, 2, 3], 10), 1)

    def test_clustered_values_each_used_once(self):
        # 0 cannot reach any 2 within 1 ms; 1, 2, 3 can share the three slots.
        self.assertEqual(matches([0, 1, 2, 3], [2, 2, 2], 1), 3)
        # Extra elements on either side are simply left unmatched.
        self.assertEqual(matches([0, 100, 200], [0, 100], 0), 2)
        self.assertEqual(matches([0, 100], [0, 100, 200], 0), 2)

    def test_nearest_greedy_fails(self):
        # Globally closest pair is 10-9 (1 ms). Taking it leaves 0 and 19,
        # which are 19 ms apart, so greedy stops at 1. The optimum is
        # 0-9 and 10-19, both within 10 ms.
        self.assertEqual(matches([0, 10], [9, 19], 10), 2)
        # Same trap when nearest-neighbor greedy scans preds in input order:
        # pred 10 grabs ref 9, then pred 0 cannot reach ref 19.
        self.assertEqual(matches([10, 0], [9, 19], 10), 2)
        # Smaller version: closest pair 2-2 blocks 1-2 + 2-3.
        self.assertEqual(matches([1, 2], [2, 3], 1), 2)
        self.assertEqual(matches([2, 1], [2, 3], 1), 2)

    def test_random_small_cases_against_brute_force(self):
        rng = random.Random(20261218)
        for trial in range(250):
            pred = [rng.randint(-8, 8) for _ in range(rng.randint(0, 5))]
            ref = [rng.randint(-8, 8) for _ in range(rng.randint(0, 5))]
            tol = rng.randint(0, 4)
            with self.subTest(trial=trial, pred=pred, ref=ref, tol=tol):
                result = matches(pred, ref, tol)
                self.assertIs(type(result), int)
                self.assertEqual(result, brute_force(pred, ref, tol))


if __name__ == "__main__":
    unittest.main()
