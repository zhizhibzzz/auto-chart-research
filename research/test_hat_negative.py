import unittest

import numpy as np

from hat_study import negative_mask

OH = 5
CH = 6


def labels(frames, oh=(), ch=()):
    y = np.zeros((frames, 7), dtype=np.int8)
    y[list(oh), OH] = 1
    y[list(ch), CH] = 1
    return y


class NegativeMaskTests(unittest.TestCase):
    def check(self, y, expected):
        mask = negative_mask(y)
        self.assertEqual(mask.shape, (len(y),))
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, expected)

    def test_closed_hihat_only(self):
        # Each ch frame and its immediate neighbours become negatives.
        y = labels(10, ch=(2, 6))
        self.check(y, [False, True, True, True, False, True, True, True, False, False])

    def test_open_and_closed_on_same_frame(self):
        # A simultaneous oh blocks that frame and its neighbours.
        y = labels(12, oh=(4,), ch=(4, 9))
        expected = [False]*12
        for t in (8, 9, 10):
            expected[t] = True
        self.check(y, expected)

    def test_open_hat_protects_neighbours(self):
        # Any oh within 2 frames blocks; distance 3 is far enough.
        y = labels(15, oh=(5, 11), ch=(1, 7, 13))
        expected = [False]*15
        for t in (0, 1, 2, 8, 14):
            expected[t] = True
        self.check(y, expected)

    def test_edges_do_not_wrap(self):
        # ch at the first or last frame must not mark the opposite end.
        y = labels(8, ch=(0, 7))
        self.check(y, [True, True, False, False, False, False, True, True])

    def test_no_events(self):
        y = labels(8)
        self.check(y, [False]*8)


if __name__ == '__main__':
    unittest.main()
