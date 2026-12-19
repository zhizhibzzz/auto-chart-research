import unittest
from unittest.mock import patch
import numpy as np
from sectoid import SPLIT
from sectoid_study import fit, targets, path_for


class Study(unittest.TestCase):
    def test_partitions(self):
        self.assertEqual([k for k,v in SPLIT.items() if v=='test'],['War of freedom'])
        self.assertEqual([k for k,v in SPLIT.items() if v=='validation'],['Metal madness'])
        self.assertEqual(sum(v=='train' for v in SPLIT.values()),2)

    def test_fit_requests_training_only(self):
        with patch('sectoid_study.songs',return_value=[]) as source:
            with self.assertRaises(ValueError):
                fit('archive')
            source.assert_called_once_with('archive','train')

    def test_windows(self):
        y = targets(np.array([5,55,110]),np.arange(22),[30,136])
        np.testing.assert_array_equal(y[:,1],[1,1,0])
        np.testing.assert_allclose(y[:,0],np.log1p(np.array([5,15,21])/15))

    def test_negative_scores_keep_budget(self):
        self.assertEqual(path_for(np.array([10,60,110]),[-1.,2.,-1.],2),[10,110])
