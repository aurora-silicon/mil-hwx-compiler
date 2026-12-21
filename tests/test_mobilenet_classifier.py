"""MobileNet's logical classifier width can differ from its 1024 ANE lanes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/h13-mobilenet'))
from mobilenet import padded_classifier


class ClassifierTest(unittest.TestCase):
    def test_logical_rows_and_padding(self):
        for count in (1, 1000, 1001, 1024):
            with self.subTest(count=count):
                bias = np.arange(count, dtype=np.float32) + 1
                weights = np.broadcast_to(bias[:, None, None, None], (count, 1024, 1, 1))
                result = padded_classifier(dict(w=weights, b=bias))
                self.assertEqual(result['w'].shape, (1024, 1024, 1, 1))
                self.assertEqual(result['b'].shape, (1024,))
                np.testing.assert_array_equal(result['w'][:count], weights)
                np.testing.assert_array_equal(result['b'][:count], bias)
                self.assertFalse(result['w'][count:].any())
                self.assertFalse(result['b'][count:].any())

    def test_mismatched_classifier_cannot_broadcast(self):
        weights = np.zeros((1, 1024, 1, 1), dtype=np.float16)
        with self.assertRaises(ValueError):
            padded_classifier(dict(w=weights, b=np.zeros(1000, dtype=np.float16)))


if __name__ == '__main__':
    unittest.main()
