import unittest
import numpy as np
from kd_tree import KDTreeWrapper

class TestKDTreeWrapper(unittest.TestCase):
    def setUp(self):
        self.points = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [10, 10, 10],
        ])
        self.tree = KDTreeWrapper(self.points)

    def test_build(self):
        self.assertEqual(len(self.tree._points), 5)

    def test_query_radius_basic(self):
        indices = self.tree.query_radius([0, 0, 0], 0.5)
        self.assertEqual(sorted(indices), [0])

    def test_query_radius_multiple(self):
        indices = self.tree.query_radius([0, 0, 0], 1.1)
        self.assertEqual(sorted(indices), [0, 1, 2, 3])

    def test_query_radius_none(self):
        indices = self.tree.query_radius([0, 0, 0], 0.0)
        self.assertEqual(sorted(indices), [0])

    def test_invalid_radius(self):
        with self.assertRaises(ValueError):
            self.tree.query_radius([0, 0, 0], -1)

    def test_invalid_point(self):
        with self.assertRaises(ValueError):
            self.tree.query_radius([0, 0], 1)

if __name__ == "__main__":
    unittest.main()
