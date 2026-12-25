"""Analytic tests for the independent descriptor pole calculation."""

import math
import unittest

import numpy as np

from scripts.descriptor_pole_replay import _harmonics, replay


class PoleTests(unittest.TestCase):
    # The last bond is orthogonal to both others. Their Gram block has
    # trace 17 and determinant 50, so both eigenvalues exceed two.
    block = np.array([[1, 2, 1], [1, -3, 1], [-1, 0, 1]], dtype=np.float32)

    def test_signed_transverse_orders(self):
        scale = math.sqrt(3 / (8 * math.pi)) / 5
        np.testing.assert_allclose(
            _harmonics(3, 4, 5), scale * np.array([3 - 4j, -3 - 4j]), rtol=1e-15
        )

    def test_negative_pole(self):
        result = replay(self.block, 2)
        np.testing.assert_allclose(result.double, 0, atol=1e-15)
        self.assertGreater(result.projection[0], 0)
        self.assertEqual(result.projection[1], 0)
        delta = 2**-24
        self.assertEqual(float(result.projection[2]), -1 + delta)
        angle = np.float32(math.pi - 2 * math.asin(math.sqrt(delta / 2)))
        self.assertEqual(result.angle, angle)
        scale = math.sqrt(3 / (8 * math.pi))
        expected = np.float32(scale * math.sin(float(angle)))
        self.assertEqual(result.signed.dtype, np.float32)
        np.testing.assert_array_equal(result.signed, [expected, -expected])
        self.assertLessEqual(float(expected), result.bound)
        self.assertEqual(
            result.bound,
            scale * (math.sqrt(delta * (2 - delta)) + 2**-23) + 2**-38,
        )

    def test_invalid_inputs(self):
        for block, index in [
            ([], 0),
            ([[1, 2]], 0),
            (self.block, -1),
            (self.block, 3),
            (self.block, 1.5),
            ([[0, 0, 0]], 0),
            ([[1, np.inf, 0]], 0),
            ([[np.nan, 0, 1]], 0),
            ([[1 + 2**-30, 0, 1]], 0),
        ]:
            with self.subTest(block=block, index=index), self.assertRaises(ValueError):
                replay(block, index)

    def test_unsupported_geometry(self):
        positive = self.block.copy()
        positive[2] *= -1
        for block in [positive, np.eye(3), np.diag([3, 2, -1]), self.block[[2, 1, 0]]]:
            with self.subTest(block=block), self.assertRaises(ValueError):
                replay(block, 2)
