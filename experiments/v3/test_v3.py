"""Cross-check both compiled selectors against the source trits."""

import unittest

import numpy as np

from bonsai import decode
from bonsai_cpu import gate_up
from prepare import expand, factor
from recover import recover


class FactorTest(unittest.TestCase):
    def test_roundtrip(self):
        w = np.random.default_rng(42).integers(-1, 2, (900, 128), dtype=np.int8)
        for k in (3, 4, 5, 6, 8):
            np.testing.assert_array_equal(expand(factor(w, k), k), w)

    def test_base_three_index(self):
        lookup = {}
        for c in range(243):
            val = c * 228
            self.assertEqual(val >> 11, c // 9)
            idx = (val >> 6) & 31
            self.assertEqual(lookup.setdefault(idx, c % 9), c % 9)

    def test_types(self):
        with self.assertRaises(ValueError):
            gate_up(np.ones((2, 5120), dtype=np.int8))
        with self.assertRaises(TypeError):
            gate_up(np.ones((1, 5120), dtype=np.float32))

    def test_library(self):
        raw = recover()
        x = np.random.default_rng(7).integers(-128, 128, (32, 5120), dtype=np.int8)
        x[0] = -128
        x[1] = 127
        x[2] = 0
        x[3, ::2] = -128
        x[3, 1::2] = 127
        a, b = gate_up(x)
        actual = np.column_stack([a, b])
        np.testing.assert_array_equal(np.column_stack(gate_up(x, fast=True)), actual)
        for i in range(len(x)):
            np.testing.assert_array_equal(
                np.column_stack(gate_up(x[i : i + 1])), actual[i : i + 1]
            )
        # Exact direct reference on every output of three independent inputs.
        chosen = [0, 1, 7]
        expected = np.zeros((len(chosen), len(raw)), dtype="f")
        for g in range(40):
            w, s = decode(raw[:, g])
            for i, j in enumerate(chosen):
                dot = w.astype(np.int32) @ x[j, g * 128 : (g + 1) * 128].astype(
                    np.int32
                )
                expected[i] += dot.astype(np.float32) * s.astype(np.float32)
        np.testing.assert_array_equal(actual[chosen], expected)


if __name__ == "__main__":
    unittest.main()
