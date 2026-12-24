from pathlib import Path
import unittest

import numpy as np

from export import evaluate, materialize


class ExportTest(unittest.TestCase):
    def test_bad_program(self):
        with self.assertRaises(ValueError):
            materialize([np.array([[1,129]],dtype="i4")],np.eye(128,dtype="i2"))

    def test_width(self):
        with self.assertRaises(ValueError):
            materialize([],np.full((128,1),256,dtype="i2"))

    def test_example(self):
        file = Path(__file__).parent / "out" / "example.npz"
        with np.load(file, allow_pickle=False) as data:
            self.assertEqual(int(data["depth"]),7)
            self.assertEqual(int(data["ops"]),543332)
            self.assertEqual(tuple(data["selector"].shape),(34816,16))
        rng = np.random.default_rng(42)
        x = rng.integers(-128,128,(128,2),dtype="i4")
        a = evaluate(file,x)
        b = evaluate(file,-x)
        np.testing.assert_array_equal(a,-b)
