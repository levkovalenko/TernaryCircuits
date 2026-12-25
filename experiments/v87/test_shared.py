import unittest
import numpy as np
from shared import factor


class BasisTest(unittest.TestCase):
    def test_common_with_sign(self):
        w = np.zeros((64,32),dtype=np.int8)
        w[0,:3] = 1,-1,1
        w[1] = -w[0]
        r = factor(w)
        self.assertEqual((r["shared"],r["dag"],r["flat"],r["residual"]), (2,2,2,0))

    def test_private_and_empty(self):
        w = np.zeros((64,32),dtype=np.int8)
        self.assertEqual(factor(w)["dag"], 0)
        w[0,:2] = 1,-1
        w[1,2:4] = -1,-1
        r = factor(w)
        self.assertEqual((r["shared"],r["dag"],r["residual"]), (0,2,4))
