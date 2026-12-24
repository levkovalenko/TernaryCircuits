import unittest
from contextlib import chdir
import hashlib

import numpy as np

from experiment import OLD, certify, optimize, problem, synth, table, tensors


class PackingTest(unittest.TestCase):
    def test_bad_pre(self):
        w = np.ones((3, 128), dtype="i1")
        with self.assertRaises(ValueError):
            optimize(w, (8,)*16, np.array([[0,1,2,3]], dtype="i4"))

    def test_signs_and_shared_donor(self):
        w = np.zeros((4, 128), dtype="i1")
        w[0, [0, 8, 9, 16]] = 1
        w[1, [0, 8, 10]] = 1
        w[2, [16, 9]] = 1
        w[2, 10] = -1
        w[3] = -w[0]
        data = (w, (8,)*16, np.empty((0,4), dtype="i4"))
        plans, _ = optimize(*data)
        for plan in plans:
            self.assertEqual(len(plan), 2)
            dag = synth(*data, plan)
            np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i2")), w)

    def test_down(self):
        with chdir(OLD):
            w, p, _ = problem(tensors(), False, 0)
            with np.load("plus/down-000.npz") as f:
                pre = f["pairs"]
            plans, stats = optimize(w, p, pre)
            h = hashlib.sha256(plans[0].astype("<u2").tobytes()).hexdigest()
            self.assertEqual(h, table("early")[0, "down", 0]["plan_sha256"])
            self.assertGreater(stats[6], 0)
            self.assertGreater(len(plans[1]), len(plans[0]))
            for plan in plans:
                self.assertEqual(certify(synth(w, p, pre, plan), w), 7)
