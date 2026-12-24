import unittest
from contextlib import chdir

import numpy as np

from experiment import OLD, certify, extend, problem, synth, tensors


class SharingTests(unittest.TestCase):
    def setUp(self):
        # The first and last rows can both read the middle two donor sums.
        w = np.zeros((4, 128), dtype="i1")
        w[0, [0, 8, 9, 16]] = 1
        w[1, [0, 8, 10]] = 1
        w[2, [16, 9]] = 1
        w[2, 10] = -1
        w[3] = -w[0]
        self.w = w
        self.parts = (8,) * 16
        self.pre = np.empty((0, 4), dtype="i4")
        self.base = (w, self.parts, self.pre)

    def test_multi_reader(self):
        edges, n = extend(*self.base)
        self.assertEqual((n, len(edges)), (1, 2))
        baseline = synth(*self.base, edges[:n])
        for plan in [edges, extend(*self.base, early=True)[0]]:
            graph = synth(*self.base, plan)
            self.assertEqual(baseline.next - graph.next, 1)
            self.assertEqual((graph.readers, graph.refs, graph.live), (2, 3, 2))
            np.testing.assert_array_equal(graph.evaluate(np.eye(128, dtype="i2")), self.w)

    def test_opposite_donor_orientation(self):
        # Read pair (0,1) once as the left donor and once as the right
        # donor with slot 0 as middle, forcing an endpoint reversal.
        w = self.w.copy()
        w[2] = 0
        w[2, [0, 1, 16]] = 1
        w[3] = w[2] - w[1]
        w[0] = self.w[0]
        w = np.vstack([w, self.w[2]])
        edges = np.array([[0, 0, 1, 2, 1, 4], [3, 2, 0, 1, 2, 1]], dtype="i4")
        dag = synth(w, self.parts, self.pre, edges)
        np.testing.assert_array_equal(dag.evaluate(np.eye(128, dtype="i2")), w)

    def test_duplicate_recipient_rejected(self):
        edges, _ = extend(*self.base)
        with self.assertRaises(AssertionError):
            synth(*self.base, np.repeat(edges[:1], 2, axis=0))

    def test_conflicting_preselection_rejected(self):
        pre = np.array([[0, 0, 1, 1], [1, 0, 2, 1]], dtype="i4")
        with self.assertRaises(ValueError):
            extend(self.w, self.parts, pre)

    def test_no_candidate(self):
        w = np.eye(4, 128, dtype="i1")
        edges, n = extend(w, self.parts, self.pre)
        self.assertEqual((len(edges), n), (0, 0))
        graph = synth(w, self.parts, self.pre, edges)
        self.assertEqual(graph.live, 0)
        np.testing.assert_array_equal(graph.evaluate(np.eye(128, dtype="i2")), w)

    @unittest.skipUnless((OLD / "plus/down-000.npz").exists(), "run tools/restore.py")
    def test_real_group(self):
        with chdir(OLD):
            w, p, _ = problem(tensors(), False, 0)
            with np.load("plus/down-000.npz") as f:
                pre = f["pairs"]
                edges, n = extend(w, p, pre)
                np.testing.assert_array_equal(edges[:n], f["edges"])
            dag = synth(w, p, pre, edges)
            self.assertEqual(certify(dag, w), 7)
            self.assertEqual(dag.next - 129, 103507 - (len(edges)-n))
            self.assertGreater(len(edges), n)
