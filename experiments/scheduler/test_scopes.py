from collections import Counter
import unittest

from audit import exclusive


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.edges = [(0,0),(3,2),(6,3),(-6,5),(-3,6),(2,8),(1,10),(-1,20),
                      (1,22),(-1,29),(-2,31),(4,33),(-4,35),(0,40)]
        self.spans = [(11,18),(22,28)]

    def split(self):
        ns = Counter(qkv=13, outside=27)
        self.assertEqual(exclusive(ns,40,self.edges,self.spans),2)
        return ns

    def test_nested_and_two_dispatches(self):
        self.assertEqual(self.split(),dict(qkv=13,scheduler=12,backend_gap=4,outside=11))

    def test_cross_dispatch(self):
        self.spans = [(19,23)]
        with self.assertRaises(AssertionError):
            self.split()

    def test_order(self):
        self.edges[3] = (-3,5)
        with self.assertRaises(AssertionError):
            self.split()

    def test_wrong_wall(self):
        self.edges[-1] = (0,50)
        with self.assertRaises(AssertionError):
            self.split()


if __name__=="__main__":
    unittest.main()
