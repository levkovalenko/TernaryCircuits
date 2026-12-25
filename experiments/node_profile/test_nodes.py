from unittest import TestCase
from nodes import budget, split_ns, classify


class TimeTest(TestCase):
    def test_partition(self):
        self.assertEqual(split_ns(220,300,15,200), (65,15))
        for bad in ((220,300,81,200), (220,300,5,221), (2,1,0,0), (1,3,-1,0)):
            with self.assertRaises(AssertionError):
                split_ns(*bad)

    def test_amdahl(self):
        pct, twice, limit = budget(30,60)
        self.assertEqual((pct,limit), (50,2))
        self.assertAlmostEqual(twice,4/3)

    def test_attention_gate_is_not_ffn(self):
        self.assertEqual(classify("MUL_MAT","z-0","blk.0.attn_gate.weight"),"attn_gate")
        self.assertEqual(classify("MUL_MAT","ffn_gate-0","blk.0.ffn_gate.weight"),"gate_up")
        with self.assertRaises(ValueError):
            classify("MUL_MAT","z","unseen.weight")
