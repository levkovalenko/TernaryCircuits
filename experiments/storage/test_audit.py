"""Small regressions independent of hardware and timing noise."""
from unittest import TestCase, main

from audit import dominance, frontier, layout, logs, memory


class Storage(TestCase):
    def test_partial_order(self):
        points={"a":(3,3,7),"b":(3,3,7),"c":(2,4,7),"d":(2,4,8),"e":(9,9,2)}
        self.assertEqual(dominance(points),{"a","b","c","e"})

    def test_cold(self):
        samples=[dict(mode="leader",case="cold",phase=phase,wall=t,peak_kib=180)
                 for phase,t in (("prefill",1),("generation",2))]
        costs=[dict(mode="leader",load_s=5,init_s=0.25,load_peak_kib=190)]
        r,=frontier(samples,costs)
        self.assertEqual((float(r["first_s"]),float(r["generation_s"]),r["peak_kib"]),(6.25,2,190))

    def test_plan(self):
        self.assertEqual(layout("hybrid","blk.63.ffn_gate.weight"),42)
        self.assertEqual(layout("hybrid","blk.62.ffn_gate.weight"),57)
        self.assertEqual(layout("cache","blk.63.ffn_gate.weight"),80)
        self.assertEqual(layout("cache","blk.62.ffn_down.weight"),80)

    def test_reject_short_span(self):
        bad=logs("leader")
        bad["SPAN"][0][2]="0"
        with self.assertRaises(AssertionError):
            memory("leader",bad)

    def test_reject_cache_leak(self):
        bad=logs("cache")
        bad["BANK"][-1][4]="4096"
        with self.assertRaises(AssertionError):
            memory("cache",bad)


if __name__=="__main__":
    main()
