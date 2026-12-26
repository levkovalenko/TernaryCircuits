from itertools import permutations
import unittest

from audit import ARMS, choose, contrast, factorial, frontier, layout, order


class Design(unittest.TestCase):
    def test_balance(self):
        rows=order()
        self.assertEqual(len(rows),4)
        for sequence in rows+list(zip(*rows)):
            self.assertCountEqual(sequence,ARMS)
        self.assertCountEqual([p for seq in rows for p in zip(seq,seq[1:])],permutations(ARMS,2))

    def test_independent_changes(self):
        self.assertEqual([layout(a,"blk.62.ffn_gate.weight") for a in ARMS],[80,57,80,57])
        self.assertEqual([layout(a,"blk.63.ffn_gate.weight") for a in ARMS],[80,80,42,42])
        self.assertEqual([layout(a,"blk.63.ffn_down.weight") for a in ARMS],[80,80,42,42])
        self.assertEqual([layout(a,"blk.0.ffn_down.weight") for a in ARMS],[80]*4)

    def test_sign_and_identity(self):
        for ab,expected in [(5,0),(4,1),(6,-1)]:
            v=factorial({"C":10,"A":7,"B":8,"AB":ab})
            self.assertEqual(v["interaction"],expected)
            self.assertEqual(v["interaction"],v["b_after_a"]-v["b"])
            self.assertEqual(v["interaction"],v["a_after_b"]-v["a"])

    def test_two_lengths_one_prefill(self):
        data=[]
        for m in ARMS:
            for k,reps in (("legacy",1),("riverbank",4),("sensors",4)):
                for r in range(reps):
                    for phase in (("P","G16") if k=="legacy" else ("P","G4","G24")):
                        data.append(dict(source=k,mode=m,rep=r,phase=phase,wall=1,busy=1))
        rows=contrast(data)
        self.assertEqual(sum(r["phase"]=="prefill" for r in rows),18)
        self.assertEqual(len(rows),86)
        self.assertTrue(all(float(r["interaction"])==0 for r in rows))

    def test_budget_includes_equal_peak(self):
        points={"C":(1,2,6144*1024),"AB":(1,1,6144*1024+1)}
        combined={"C":3,"AB":2}
        self.assertEqual(choose(points,combined,6143),"")
        self.assertEqual(choose(points,combined,6144),"C")
        self.assertEqual(choose(points,combined,6145),"AB")

    def test_frontier(self):
        self.assertEqual(frontier({"a":(3,3,7),"b":(3,3,7),"c":(2,4,7),"d":(2,4,8),"e":(9,9,2)}),
                         {"a","b","c","e"})


if __name__=="__main__":
    unittest.main()
