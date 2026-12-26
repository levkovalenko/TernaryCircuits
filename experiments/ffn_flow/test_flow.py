"""Small regressions independent of the model download."""
import unittest
import numpy as np
from account import COUNTS, D, F, H, PLANS, closure, payload
from values import transform


class FlowTests(unittest.TestCase):
    def test_group_order(self):
        stages,blocks=closure()
        self.assertEqual(stages[-1]["dependencies"],H)
        self.assertEqual([r["first_q8"]+j for r in blocks for j in range(r["q8_blocks"])],
                         list(range(F//32)))

    def test_separate_butterflies(self):
        x=np.zeros(2*H,dtype="<f4")
        x[0]=1
        x[H+1]=-2
        y,q=transform(x.tobytes(),np.ones(len(x),dtype="<f4"))
        a=np.frombuffer(y,dtype="<f4")
        np.testing.assert_array_equal(a[:H],np.full(H,1/32))
        np.testing.assert_array_equal(a[H:],np.tile([-2/32,2/32],H//2))
        codes=np.frombuffer(q,dtype="i1").reshape(-1,34)[:,2:].reshape(-1)
        np.testing.assert_array_equal(codes[:H],np.full(H,127))
        np.testing.assert_array_equal(codes[H:],np.tile([-127,127],H//2))

    def test_zero_and_sign(self):
        x=np.zeros(H,dtype="<f4")
        signs=np.full(H,-1,dtype="<f4")
        _,q=transform(x.tobytes(),signs)
        self.assertEqual(q,bytes(H//32*34))
        x[0]=32
        y,q=transform(x.tobytes(),signs)
        self.assertTrue(np.all(np.frombuffer(y,dtype="<f4")==-1))
        self.assertTrue(np.all(np.frombuffer(q,dtype="i1").reshape(-1,34)[:,2:]==-127))

    def test_repeated_traversal(self):
        for n in COUNTS:
            plans=[payload(n,m) for m in PLANS]
            self.assertEqual({r["weight_reads"] for r in plans},
                             {3*D*F//128*30*(4 if n==104 else 1)})
            self.assertEqual(plans[-1]["extra_down_rw"],83886080 if n==128 else 0)
            self.assertEqual(plans[0]["peak_bytes"],3*4*F*n)
            self.assertEqual(plans[2]["q8_input_vectors"],n)


if __name__=="__main__":
    unittest.main()
