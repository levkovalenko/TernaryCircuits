import math
import unittest
import numpy as np
from audit import expected, score, success
from corpus import load
from results import boot, mismatch, wilson


class EvaluationTests(unittest.TestCase):
    def test_scoring(self):
        ref = np.log([.25,.75])
        alt = np.log([.6,.4])
        nll,kl = score(ref,alt,0)
        self.assertAlmostEqual(nll, -math.log(.6))
        self.assertAlmostEqual(kl, .25*math.log(.25/.6)+.75*math.log(.75/.4))
        self.assertEqual(score(ref,ref,1)[1],0)
        a,b = score(np.array([1e4,0]),np.array([0,1e4]),0)
        self.assertEqual((a,b),(1e4,1e4))

    def test_eog_required_text_strict(self):
        task = load()["sum"]
        pieces = {11:b"227",12:b" 227",13:b"22",14:b"7"}
        self.assertEqual(success([11],pieces,task),("227",False,False))
        self.assertEqual(success([12,248046],pieces,task),(" 227",True,False))
        self.assertEqual(success([13,14,248046],pieces,task),("227",True,True))

    def test_order_and_denominators(self):
        tasks=load()
        self.assertEqual(sum(len(x.gold) for x in tasks.values()),71)
        seq=list(expected("test",tasks))
        self.assertEqual(len(seq),112)
        for key in tasks:
            for path in ("fixed","free"):
                first,second=([a for k,a,p,j in seq if (k,p,j)==(key,path,r)] for r in range(2))
                self.assertEqual(len(set(first)),3)
                self.assertEqual(first,second[::-1])

    def test_difference_including_length(self):
        self.assertEqual(mismatch([5],[5]),0)
        self.assertEqual(mismatch([5],[5,7]),2)
        self.assertEqual(mismatch([1,2],[5,2]),1)

    def test_uncertainty(self):
        self.assertEqual(boot([0.0]*8),(0,0))
        self.assertAlmostEqual(wilson(8,8)[0],.675592,places=5)
        self.assertAlmostEqual(wilson(0,8)[1],1-wilson(8,8)[0])


if __name__=="__main__":
    unittest.main()
