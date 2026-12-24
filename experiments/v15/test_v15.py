import unittest
import numpy as np
from factor import extend,validate,ops
from product import audit,compile_product,separate_columns
from replay import lower,execute


def fixture(k):
    # Row 0 has B = x1 + ... + xk, plus k distant atoms. Its k donors
    # already need the compensated sums, some with a negative sign.
    pairs=np.array([[1,2],[129,3],[130,4]][:k-1],dtype="i4")
    sel=np.zeros((k+1,16),dtype="i4")
    sel[0,0]=127+k
    w=np.zeros((k+1,128),dtype="i4")
    w[0,:k]=1
    for j in range(1,k+1):
        s=(-1)**j
        sel[0,j]=1+8*j
        sel[j,j]=s*(1+8*j)
        sel[j,0]=s*j
        w[0,8*j]=1
        w[j,[j-1,8*j]]=s
    return (pairs,sel,[1]*(k-1)+[0]*(4-k),np.arange(128),(8,)*16),w


class FactorTest(unittest.TestCase):
    def test_exact_stars(self):
        for k in (2,3,4):
            start,w=fixture(k)
            original=ops(*start[:2])
            validate(start,w,7)
            if k>2:
                weaker,_=extend(start,7,k-1)
                self.assertEqual(ops(*weaker[:2]),original)
            result,_=extend(start,7,k)
            self.assertEqual(ops(*result[:2]),original-1)
            validate(result,w,7)
            factors,merged,dead=compile_product(result)
            self.assertEqual(merged,0)
            self.assertEqual(dead,k-1)
            x=np.eye(128,dtype="i4")
            out,n,_,_=audit(factors,x)
            np.testing.assert_array_equal(w,out)
            self.assertEqual(n,original-k)
            np.testing.assert_array_equal(execute(*lower(factors),x),w)

    def test_doubling(self):
        factors=[np.array([[2,2],[1,-3]],dtype="i4"),np.array([[1,-2,1]],dtype="i4")]
        x=np.arange(128,dtype="i4")[:,None]
        with self.assertRaises(ValueError):
            audit(factors,x)
        separate_columns(factors)
        y,cost,depth,_=audit(factors,x)
        self.assertEqual(int(y[0,0]),6)
        self.assertEqual((cost,depth),(4,3))
        np.testing.assert_array_equal(execute(*lower(factors),x),y)

    def test_bad_reference(self):
        with self.assertRaises(ValueError):
            audit([np.array([[129]],dtype="i4")],np.eye(128,dtype="i4"))

    def test_random_signed_replay(self):
        rng=np.random.default_rng(15)
        for k in range(2,5):
            state,w=fixture(k)
            for _ in range(10):
                p,s,*other=state
                signs=rng.choice(np.array([-1,1],dtype="i4"),(len(s),1))
                changed,_=extend((p,s*signs,*other),7,k)
                validate(changed,w*signs,7)


class CostTest(unittest.TestCase):
    def test_choice_matches_enumeration(self):
        from fractions import Fraction
        from itertools import product
        from tradeoff import choose
        choices=[{0:(90,10),7:(80,20),8:(50,110)},{0:(100,5),7:(90,18),8:(78,33)}]
        for lam in (Fraction(0),Fraction(1,2),Fraction(1),Fraction(2)):
            counts,a,r=choose(choices,lam)
            self.assertEqual(sum(counts.values()),2)
            best=min(sum(x+lam*y for x,y in plan) for plan in product(*(v.values() for v in choices)))
            self.assertEqual(a+lam*r,best)
