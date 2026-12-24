from contextlib import chdir
import unittest

import numpy as np

from search_dictionary import (OLD, base_plan, certify, construct, prefix, propose,
                        table, tensors)
from probe_wide import probe

WIDTHS = (8,)*16


def initial(w):
    return prefix(w, WIDTHS, np.empty((0,4),dtype="i4"),np.empty((0,6),dtype="i4"))


def example(anchors, doubled=False, existing=True):
    rows = []
    for z, i in enumerate(anchors):
        c = 16 + z
        r = np.zeros(128,dtype="i1")
        r[[i,8,c]] = 1
        t = np.zeros_like(r)
        t[c] = 1
        t[8 if doubled else 9] = -1 if doubled else 1
        rows.extend([r,t])
    if not doubled and existing:
        ref = np.zeros(128,dtype="i1")
        ref[8],ref[9] = 1,-1
        rows.append(ref)
    return np.array(rows)


class DictionaryTest(unittest.TestCase):
    def check_case(self,w,level):
        state = initial(w)
        plan = propose(w,WIDTHS,state,level)
        dag,words,paid = construct(state,plan)
        np.testing.assert_array_equal(dag.evaluate(np.eye(128,dtype="i2")),w)
        return len(plan),words,paid,state[-1]-(dag.next-129)

    def test_existing_residual(self):
        w = example([0,0])
        for signs in ([1,1,1,1,1],[-1,1,1,-1,-1],[1,-1,-1,1,-1]):
            self.assertEqual(self.check_case(w*np.array(signs,dtype="i1")[:,None],1),
                             (2,1,0,1))

    def test_reject_break_even_and_rollback(self):
        for w in [example([0,0],existing=False), example([0,0],doubled=True)]:
            self.assertEqual(self.check_case(w,2),(0,0,0,0))

    def test_paid_doubling(self):
        w = example([0,0,1,1],doubled=True)
        self.assertEqual(self.check_case(w,1),(0,0,0,0))
        self.assertEqual(self.check_case(w,2),(4,2,1,1))

    def test_colliding_recipient(self):
        w = example([0,0])
        state = initial(w)
        p = propose(w,WIDTHS,state,1)
        with self.assertRaises(AssertionError):
            construct(state,np.repeat(p[:1],2,axis=0))

    def test_wide_relaxation(self):
        for d in (3,4):
            w = np.zeros((8,128),dtype="i1")
            w[:5,0] = 1
            w[:5,8] = 1
            for i in range(d-1):
                w[:5,16+8*i] = 1
                w[5+i,16+8*i],w[5+i,8] = 1,-1
            w = w[:5+d-1]
            row = probe(w,WIDTHS,initial(w))[d-3]
            self.assertGreaterEqual(row[3],4)
            self.assertGreaterEqual(row[4],2)

    def test_real_group(self):
        with chdir(OLD):
            w,p,state = base_plan(tensors(),(0,"down",0),table(False))
            control = propose(w,p,state,1)
            plan = propose(w,p,state,2)
            np.testing.assert_array_equal(control,plan[:len(control)])
            for steps in (control,plan):
                dag,words,paid = construct(state,steps)
                self.assertEqual(certify(dag,w),7)
                self.assertEqual(dag.next-129,state[-1]-len(steps)+words+paid)
                self.assertLess(dag.next-129,state[-1])
