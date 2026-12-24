import os
import unittest
from contextlib import chdir
import csv
import numpy as np
import controls as c
from relabel import rewire
from v5.circuit import Circuit


class Controls(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(123).integers(-1,2,(19,128),dtype="i1")

    def test_histograms(self):
        saved = self.w.copy()
        for name,seed in c.VARIANTS:
            with self.subTest(name=name, seed=seed):
                args = (name,seed,31,"down",17)
                x = c.transform(self.w,*args)
                np.testing.assert_array_equal(np.sort(x,axis=1),np.sort(saved,axis=1))
                np.testing.assert_array_equal(x,c.transform(self.w,*args))
                if name=="signs":
                    np.testing.assert_array_equal(np.abs(x),np.abs(saved))
                if name!="real":
                    self.assertFalse(np.array_equal(x,saved))
        np.testing.assert_array_equal(self.w,saved)

    def test_common_permutation_is_relabeling(self):
        # Recover the permutation by matching unique columns in this fixture.
        x = c.transform(self.w,"columns",37,0,"pair",0)
        index = {col.tobytes(): i for i,col in enumerate(self.w.T)}
        self.assertEqual(len(index),128)
        perm = [index[col.tobytes()] for col in x.T]
        np.testing.assert_array_equal(np.sort(perm),np.arange(128))
        batch = np.random.default_rng(111).integers(-128,128,(128,7),dtype="i4")
        np.testing.assert_array_equal(x@batch[perm],self.w@batch)

    def test_row_shuffle_breaks_column_alignment(self):
        w = np.repeat(self.w[:1],7,axis=0)
        x = c.transform(w,"rows",13,63,"down",0)
        self.assertEqual(len(np.unique(x,axis=0)),7)

    def test_rewire_signed_references(self):
        dag = Circuit()
        a = dag.add(np.array([-1]),np.array([2]))
        dag.out = np.array([a[0],-3])
        dag.selector = np.array([[-1,2],[-3,0]])
        p = np.roll(np.arange(128),3)
        basis = np.eye(128,dtype="i4")
        expected = dag.evaluate(basis[p])
        rewire(dag,p)
        np.testing.assert_array_equal(dag.evaluate(basis),expected)
        np.testing.assert_array_equal(dag.out,[129,-128])
        np.testing.assert_array_equal(dag.selector,[[-126,127],[-128,0]])

    def test_invalid_variant(self):
        with self.assertRaises(ValueError):
            c.transform(self.w,"invalid",13,0,"pair",0)

    @unittest.skipUnless(os.environ.get("CHECK_DAG")=="1","needs restored data and C++ libraries")
    def test_one_group(self):
        with (c.HERE/"out/block0.csv").open() as f:
            expected = [r for r in csv.DictReader(f) if r["kind"]=="down" and r["group"]=="0"]
        self.assertEqual(len(expected),len(c.VARIANTS))
        with chdir(c.base.OLD):
            c.weights = {0:c.base.tensors()}
            for r in expected:
                actual = c.trial((0,"down",0,r["control"],int(r["seed"])))
                self.assertEqual(dict(zip(c.FIELDS,map(str,actual),strict=True)),r)
