import unittest
from math import log
from stats_aa import by_prompt,components,estimate,minimum_gain,pairs,power,required
from plan import plan


class NoiseTests(unittest.TestCase):
    def test_schedule(self):
        rows=list(plan())
        self.assertEqual(len(rows),45)
        for key in {r[1] for r in rows}:
            arms=''.join(r[4] for r in rows if r[1]==key and r[0]!='positive')
            self.assertIn(arms,('ABBA','BAAB'))

    def test_control(self):
        phases=[dict(suite='positive',case='test',length='64',rep='0',phase='prefill',
                     version=v,busy='3.0',wall='4.2') for v in 'BBA']
        for row in pairs(phases):
            self.assertAlmostEqual(row['log_ratio'],log(.5))
            self.assertEqual(row['order'],'BA')

    def test_independent_unit(self):
        data=[dict(case=k,log_ratio=x) for k,x in [('a',1),('a',-1),('b',0),('b',0)]]
        grouped=by_prompt(data)
        self.assertEqual(len(grouped),2)
        self.assertEqual(estimate(grouped),(1.,1.,1.))
        self.assertEqual(estimate([[1,-1]]),(1.,None,None))
        self.assertEqual(components(grouped),(0.,1.))
        self.assertEqual(components([[1,1],[-1,-1]]),(2.,0.))

    def test_planning(self):
        for gain in (.01,.03,.05):
            n=required(.05,gain)
            self.assertGreaterEqual(power(n,.05,gain),.8)
            self.assertLess(power(n-1,.05,gain),.8)
            self.assertAlmostEqual(power(n,.05,minimum_gain(n,.05)),.8,places=7)
        self.assertIsNone(required(0,.01))

if __name__=='__main__': unittest.main()
