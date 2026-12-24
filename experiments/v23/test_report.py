"""Small counter examples to guard against mixing prefill, decode, and warmup."""
from unittest import TestCase
from unittest.mock import patch
import report


def records():
    for run,n in [(-1,2),(0,7)]:
        for i in range(n):
            # Warmup must not affect either metric. Decode steps alternate costs.
            seconds=100 if run<0 else (10 if i==0 else i)
            yield {**dict.fromkeys(report.METRICS,0),
                   "core":2,"run":run,"pos":i,"count":5 if i==0 else 1,
                   "mode":"vnni","input":([-1]+report.IDS)[i],"top":(report.IDS+[198])[i],
                   "busy":seconds*.8,"steal":seconds*.2,"cpu":seconds,"wall":seconds}


class Summary(TestCase):
    def test_denominators(self):
        with patch("report.read",return_value=list(records())):
            pre,dec=report.phases("vnni",2,1)
        self.assertEqual(pre["tokens"],5)
        self.assertAlmostEqual(pre["active_tps"],5/8)
        self.assertAlmostEqual(pre["wall_tps"],5/10)
        self.assertEqual(dec["tokens"],6)
        self.assertAlmostEqual(dec["wall_tps"],6/21)
        self.assertAlmostEqual(dec["active_tps"],6/(21*.8))

    def test_bad_rows(self):
        for key in ("pos","core","input","count","busy"):
            data=list(records())
            data[-1][key]=999
            with patch("report.read",return_value=data), self.assertRaises(AssertionError):
                list(report.phases("vnni",2,1))

    def test_rotation(self):
        for i in range(3):
            self.assertEqual({group[i] for group in report.ORDERS.values()},set(report.MODES))
