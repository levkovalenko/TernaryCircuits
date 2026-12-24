"""Small checks that keep the process schedule and timing protocol aligned."""
from pathlib import Path
import re
from unittest import TestCase

import analyze


class Study(TestCase):
    def test_schedule(self):
        script=Path(analyze.HERE/"series.sh").read_text()
        pattern=r'for mode in (.+?); do run_mode "\$mode" (\d+) (\d+); done'
        actual=[(m,int(i),int(n)) for names,i,n in re.findall(pattern,script)
                for m in names.split()]
        self.assertEqual(actual,list(analyze.plan()))
        self.assertEqual(len(actual),12)
        for mode in analyze.MODES:
            self.assertEqual(len({order.index(mode) for order in analyze.ORDERS.values()}),3)

    def test_score_is_median_of_rates(self):
        data=[dict(mode="v20",stage="decode",active_tps=t,wall_tps=t/2) for t in (8,1,1,2,6,9)]
        self.assertEqual(analyze.results(data,"v20","decode"),(4,2))

    def test_v23_reference(self):
        expected={r["logits_sha256"] for r in analyze.report.read("checks.csv") if r["mode"]=="vnni"}
        self.assertEqual(len(expected),1)
