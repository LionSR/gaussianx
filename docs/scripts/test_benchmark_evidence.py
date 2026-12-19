"""Recheck statements about saved outputs without running the original drivers."""

import csv
import math
import unittest
from decimal import Decimal
from operator import itemgetter

from benchmark_data import ROOT, catalog, coverage


def saved(path):
    with (ROOT / "benchmarks" / path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class SavedEvidenceTest(unittest.TestCase):
    def test_su2_table_i(self):
        data = saved("lgt/table1_su2_vacuum.csv")
        page = catalog()["gauge"]
        table = next(
            b["table"]
            for b in page["content"]
            if b.get("table", {}).get("id") == "values-vacuum-energy"
        )
        self.assertEqual(len(data), len(table["rows"]))
        differences = []
        residuals = []
        agree = 0
        for row, printed in zip(data, table["rows"], strict=True):
            self.assertEqual(row["N"], "40")
            self.assertEqual(
                [Decimal(x.strip("`")) for x in printed[:5]],
                [
                    Decimal(row[key])
                    for key in ("m", "g", "E_gaussianx", "E_paper_gauss", "E_paper_mps")
                ],
            )
            e, paper = Decimal(row["E_gaussianx"]), Decimal(row["E_paper_gauss"])
            agree += round(e, 4) == paper
            differences.append(paper - e)
            residuals.append(Decimal(row["residual"]))
        self.assertEqual((agree, len(data)), (2, 6))
        self.assertEqual(
            (min(differences), max(differences)),
            (Decimal("0.000036"), Decimal("0.000150")),
        )
        self.assertEqual(max(residuals), Decimal("1.81e-6"))
        self.assertEqual(sum(r > Decimal("1e-10") for r in residuals), 5)
        self.assertIn("compared", coverage(page)["1805-tablei"]["tags"])

    def test_ion_slater_selections_trace_back_to_unique_starts(self):
        family = ("N", "N_e", "xi", "F_z", "hopping", "coefficient")
        attempt = itemgetter(*family, "seed", "fraction")
        starts = saved("ions/starts.csv")
        by_key = {attempt(r): r for r in starts}
        self.assertEqual(len(by_key), len(starts))
        selected = saved("ions/families.csv")
        flags = {}
        for record in selected:
            start = by_key[attempt(record)]
            self.assertNotEqual(start["seed"], "paired")
            self.assertEqual(start["plotted"], record["slater"])
            self.assertIn(start["converged"], ("True", "False"))
            flags[attempt(record)] = start["converged"] == "True"
        self.assertEqual((len(flags), list(flags.values()).count(False)), (73, 25))

        # compare.energies reports the half-filled calibration on the paper's
        # horizontal axis. The other populations already use that scale.
        def point(row, *, plotted=False):
            force = float(row["F_z"])
            if not plotted and row["N_e"] == "24":
                force *= math.sqrt(2)
            return tuple(round(force, 3) if k == "F_z" else row[k] for k in family)

        eligible = [r for r in selected if r["N"] == "48" and abs(float(r["xi"])) == 3]
        indexed = {point(r): r for r in eligible}
        self.assertEqual(len(indexed), len(eligible))
        figure = saved("ions/energies.csv")
        failed = 0
        for row in figure:
            record = indexed[point(row, plotted=True)]
            self.assertEqual(record["slater"], row["slater"])
            failed += not flags[attempt(record)]
        self.assertEqual((len(figure), failed), (46, 10))
