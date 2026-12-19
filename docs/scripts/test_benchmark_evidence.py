"""Recheck statements about saved outputs without running the original drivers."""

import csv
import math
import unittest
from decimal import Decimal
from itertools import groupby
from operator import itemgetter

import numpy as np
from benchmark_data import ROOT, catalog, coverage


def saved(path):
    with (ROOT / "benchmarks" / path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class SavedEvidenceTest(unittest.TestCase):
    def test_static_potential_residuals(self):
        charges = saved("lgt/fig1_u1_potential.csv")
        for panel, threshold, rows, above in (
            ("a", 1e-9, 77, 3),
            ("b", 1e-8, 222, 1),
            ("c", 1e-8, 78, 1),
        ):
            residuals = [float(r["residual"]) for r in charges if r["panel"] == panel]
            self.assertEqual(
                (len(residuals), sum(r > threshold for r in residuals)), (rows, above)
            )
        su2 = saved("lgt/fig4_su2_static.csv")
        self.assertEqual(
            (len(su2), sum(float(r["residual"]) > 1e-8 for r in su2)), (72, 37)
        )

    def test_su2_energy_drift(self):
        data = saved("lgt/fig6_su2_dynamics.csv")
        drift = {}
        for key, group in groupby(data, itemgetter("config")):
            rows = list(group)
            self.assertEqual((float(rows[0]["t"]), float(rows[-1]["t"])), (0, 30))
            drift[key] = round(float(rows[-1]["E"]) - float(rows[0]["E"]), 4)
        self.assertEqual(
            drift,
            {"m0.5_g1_L25": 0.5551, "m0.75_g1.5_L25": 1.7893, "m0.75_g1.5_L15": 1.3838},
        )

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
        comparisons = saved("ions/energies.csv")

        def unconverged(row):
            record = indexed[point(row, plotted=True)]
            self.assertEqual(record["slater"], row["slater"])
            return not flags[attempt(record)]

        self.assertEqual(
            (len(comparisons), sum(map(unconverged, comparisons))), (46, 10)
        )
        # plot_figS3 uses only the default quarter-filled series.
        settings = itemgetter("N", "N_e", "hopping", "coefficient")
        plotted = [r for r in comparisons if settings(r) == ("48", "12", "2", "1")]
        self.assertEqual((len(plotted), sum(map(unconverged, plotted))), (34, 8))
        strong = [r for r in plotted if r["xi"] == "-3" and float(r["F_z"]) >= 2.9]
        self.assertEqual(len(strong), 7)
        for row in strong:
            self.assertEqual(float(row["per_pixel"]), 0.00249)
            self.assertLess(abs(float(row["slater_minus_NGS"])), 0.001)
        paired = {point(r): r for r in starts if r["seed"] == "paired"}
        flagged = []
        for row in plotted:
            if not row["paired"]:
                continue
            start = paired[point(row, plotted=True)]
            self.assertEqual(row["paired"], start["plotted"])
            if start["converged"] == "False":
                flagged.append((row["xi"], row["F_z"]))
        self.assertEqual(flagged, [("-3", "1.9")])

    def test_ion_width_gradients_by_chain_length(self):
        data = saved("ions/s6_domain_wall.csv")
        for size, total, above in [(32, 8, 4), (48, 13, 5), (64, 9, 6), (96, 3, 3)]:
            norms = [float(r["grad"]) for r in data if int(r["N"]) == size]
            self.assertEqual((len(norms), sum(g > 1e-4 for g in norms)), (total, above))

    def test_ion_24_site_branch_differences(self):
        data = saved("ions/sizes.csv")
        tail = [
            float(r["ps_minus_free"])
            for r in data
            if r["N"] == "24" and float(r["F_z"]) >= 10
        ]
        self.assertEqual(len(tail), 4)
        self.assertLess(max(map(abs, tail)), 1e-8)
        self.assertLess(min(tail), 0)
        self.assertGreater(max(tail), 0)

    def test_ion_peaks_on_the_displayed_momentum_grid(self):
        with np.load(
            ROOT / "benchmarks/ions/s5_structure.npz", allow_pickle=False
        ) as data:
            for panel, peaks, height in [
                ("b", [25, 71], 0.298),
                ("c", [31, 65], 0.698),
            ]:
                q, weights = data[f"q_{panel}"], data[f"S_{panel}"] / 4
                visible = (q >= 0.5) & (q <= 2 * np.pi - 0.5)
                highest = np.isclose(weights, weights[visible].max()) & visible
                np.testing.assert_allclose(q[highest] * 48 / np.pi, peaks)
                self.assertEqual(round(float(weights[visible].max()), 3), height)
            np.testing.assert_allclose(data["S_b"][[24, 72]] / 4, 0.274, atol=0.0005)

    def test_bose_hubbard_pair_bands_at_sampled_momenta(self):
        data = saved("bose_hubbard/fig11_iterated_bogoliubov.csv")
        self.assertEqual(len(data), 51)
        self.assertAlmostEqual(float(data[-1]["theta"]), 500 * math.pi / 501)
        for row in data:
            for bound in ("min", "max"):
                self.assertEqual(
                    float(row[f"ibog_2p_{bound}"]), float(row[f"tdvp_c{bound}"])
                )

    def test_bose_hubbard_kinetic_peak_and_continuum_edge(self):
        dispersion = saved("bose_hubbard/fig2_dispersion.csv")
        (edge,) = [
            float(r["continuum_min"])
            for r in dispersion
            if (r["dim"], r["U"], r["kx"]) == ("2", "0.1", "0")
        ]
        response = saved("bose_hubbard/fig6_k0_ward.csv")
        peak = max(
            (r for r in response if r["dim"] == "2"),
            key=lambda r: float(r["Z_kinetic_k0"]),
        )
        self.assertEqual(
            (round(edge, 3), round(float(peak["omega"]), 3)), (1.522, 14.043)
        )

    def test_bose_hubbard_continuum_and_trajectories(self):
        sample = next(
            r for r in saved("bose_hubbard/fig3_merge_zoom.csv") if r["kx"] == "68"
        )
        edge = float(sample["continuum_min"])
        self.assertLess(float(sample["omega_G"]), edge)
        self.assertLess(edge, float(sample["E_c_k"]))
        end = saved("bose_hubbard/fig8_beliaev_survival.csv")[-1]
        self.assertEqual(float(end["t"]), 500)
        self.assertEqual(
            [round(float(end[f"W_k{k}"]), 5) for k in (50, 60, 69, 75, 88, 125)],
            [0.93759, 0.88348, 0.19658, 0.01037, 0.01817, 0.01647],
        )

    def test_bose_hubbard_last_finite_sample(self):
        scan = saved("bose_hubbard/fig_thermal_branches.csv")
        finite = [r for r in scan if math.isfinite(float(r["F_sf_per_site"]))]
        self.assertEqual(float(finite[-1]["T"]), 2.56)
        self.assertGreater(
            float(finite[-1]["F_sf_per_site"]), float(finite[-1]["F_normal_per_site"])
        )
        following = scan[scan.index(finite[-1]) + 1]
        self.assertEqual(float(following["T"]), 2.58)
        self.assertTrue(math.isnan(float(following["F_sf_per_site"])))
