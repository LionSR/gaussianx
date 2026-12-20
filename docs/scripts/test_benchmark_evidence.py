"""Recheck statements about saved outputs without running the original drivers."""

import math
from decimal import Decimal
from itertools import groupby
from operator import itemgetter

import numpy as np
from benchmark_data import ROOT, catalog, coverage
from benchmark_measurements import saved

BENCH = ROOT / "benchmarks"


class TestSavedEvidence:
    def test_static_potential_residuals(self):
        charges = saved(BENCH / "lgt/fig1_u1_potential.csv")
        for panel, threshold, rows, above in (
            ("a", 1e-9, 77, 3),
            ("b", 1e-8, 222, 1),
            ("c", 1e-8, 78, 1),
        ):
            residuals = [float(r["residual"]) for r in charges if r["panel"] == panel]
            assert (len(residuals), sum(r > threshold for r in residuals)) == (rows, above)
        su2 = saved(BENCH / "lgt/fig4_su2_static.csv")
        assert (len(su2), sum(float(r["residual"]) > 1e-8 for r in su2)) == (72, 37)

    def test_su2_energy_drift(self):
        data = saved(BENCH / "lgt/fig6_su2_dynamics.csv")
        drift = {}
        for key, group in groupby(data, itemgetter("config")):
            rows = list(group)
            assert (float(rows[0]["t"]), float(rows[-1]["t"])) == (0, 30)
            drift[key] = round(float(rows[-1]["E"]) - float(rows[0]["E"]), 4)
        assert drift == \
            {"m0.5_g1_L25": 0.5551, "m0.75_g1.5_L25": 1.7893, "m0.75_g1.5_L15": 1.3838}

    def test_su2_table_i(self):
        data = saved(BENCH / "lgt/table1_su2_vacuum.csv")
        page = catalog()["gauge"]
        table = next(
            b["table"]
            for b in page["content"]
            if b.get("table", {}).get("id") == "values-vacuum-energy"
        )
        assert len(data) == len(table["rows"])
        differences = []
        residuals = []
        agree = 0
        for row, printed in zip(data, table["rows"], strict=True):
            assert row["N"] == "40"
            assert [Decimal(x.strip("`")) for x in printed[:5]] == \
                [
                    Decimal(row[key])
                    for key in ("m", "g", "E_gaussianx", "E_paper_gauss", "E_paper_mps")
                ]
            e, paper = Decimal(row["E_gaussianx"]), Decimal(row["E_paper_gauss"])
            agree += round(e, 4) == paper
            differences.append(paper - e)
            residuals.append(Decimal(row["residual"]))
        assert (agree, len(data)) == (2, 6)
        assert (min(differences), max(differences)) == \
            (Decimal("0.000036"), Decimal("0.000150"))
        assert max(residuals) == Decimal("1.81e-6")
        assert sum(r > Decimal("1e-10") for r in residuals) == 5
        assert "compared" in coverage(page)["1805-tablei"]["tags"]

    def test_ion_slater_selections_trace_back_to_unique_starts(self):
        family = ("N", "N_e", "xi", "F_z", "hopping", "coefficient")
        attempt = itemgetter(*family, "seed", "fraction")
        starts = saved(BENCH / "ions/starts.csv")
        by_key = {attempt(r): r for r in starts}
        assert len(by_key) == len(starts)
        selected = saved(BENCH / "ions/families.csv")
        flags = {}
        for record in selected:
            start = by_key[attempt(record)]
            assert start["seed"] != "paired"
            assert start["plotted"] == record["slater"]
            assert start["converged"] in ("True", "False")
            flags[attempt(record)] = start["converged"] == "True"
        assert (len(flags), list(flags.values()).count(False)) == (73, 25)

        # compare.energies reports the half-filled calibration on the paper's
        # horizontal axis. The other populations already use that scale.
        def point(row, *, plotted=False):
            force = float(row["F_z"])
            if not plotted and row["N_e"] == "24":
                force *= math.sqrt(2)
            return tuple(round(force, 3) if k == "F_z" else row[k] for k in family)

        eligible = [r for r in selected if r["N"] == "48" and abs(float(r["xi"])) == 3]
        indexed = {point(r): r for r in eligible}
        assert len(indexed) == len(eligible)
        comparisons = saved(BENCH / "ions/energies.csv")

        def unconverged(row):
            record = indexed[point(row, plotted=True)]
            assert record["slater"] == row["slater"]
            return not flags[attempt(record)]

        assert (len(comparisons), sum(map(unconverged, comparisons))) == (46, 10)
        # plot_figS3 uses only the default quarter-filled series.
        settings = itemgetter("N", "N_e", "hopping", "coefficient")
        plotted = [r for r in comparisons if settings(r) == ("48", "12", "2", "1")]
        assert (len(plotted), sum(map(unconverged, plotted))) == (34, 8)
        strong = [r for r in plotted if r["xi"] == "-3" and float(r["F_z"]) >= 2.9]
        assert len(strong) == 7
        for row in strong:
            assert float(row["per_pixel"]) == 0.00249
            assert abs(float(row["slater_minus_NGS"])) < 0.001
        paired = {point(r): r for r in starts if r["seed"] == "paired"}
        flagged = []
        for row in plotted:
            if not row["paired"]:
                continue
            start = paired[point(row, plotted=True)]
            assert row["paired"] == start["plotted"]
            if start["converged"] == "False":
                flagged.append((row["xi"], row["F_z"]))
        assert flagged == [("-3", "1.9")]

    def test_ion_width_gradients_by_chain_length(self):
        data = saved(BENCH / "ions/s6_domain_wall.csv")
        for size, total, above in [(32, 8, 4), (48, 13, 5), (64, 9, 6), (96, 3, 3)]:
            norms = [float(r["grad"]) for r in data if int(r["N"]) == size]
            assert (len(norms), sum(g > 1e-4 for g in norms)) == (total, above)

    def test_ion_24_site_branch_differences(self):
        data = saved(BENCH / "ions/sizes.csv")
        tail = [
            float(r["ps_minus_free"])
            for r in data
            if r["N"] == "24" and float(r["F_z"]) >= 10
        ]
        assert len(tail) == 4
        assert max(map(abs, tail)) < 1e-8
        assert min(tail) < 0
        assert max(tail) > 0

    def test_ion_peaks_on_the_displayed_momentum_grid(self):
        data = saved(BENCH / "ions/s5_structure.npz")
        for panel, peaks, height in [
            ("b", [25, 71], 0.298),
            ("c", [31, 65], 0.698),
        ]:
            q, weights = data[f"q_{panel}"], data[f"S_{panel}"] / 4
            visible = (q >= 0.5) & (q <= 2 * np.pi - 0.5)
            highest = np.isclose(weights, weights[visible].max()) & visible
            np.testing.assert_allclose(q[highest] * 48 / np.pi, peaks)
            assert round(float(weights[visible].max()), 3) == height
        np.testing.assert_allclose(data["S_b"][[24, 72]] / 4, 0.274, atol=0.0005)

    def test_bose_hubbard_pair_bands_at_sampled_momenta(self):
        data = saved(BENCH / "bose_hubbard/fig11_iterated_bogoliubov.csv")
        assert len(data) == 51
        assert math.isclose(float(data[-1]["theta"]), 500 * math.pi / 501, abs_tol=5e-8)
        for row in data:
            for bound in ("min", "max"):
                assert float(row[f"ibog_2p_{bound}"]) == float(row[f"tdvp_c{bound}"])

    def test_bose_hubbard_kinetic_peak_and_continuum_edge(self):
        dispersion = saved(BENCH / "bose_hubbard/fig2_dispersion.csv")
        (edge,) = [
            float(r["continuum_min"])
            for r in dispersion
            if (r["dim"], r["U"], r["kx"]) == ("2", "0.1", "0")
        ]
        response = saved(BENCH / "bose_hubbard/fig6_k0_ward.csv")
        peak = max(
            (r for r in response if r["dim"] == "2"),
            key=lambda r: float(r["Z_kinetic_k0"]),
        )
        assert (round(edge, 3), round(float(peak["omega"]), 3)) == (1.522, 14.043)

    def test_bose_hubbard_continuum_and_trajectories(self):
        sample = next(
            r for r in saved(BENCH / "bose_hubbard/fig3_merge_zoom.csv") if r["kx"] == "68"
        )
        edge = float(sample["continuum_min"])
        assert float(sample["omega_G"]) < edge
        assert edge < float(sample["E_c_k"])
        end = saved(BENCH / "bose_hubbard/fig8_beliaev_survival.csv")[-1]
        assert float(end["t"]) == 500
        assert [round(float(end[f"W_k{k}"]), 5) for k in (50, 60, 69, 75, 88, 125)] == \
            [0.93759, 0.88348, 0.19658, 0.01037, 0.01817, 0.01647]

    def test_bose_hubbard_last_finite_sample(self):
        scan = saved(BENCH / "bose_hubbard/fig_thermal_branches.csv")
        finite = [r for r in scan if math.isfinite(float(r["F_sf_per_site"]))]
        assert float(finite[-1]["T"]) == 2.56
        assert float(finite[-1]["F_sf_per_site"]) > float(finite[-1]["F_normal_per_site"])
        following = scan[scan.index(finite[-1]) + 1]
        assert float(following["T"]) == 2.58
        assert math.isnan(float(following["F_sf_per_site"]))
