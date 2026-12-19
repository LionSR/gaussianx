r"""Compare Shi et al., arXiv:2308.06700v1, with independent calculations.

The input curves are read from the article by digitize_2308_06700.py.
In Fig. 4(a,b) the authors give Monte Carlo energies only at L = 10.
At the other sizes Fig. 4(c,d) gives errors, with no numerical energy
reference. Keep these curves separate from the recomputed ratios.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from gaussianx.experiment import write_rows

OUT = Path(__file__).parent


def published():
    curves = defaultdict(list)
    with (OUT / "published_2308_06700.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["panel"], r["method"], int(r["L"]), float(r["rho"] or 0)
            curves[key].append(
                (int(r["U"]), float(r["published"]), float(r["reading"]))
            )
    return {k: np.array(sorted(v)).T for k, v in curves.items()}


def error_vs_publication(energy, reference, reading):
    r"""Relative error and its sensitivity to reading the reference energy."""

    if not np.all(np.abs(reference) > reading):
        raise ValueError("Reference energy interval includes zero")
    ratio = np.abs(1 - energy / reference)
    # Reverse triangle inequality, also valid across the cusp at zero.
    uncertainty = np.abs(energy / reference) * reading / (np.abs(reference) - reading)
    return ratio, uncertainty


def compare(s1, s2, s3, s4):
    p = published()
    rows = []
    for (panel, method, L, rho), (u, reference, reading) in p.items():
        tail = ("qtr" if rho == 0.25 else "half") + f"_L{L}"
        tag = {0.125: "1_8", 0.25: "1_4", 0.375: "3_8", 0.5: "1_2"}.get(rho)
        grid = s2["U"]

        def add(calc, values, propagated=0.0):
            np.testing.assert_array_equal(grid, u)
            for x, v, r, a in zip(
                u, values, reference, reading + propagated, strict=True
            ):
                if not np.isfinite(v):
                    raise ValueError(f"{panel}: nonfinite value for U = {x}")
                rows.append(
                    dict(
                        panel=panel,
                        paper=method,
                        calculation=calc,
                        L=L,
                        rho=rho or "",
                        U=int(x),
                        published=f"{r:.8f}",
                        calculated=f"{v:.10f}",
                        difference=f"{v - r:.10f}",
                        reading=f"{a:.8f}",
                    )
                )

        if panel[0] == "1":
            grid = s1["u_dense"][::4]
            add("FGS", s1[f"eb_{1 if panel == '1a' else 2}d_L{L}"][::4])
        elif panel in ("2a", "2b"):
            kind = "gs" if method == "FGS" else "ba"
            add("FGS" if kind == "gs" else "Bethe", s2[f"e_{kind}_{tail}"])
        elif panel in ("2c", "2d"):
            add("FGS / Bethe", s2["err_" + tail])
            if L == 60:
                ref_grid, ref, eps = p["2a" if rho == 0.25 else "2b", "MPS", L, rho]
                np.testing.assert_array_equal(grid, ref_grid)
                add(
                    "FGS / published MPS",
                    *error_vs_publication(s2["e_gs_" + tail], ref, eps),
                )
        elif panel[0] == "3":
            add("FGS", s2["d_gs_" + tail])
        elif panel in ("4a", "4b"):
            grid = s3["U"]
            add("FGS", s3["e_gs_" + tail])
        elif panel in ("4c", "4d") and L == 10:
            grid = s3["U"]
            ref_grid, ref, eps = p["4a" if rho == 0.25 else "4b", "QMC", L, rho]
            np.testing.assert_array_equal(grid, ref_grid)
            add(
                "FGS / published QMC",
                *error_vs_publication(s3["e_gs_" + tail], ref, eps),
            )
        elif panel in ("5a", "5b"):
            grid = s3["U"]
            add("FGS", s3["d_gs_" + tail])
        elif panel == "5c":
            grid = s3["u_5c"]
            (i,) = np.flatnonzero(np.isclose(s3["rhos_5c"], rho))
            add("FGS", s3["d_5c"][i])
        elif panel in ("6a", "6b"):
            grid = s4["U"]
            if method == "MPS":
                add("Bethe", s4["e1d_ba_" + tag])
            else:
                for ansatz in ("col", "fflo"):
                    prefix = "e1d" if panel == "6a" else "err1d"
                    add(
                        ansatz if panel == "6a" else ansatz + " / Bethe",
                        s4[f"{prefix}_{ansatz}_{tag}"],
                    )
                    if panel == "6b":
                        ref_grid, ref, eps = p["6a", "MPS", L, rho]
                        np.testing.assert_array_equal(grid, ref_grid)
                        add(
                            ansatz + " / published MPS",
                            *error_vs_publication(s4[f"e1d_{ansatz}_{tag}"], ref, eps),
                        )
        elif panel == "6c":
            grid = s4["U"]
            add("fflo", s4[f"e2d_{round(rho * 100):03d}"])
        elif panel == "6d":
            grid = s4["u_rep_6d"]
            add("FGS", s4["d_rep_half_6d"])
    write_rows(OUT / "2308_06700_comparison.csv", rows, lineterminator="\n")


if __name__ == "__main__":
    stages = ("1_two_body", "2_1d", "3_2d", "4_imbalanced")
    compare(
        *(dict(np.load(OUT / "data_2308" / f"stage{stage}.npz")) for stage in stages)
    )
