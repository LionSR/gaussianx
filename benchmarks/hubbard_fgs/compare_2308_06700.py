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
                (float(r["U"]), float(r["published"]), float(r["reading"]))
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


def check_published_ratios(curves):
    r"""Compare separately drawn energies and relative errors in the article alone.

    For $r=|1-a/b|$, the change in $r$ under perturbations of $a,b$
    bounded by $d_a,d_b$ is at most $(d_a+|a/b|d_b)/(|b|-d_b)$.
    The reading interval of the plotted error supplies another term.
    No local solution enters this consistency check.
    """
    sources = {"2c": "2a", "2d": "2b", "4c": "4a", "4d": "4b", "6b": "6a"}
    rows = []
    for (panel, kind, L, rho), (grid, ratios, dr) in curves.items():
        if kind != "error":
            continue
        energy_panel = sources[panel]
        method = "QMC" if panel.startswith("4") else "MPS"
        energies = curves.get((energy_panel, "FGS", L, rho))
        references = curves.get((energy_panel, method, L, rho))
        known = energies is not None and references is not None
        if known:
            np.testing.assert_array_equal(grid, energies[0])
            np.testing.assert_array_equal(grid, references[0])
            a, da = energies[1:]
            b, db = references[1:]
            ratio, reference_bound = error_vs_publication(a, b, db)
            allowance = dr + reference_bound + da / (np.abs(b) - db)
        for i, u in enumerate(grid):
            delta = ratio[i] - ratios[i] if known else None
            rows.append(
                dict(
                    panel=panel,
                    energy_panel=energy_panel,
                    L=L,
                    rho=rho,
                    U=u,
                    method=method,
                    published_ratio=ratios[i],
                    ratio_reading=dr[i],
                    gaussian=a[i] if known else None,
                    gaussian_reading=da[i] if known else None,
                    reference=b[i] if known else None,
                    reference_reading=db[i] if known else None,
                    from_energies=ratio[i] if known else None,
                    difference=delta,
                    allowance=allowance[i] if known else None,
                    status=(
                        "unavailable"
                        if not known
                        else "overlap"
                        if abs(delta) <= allowance[i]
                        else "separated"
                    ),
                )
            )
    write_rows(OUT / "2308_06700_published_ratios.csv", rows)


def shared_ring(p, s2):
    """Test every pairing of the energies for the same half-filled ring.

    Both relative-error curves must be met at the same ratio. Intersect
    their intervals first. Only the two directly read MPS denominators
    enter, including when a relative error is inconsistent with them.
    """

    def values(panel, method):
        u, v, d = p[panel, method, 60, 0.5]
        np.testing.assert_array_equal(u, s2["U"])
        return v, d

    a, da = values("2d", "error")
    b, db = values("6b", "error")
    low = np.maximum(0, np.maximum(a - da, b - db))
    high = np.minimum(a + da, b + db)
    baseline = s2["e_gs_half_L60"]
    numerators = {
        "2b": values("2b", "FGS"),
        "6a": values("6a", "FGS"),
        "calculated": (baseline, np.zeros_like(baseline)),
    }
    refs = {panel: values(panel, "MPS") for panel in ("2b", "6a")}

    def agreements(series):
        x, dx = series["2b"]
        y, dy = series["6a"]
        return abs(x - y) <= dx + dy

    same_gaussian = agreements(numerators)
    same_mps = agreements(refs)
    rows = []
    for name, (e, de) in numerators.items():
        for panel, (ref, dr) in refs.items():
            ratio, _ = error_vs_publication(e, ref, dr)
            # Extrema of e/ref on the reading rectangle occur at its corners.
            corners = np.array(
                [(e + i * de) / (ref + j * dr) for i in (-1, 1) for j in (-1, 1)]
            )
            left, right = corners.min(axis=0), corners.max(axis=0)
            lo = np.maximum(0, np.maximum(1 - right, left - 1))
            hi = np.maximum(1 - left, right - 1)
            for i, u in enumerate(s2["U"]):
                rows.append(
                    dict(
                        U=u,
                        gaussian_source=name,
                        mps_source=panel,
                        gaussian=e[i],
                        gaussian_reading=de[i],
                        mps=ref[i],
                        mps_reading=dr[i],
                        gaussian_agreement=same_gaussian[i],
                        mps_agreement=same_mps[i],
                        ratio_2d=a[i],
                        ratio_6b=b[i],
                        common_lower=low[i],
                        common_upper=high[i],
                        ratio=ratio[i],
                        lower=lo[i],
                        upper=hi[i],
                        overlap=max(low[i], lo[i]) <= min(high[i], hi[i]),
                    )
                )
    write_rows(OUT / "2308_06700_shared_ring.csv", rows)


def compare(s1, s2, s3, s4):
    p = published()
    check_published_ratios(p)
    shared_ring(p, s2)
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
                if x == 0 and calc.startswith("collinear"):
                    # At U = 0 both trial families use the same free determinant.
                    continue
                label = calc.replace("spin mixed", "free") if x == 0 else calc
                rows.append(
                    dict(
                        panel=panel,
                        paper=method,
                        calculation=label,
                        L=L,
                        rho=rho or "",
                        U=int(x) if x.is_integer() else x,
                        published=f"{r:.8f}",
                        calculated=f"{v:.10f}",
                        difference=f"{v - r:.10f}",
                        reading=f"{a:.8f}",
                    )
                )

        if panel[0] == "1":
            dim = 1 if panel == "1a" else 2
            if method == "infinite":
                base = s1["u_exact_pts"]
                sel = np.isin(base, u)
                grid = base[sel]
                add("thermodynamic", s1[f"eb_{dim}d_exact_pts"][sel])
            elif method == "inset":
                grid = s1[f"u_zoom_{dim}d"][[0, -1]]
                add("FGS", s1[f"eb_{dim}d_zoom_L{L}"][[0, -1]])
                values = s1[f"eb_{dim}d_L{L}"][::4]
                add(
                    "segment between integer couplings",
                    np.interp(grid, s1["u_dense"][::4], values),
                )
            else:
                grid = s1["u_dense"][::4]
                add("FGS", s1[f"eb_{dim}d_L{L}"][::4])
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
            if method == "MPS":
                add("Bethe", s2["d_ba_" + tail])
            else:
                add("FGS", s2["d_gs_" + tail])
        elif panel in ("4a", "4b") and method == "FGS":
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
        elif panel in ("5a", "5b") and method == "FGS":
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
                for ansatz in ("col", "mixed"):
                    label = "collinear" if ansatz == "col" else "spin mixed"
                    prefix = "e1d" if panel == "6a" else "err1d"
                    add(
                        label if panel == "6a" else label + " / Bethe",
                        s4[f"{prefix}_{ansatz}_{tag}"],
                    )
                    if panel == "6b":
                        ref_grid, ref, eps = p["6a", "MPS", L, rho]
                        np.testing.assert_array_equal(grid, ref_grid)
                        add(
                            label + " / published MPS",
                            *error_vs_publication(s4[f"e1d_{ansatz}_{tag}"], ref, eps),
                        )
        elif panel == "6c":
            grid = s4["U"]
            add("spin mixed", s4[f"e2d_{round(rho * 100):03d}"])
        elif panel == "6d":
            grid = s4["u_rep_6d"]
            add("FGS", s4["d_rep_half_6d"])
    write_rows(OUT / "2308_06700_comparison.csv", rows, lineterminator="\n")


if __name__ == "__main__":
    if __package__:
        from .reproduce_2308_06700 import summarize
    else:
        from reproduce_2308_06700 import summarize
    compare(*summarize(write=False))
