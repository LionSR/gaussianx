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

from gaussianx.experiment import read_arrays, write_arrays, write_rows

OUT = Path(__file__).parent


def load_stage(path):
    """Read the NetCDF file or an earlier archive for a stage not yet rerun."""
    if path.exists():
        return read_arrays(path, as_dict=True)
    with np.load(path.with_suffix(".npz")) as data:
        return {k: data[k] for k in data if not k.startswith("dmrg_")}


def save_stage(path, data):
    """Save each curve with the actual grid used in the calculation."""
    import xarray as xr

    grids = {
        "U",
        "u_dense",
        "u_exact_pts",
        "u_zoom_1d",
        "u_zoom_2d",
        "rhos_5c",
        "u_5c",
        "u_rep_6d",
    }
    fields = {}
    axes = {k: v for k, v in data.items() if k in grids}
    for key, values in data.items():
        if key in grids:
            continue
        if key in ("wall_s", "riemannian_max_diff"):
            axes["run"] = [0]
            dims = ("run",)
        elif key == "d_5c":
            dims = ("rhos_5c", "u_5c")
        elif key == "d_rep_half_6d":
            dims = ("u_rep_6d",)
        elif key.startswith("eb_"):
            if "zoom" in key:
                dims = ("u_zoom_1d" if "_1d_" in key else "u_zoom_2d",)
            else:
                dims = ("u_exact_pts" if key.endswith("_pts") else "u_dense",)
        else:
            dims = ("U",)
        fields[key] = (dims, values)
    ds = xr.Dataset(
        fields,
        coords=axes,
        attrs={
            "source": "Gaussian calculations and published comparisons for arXiv:2308.06700v1",
            "description": "Many-body energies and occupancies per site. Binding energies per pair. "
            "The QMC values are published points. Wall times are in seconds.",
        },
    )
    for name in ds.variables:
        energy = (
            name.startswith(("eb_", "e_", "e1d_", "e2d_"))
            or name in (grids - {"rhos_5c"})
            or name == "riemannian_max_diff"
        )
        ds[name].attrs["units"] = "s" if name == "wall_s" else "t" if energy else "1"
    write_arrays(path, ds)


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


def compare(s1, s2, s3, s4):
    p = published()
    check_published_ratios(p)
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
                    # Both orbital searches use one and the same free determinant.
                    continue
                label = calc.replace("spin mixed", "free") if x == 0 else calc
                rows.append(
                    dict(
                        panel=panel,
                        paper=method,
                        calculation=label,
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
            if method == "MPS":
                add("Bethe", s2["d_ba_" + tail])
            else:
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
                for ansatz in ("fflo",) if rho == 0.5 else ("col", "fflo"):
                    label = (
                        "balanced"
                        if rho == 0.5
                        else "spin mixed"
                        if ansatz == "fflo"
                        else "collinear"
                    )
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
            add(
                "balanced" if rho == 0.5 else "spin mixed",
                s4[f"e2d_{round(rho * 100):03d}"],
            )
        elif panel == "6d":
            grid = s4["u_rep_6d"]
            add("FGS", s4["d_rep_half_6d"])
    write_rows(OUT / "2308_06700_comparison.csv", rows, lineterminator="\n")


if __name__ == "__main__":
    stages = ("1_two_body", "2_1d", "3_2d", "4_imbalanced")
    compare(*(load_stage(OUT / "data_2308" / f"stage{stage}.nc") for stage in stages))
