"""Coordinates, units and conventions of the arrays for arXiv:1005.5284."""

import numpy as np
import xarray as xr

from gaussianx.experiment import read_arrays, write_arrays, write_rows


def load(path):
    """Return one in-memory array per observable or coordinate."""
    return {k: v.values for k, v in read_arrays(path).variables.items()}


def interval(x, dx, grid, y):
    """Curve `(grid, y)` at `x`, and its extrema over the reading interval `x - dx` to `x + dx`.

    `grid` ascends and the curve is linear between its points, so the extrema lie at the ends of the
    interval or at a grid point inside it.
    """
    samples = np.r_[np.interp([x - dx, x + dx], grid, y), y[abs(grid - x) <= dx]]
    return np.interp(x, grid, y), samples.min(), samples.max()


def _save(path, a, coords, dims, units, description):
    variables = {}
    for key, values in a.items():
        if key in coords:
            continue
        variables[key] = (dims[key].split(), np.asarray(values))
    ds = xr.Dataset(
        variables,
        coords=coords,
        attrs={
            "source": "arXiv:1005.5284v2",
            "description": description,
            "conventions": "Hopping t = 1. Lattice spacing = 1. Spin order down, up.",
        },
    )
    for key in ds.variables:
        ds[key].attrs["units"] = units.get(key, "1")
    write_arrays(path, ds)


def uniform(path, a):
    """Several figures sample the same branch on different beta grids."""
    coords = {
        k: a[k]
        for k in (
            "us_gs",
            "u_dense_fig2",
            "us_fig3",
            "mus_fig3_num",
            "mus_fig3_ex",
            "us_fig4",
            "betas_fig4_num",
            "betas_fig4_ex",
            "us_fig5",
            "betas_fig5",
            "betas_fig5_num",
            "mus_fig6",
            "us_fig6",
            "Ls_fig7",
            "us_fig7",
            "betas_fig13",
            "us_fig14",
            "betas_fig14",
            "thermal_beta",
        )
    }
    coords.update(
        abs_u=np.arange(11),
        momentum_index=np.arange(31),
        path_index=np.arange(16),
        separation=np.arange(10),
        beta_mott=a["betas_fig14"][1:],
        repulsion=np.arange(1, 11),
    )
    dims = dict(
        E_num_gs="us_gs",
        E_ex_gs="us_gs",
        P_num_gs="us_gs",
        P_ex_gs="us_gs",
        C0_gs="us_gs",
        conv_gs="abs_u",
        steps_gs="abs_u",
        residual_gs="abs_u",
        E_dense_fig2="u_dense_fig2",
        E_fig3_ex="us_fig3 mus_fig3_ex",
        E_fig3_num="us_fig3 mus_fig3_num",
        F_fig4_ex="us_fig4 betas_fig4_ex",
        F_fig4_num="us_fig4 betas_fig4_num",
        P_fig5_ex="us_fig5 betas_fig5",
        P_fig5_num="us_fig5 betas_fig5_num",
        beta_c_fig5="us_fig5",
        N_fig6="mus_fig6 us_fig6",
        P_fig6="mus_fig6 us_fig6",
        E_ghft_fig7="Ls_fig7 us_fig7",
        A_fig13="betas_fig13 separation",
        nk31_rep="repulsion momentum_index",
        Cy16_rep="repulsion path_index",
        Sk16_rep="repulsion path_index",
    )
    for k in a:
        if k not in coords and k.endswith("_fig3"):
            dims[k] = "us_fig3 mus_fig3_num"
        if k not in coords and k.startswith("thermal_"):
            dims[k] = "us_fig4 thermal_beta"
        if k.startswith("mott_"):
            dims[k] = "us_fig14 beta_mott"
        if k not in coords and k.endswith("_fig14"):
            dims[k] = "us_fig14 betas_fig14"
    units = {k: "1/t" for k in [*a, "beta_mott"] if "beta" in k}
    units.update(
        {k: "t" for k in coords if k.startswith(("u", "mu", "abs_u", "repulsion"))}
    )
    units.update(
        {
            k: "t"
            for k in dims
            if k.startswith(("E_", "F_")) or k.endswith(("_F", "_gap"))
        }
    )
    units["E_ghft_fig7"] = "t per site"
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "Periodic 10 by 10 square, except Ls_fig7. E and F are total energies "
        "including the shifts in Figs. 2 to 4. E_ghft_fig7 is unshifted per site. "
        "The correlation path goes from (0,0) via (5,0) and (5,5) back to (0,0). "
        "The momentum path goes from (0,0) via (pi,pi) and (pi,0) to (0,0).",
    )


def axis(path, a):
    coords = dict(
        u=a["u"],
        path_index=np.arange(16),
        momentum_index=np.arange(31),
        initial=["collinear", "perturbed"],
    )
    dims = {
        k: {1: "u", 16: "u path_index", 31: "u momentum_index", 2: "u initial"}[
            v.shape[1] if v.ndim == 2 else 1
        ]
        for k, v in a.items()
    }
    _save(
        path,
        a,
        coords,
        dims,
        dict(u="t", E_xy="t", E_z="t", start_energy="t"),
        "Figs. 8 to 11. Total energies on a periodic 10 by 10 lattice. "
        "C and S follow (0,0), (5,0), (5,5), (0,0). n_k follows (0,0), "
        "(pi,pi), (pi,0), (0,0). cos2 is fitted to C alone.",
    )


def maps(path, a):
    coords = {k: a[k] for k in ("Vts", "mus", "us")}
    dims = {k: "Vts mus us" for k in a}
    units = {k: "t" for k in a if k in coords or k.endswith("energy")}
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "10 by 10 square, periodic at zero curvature and open in a quadratic trap. "
        "Curvature, potential and interaction "
        "on the printed grids of Figs. 15 and 17. Energies are total grand potentials.",
    )


def trapped(path, a):
    coords = {
        k: a[k]
        for k in ("Vts_fig16", "Vts_trap", "us_fig18", "us_fig19", "betas_fig19")
    }
    units = {k: "t" for k in coords}
    units["betas_fig19"] = "1/t"
    units.update(kx="radian", ky="radian")
    k = np.fft.fftshift(np.fft.fftfreq(10)) * 2 * np.pi
    coords.update(
        x=np.arange(10),
        y=np.arange(10),
        kx=k,
        ky=k,
        site_down=np.arange(100),
        site_up=np.arange(100),
    )
    dims = {}
    for name in set(a) - set(coords):
        if "fig16" in name:
            dims[name] = "Vts_fig16 x y" if name.startswith("profiles") else "Vts_fig16"
        if "fig18" in name:
            dims[name] = "Vts_trap us_fig18"
        if "fig19" in name:
            dims[name] = (
                "us_fig19 betas_fig19"
                if name.endswith("_weak")
                else "us_fig19 Vts_trap betas_fig19"
            )
        if "fig20" in name:
            dims[name] = (
                "Vts_trap site_down site_up"
                if name.startswith("Z_du")
                else "Vts_trap kx ky"
            )
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "Figs. 16 and 18 to 20 on a 10 by 10 lattice. P is pairing per particle. "
        "The suffix nominal selects the printed potential. The suffix half_curvature "
        "uses half the labelled trap curvature. Fig. 16 uses U/t = -5 and Fig. 20 uses -6. "
        "Z_du is the down-up Thouless block, with site number 10*x+y.",
    )


def ramps(path, a):
    coords = dict(progress=np.linspace(0, 1, 401), r21_u_ref=a["r21_u_ref"])
    dims = {k: ("progress" if v.size == 401 else "") for k, v in a.items()}
    dims["r21_E_ref"] = "r21_u_ref"
    units = {k: "t" for k in a if "_E_" in k or "_u_" in k or "_Vt_" in k}
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "Figs. 21 to 24. Fraction of each sweep or leg from zero to one. "
        "The final integer gives T in inverse hopping units. The rate prefix selects "
        "the inferred sweep speed. E is the total shifted energy, N the total number.",
    )


def sectors(path, a):
    """One row per determinant, including superseded attempts."""
    keys = list(a)
    write_rows(path, zip(*(a[k] for k in keys), strict=True), keys, lineterminator="\n")


def doped(path, densities, rows):
    labels = [r["run"] + "/" + r["start"] for r in rows]
    if len(set(labels)) != len(labels):
        raise ValueError("Repeated density profile")
    a = dict(density=np.concatenate(list(densities.values())).reshape(-1, 10, 10))
    coords = dict(trial=labels, x=np.arange(10), y=np.arange(10))
    _save(
        path,
        a,
        coords,
        dict(density="trial x y"),
        {},
        "Fig. 12. Total local density per site. Trial labels give the run and initial "
        "state in the order of the rows of 1005_5284_fig12_flow.csv.",
    )


def modulations(path, densities, configs, names):
    coords = dict(
        run=list(densities),
        sector=np.arange(5),
        initial=names,
        spin=["down", "up"],
        x=np.arange(10),
        y=np.arange(10),
    )
    a = dict(
        density=np.stack(list(densities.values())).reshape(-1, 5, 12, 2, 10, 10),
        particles=np.stack([c.first + 2 * np.arange(c.count) for c in configs]),
        seed=np.asarray([c.seed for c in configs]),
    )
    _save(
        path,
        a,
        coords,
        dict(density="run sector initial spin x y", particles="run sector", seed="run"),
        {},
        "Figs. 12 and 15. Periodic 10 by 10 square, U/t = 6. "
        "Spin-resolved site density for each particle number and initial wall.",
    )


def trap_fields(path, rows, fields, *, maps=False, sensitivity=False):
    """Archive the centres of the balls used in the interval calculation."""
    table = "1005_5284_map_bounds.csv" if maps else "1005_5284_trap_bounds.csv"
    if sensitivity:
        table = "1005_5284_trap_sensitivity.csv"
    coords = dict(run=[r["run"] for r in rows], x=np.arange(10), y=np.arange(10))
    _save(
        path,
        dict(
            density=fields[:, 0].reshape(-1, 10, 10),
            amplitude=fields[:, 1].reshape(-1, 10, 10),
        ),
        coords,
        dict(density="run x y", amplitude="run x y"),
        {},
        ("Figs. 15 and 17. " if maps else "Fig. 18. ")
        + "Trial density per spin and nonnegative local pair amplitude. "
        + "Potentials and bounds are indexed by run in "
        + table
        + ".",
    )


def normal_trials(path, rows, density):
    """Per-spin densities used as trials for the bounds at positive coupling."""
    _save(
        path,
        dict(density=density.reshape(-1, 10, 10)),
        dict(run=[r["run"] for r in rows], x=np.arange(10), y=np.arange(10)),
        dict(density="run x y"),
        {},
        "Fig. 18. Final normal iterates. Convergence flags and potentials "
        "are indexed by run in 1005_5284_repulsive_bounds.csv.",
    )
