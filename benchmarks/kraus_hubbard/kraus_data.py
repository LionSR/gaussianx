"""Physical coordinates and conventions for the three Kraus comparisons."""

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


def _save(path, a, coords, dims, units, description, paper="1005.5284v2"):
    variables = {}
    for key, values in a.items():
        if key in coords:
            continue
        variables[key] = (dims[key].split(), np.asarray(values))
    ds = xr.Dataset(
        variables,
        coords=coords,
        attrs={
            "source": "arXiv:" + paper,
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


def open_system(path, a):
    initial = ["matched", "tracial", "neel"]
    coords = dict(
        ts=a["ts"],
        positive_time=a["ts"][1:],
        site=np.arange(4),
        initial=initial,
        mode=np.arange(8),
        occupation_word=np.arange(256),
        nambu_row=np.arange(16),
        nambu_col=np.arange(16),
        intervals=a["intervals"],
        projection=["before evolution", "after one step"],
        trajectory=initial + ["discrete"],
        alphas=a["alphas"],
    )
    dims = dict(
        af_init="site",
        fm_final="site",
        initial_covariances="initial nambu_row nambu_col",
        channel="occupation_word mode",
        first_occupations="mode",
        occupations="positive_time mode",
        forward_check="",
        tangent="alphas",
        control="alphas",
    )
    for k in a:
        if k.startswith("interval_"):
            dims[k] = "intervals projection positive_time"
        elif k.endswith("_ex"):
            dims[k] = "ts"
        elif k.endswith(("_fgs", "_fro")):
            dims[k] = "trajectory ts"
    _save(
        path,
        a,
        coords,
        dims,
        dict(ts="1/t", positive_time="1/t"),
        "Fig. 2. Four sites, U/t = 4, kappa = 1. Exact and Gaussian spin counts, "
        "purities and Frobenius distances. intervals counts projections per time unit. "
        "The stored channel uses 20 steps per unit time. Modes are ordered by spin then momentum.",
        "1206.3102v2",
    )


def quartet(path, a):
    coords = dict(
        spin_axis=["x", "y", "z"],
        nambu_row=np.arange(400),
        nambu_col=np.arange(400),
        majorana_row=np.arange(400),
        majorana_col=np.arange(400),
        quartet=np.arange(50),
    )
    types = dict(
        axis="spin_axis",
        gamma="nambu_row nambu_col",
        O="majorana_row majorana_col",
        beta="quartet",
    )
    dims = {k: types[k.split("_")[0]] for k in a}
    units = {k: "radian" for k in a if k.startswith("beta_")}
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "Table I. The suffix gives U/t. gamma is the Gaussian Nambu covariance, "
        "O the Majorana rotation and beta the quartet angles. The spin axis is a unit vector.",
        "1305.4577v2",
    )


def profiles(path, a):
    coords = dict(
        spin_axis=["x", "y", "z"],
        translation=np.arange(100),
        dihedral=np.arange(8),
        x=np.arange(10),
        y=np.arange(10),
        kx=np.arange(10) * np.pi / 5,
        ky=np.arange(10) * np.pi / 5,
        path_index=np.arange(16),
        axial_distance=np.arange(1, 10),
    )
    dims = dict(
        axis="spin_axis",
        fitted_axis="spin_axis",
        cosine2="translation dihedral",
        rms="translation dihedral",
        origin="",
        symmetry="",
        paper_C="path_index",
        paper_S="path_index",
        paper_A="axial_distance",
    )
    for k in set(a) - set(dims):
        dims[k] = ("translation " if k.startswith("origins_") else "") + (
            "kx ky" if k.endswith("_S") or k == "S_k" else "x y"
        )
    _save(
        path,
        a,
        coords,
        dims,
        dict(kx="radian", ky="radian"),
        "Fig. 2. Correlations at U/t = 6 and 98 particles. "
        "Each translation denotes the origin in row-major order. "
        "The eight lattice operations reverse axes and optionally exchange them.",
        "1305.4577v2",
    )


def continuation(path, a):
    coords = dict(spin=["down", "up"], site=np.arange(100), orbital=np.arange(100))
    dims, units = {}, {}
    for k, v in a.items():
        if k.endswith("_orbitals"):
            dims[k] = "spin site orbital"
        else:
            n = len(v)
            dims[k] = f"pair_{n}"
            coords[dims[k]] = np.arange(n)
            units[k] = "radian"
    _save(
        path,
        a,
        coords,
        dims,
        units,
        "Table I. Real collinear orbital frames and geminal angles. "
        "The prefix of each variable identifies the run in 1305_4577_continuation.csv. "
        "Site indices are in row-major order.",
        "1305.4577v2",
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


def population_states(path, selected):
    """Provide one collinear frame at each selected interaction and number."""
    coords = dict(
        trial=np.arange(len(selected)),
        spin=["down", "up"],
        site=np.arange(100),
        orbital=np.arange(100),
        quartet=np.arange(50),
    )
    us, ns, *runs = zip(*selected.keys(), strict=True)
    if runs:
        coords["run"] = ("trial", list(runs[0]))
    orbitals, angles = zip(*selected.values(), strict=True)
    _save(
        path,
        dict(U=us, N=ns, orbitals=np.asarray(orbitals), beta=np.asarray(angles)),
        coords,
        dict(
            U="trial",
            N="trial",
            orbitals="trial spin site orbital",
            beta="trial quartet",
        ),
        dict(U="t", beta="radians"),
        "Table I. Real spin frames and quartet angles. "
        "Occupy N/2 pairs at the nearest integers to N/2 equally spaced points from 0 to 49. "
        "The columns of each spin frame are ordered in consecutive pairs.",
        "1305.4577v2",
    )
