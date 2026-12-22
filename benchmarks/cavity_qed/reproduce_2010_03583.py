"""Reproduce Ashida, Imamoglu & Demler (PRL 126, 153603 (2021), arXiv:2010.03583v3).

Stages `fig1`, `fig2`, `fig2_stated_depth`, `fig3` and `figS2` write `data/*.nc`, and `figS1` writes a
table of its closed form. Each numerical stage repeats part of its calculation at other settings and stores
the differences and its wall time in `data/convergence_<stage>.csv`.
`--plot-only` draws Figs. 1, 2, 3, S1 and S2 from the stored arrays.

    python benchmarks/cavity_qed/reproduce_2010_03583.py              # all stages, then plots
    python benchmarks/cavity_qed/reproduce_2010_03583.py fig3 figS2   # selected stages, no plots
    python benchmarks/cavity_qed/reproduce_2010_03583.py --plot-only
    python benchmarks/cavity_qed/reproduce_2010_03583.py --quick      # coarse grids, same code path

Lattice depth. The captions of Figs. 1 and 2 give v = 5 and d = 4 in units
omega_c = hbar = m = 1. The plotted energies follow v = 5/d^2 = 5/16. Figs. 1 and 2 use
5/16, and `fig2_stated_depth` repeats Fig. 2 at the stated v = 5.

Double well. The AD-frame matter basis needs up to 160 states below g = 4, where the
displacement xi_g * pi is comparable to the well separation. Both frames use the published
photon cutoff 100 at every coupling. The `fig3` stage saves each coupling as it finishes
and resumes from `data/checkpoints/`.
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.experiment import Config, Run, cache_or_run, read_arrays, write_arrays, write_rows
from gaussianx.models import cavity_qed
from gaussianx.transformations import ad_frame_params

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"
ASSETS_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "ashida_2021_cavity_qed"

D_LAT = 4.0
V_STATED = 5.0
V_INFERRED = V_STATED / D_LAT**2
K_EDGE = math.pi / D_LAT
WELLS = {"deep": (50.0, 95.0), "shallow": (3.0, 3.85)}
G_SWITCH = 4.0  # below: wide AD matter basis; above: localized states
WIDE_BASIS = {"deep": 160, "shallow": 96}  # AD matter states below G_SWITCH, from the convergence scan
DW_GRID = dict(n_grid=480, x_max=4.0)
FIG2_PANELS = {"a": (0.1, 24), "b": (1.0, 24), "c": (10.0, 24), "d": (100.0, 16)}
FIG2_TB_COUPLINGS = (0.1, 1.0, 2.0, 10.0)
S2_COUPLINGS = (2.0, 5.0, 10.0, 50.0)
# Dimension names of the stored arrays; `v` is a scalar. "level" counts energies upward at fixed
# momentum and coupling, and "model" is exact, AD tight binding, Coulomb tight binding.
DIMS = {
    "fig1": {
        "g": ("g",), "k": ("k",), "spec": ("g", "k", "level"), "xi": ("g",),
        "g_var": ("g_var",), "e_var": ("g_var",), "n_var": ("g_var",),
    },
    "fig2": {
        "k": ("k",),
        "bare": ("k", "level_bare"),
        **{f"bands_{panel}": ("k", f"level_{panel}") for panel in FIG2_PANELS},
        **{f"tb_{g:g}": ("model", "k") for g in FIG2_TB_COUPLINGS},
    },
    "fig3": {
        "g_ad": ("g_ad",), "g_pzw": ("g_pzw",),
        **{f"ad_{well}": ("g_ad", "level") for well in WELLS},
        **{f"pzw_{well}": ("g_pzw", "level") for well in WELLS},
    },
    "figS2": {"n_c": ("n_c",), "g": ("g",), "ad": ("g", "n_c", "level"), "pzw": ("g", "n_c", "level")},
}
FIG1_LEVELS = 25  # levels per momentum drawn in Fig. 1, counted from the published fan at g = 5, 20 and 100


def lattice_cutoffs(g: float, scale: float = 1.0) -> dict[str, int]:
    """Plane-wave and photon cutoffs: photons matter below g = 5, localized states above."""
    m_cut, n_c = (32, 20) if g < 5.0 else (96, 8)
    return dict(m_cut=round(scale * m_cut), n_c=round(scale * n_c))


def write_csv(name: str, rows: list[dict]) -> None:
    write_rows(OUT_DIR / name, rows)


def record(rows: list[dict], stage: str, quantity: str, value: float, settings: str) -> None:
    rows.append(dict(stage=stage, quantity=quantity, value=f"{value:.3e}", settings=settings))
    print(f"  [{stage}] {quantity}: {value:.3e} ({settings})", flush=True)


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------


def lattice_sweep(k, g, *, v: float, n_states: int, scale: float = 1.0) -> np.ndarray:
    """Spectrum on a (g, k) grid. Each cutoff regime compiles once."""
    k, g = jnp.asarray(k), np.asarray(g, dtype=float)
    out = np.empty((g.size, k.size, n_states))
    for low in (True, False):
        mask = (g < 5.0) == low
        if mask.any():
            cutoffs = lattice_cutoffs(g[mask][0], scale)
            solve = jax.jit(
                jax.vmap(
                    jax.vmap(
                        lambda kk, gg: cavity_qed.periodic_cavity_spectrum(
                            kk, gg, v=v, d=D_LAT, n_states=n_states, **cutoffs
                        ),
                        in_axes=(0, None),
                    ),
                    in_axes=(None, 0),
                )
            )
            out[mask] = np.concatenate([solve(k, chunk) for chunk in np.array_split(g[mask], max(1, mask.sum() // 8))])
    return out


def compute_fig1(quick: bool, checks: list[dict]) -> None:
    g = np.geomspace(1e-2, 1e2, 21 if quick else 161)
    k = np.linspace(0.0, K_EDGE, 6)
    n_states, window = 48, 4.8
    spec = lattice_sweep(k, g, v=V_INFERRED, n_states=n_states)
    sample = g[:: 2 if quick else 8]
    coarse = spec[:: 2 if quick else 8]
    fine = lattice_sweep(k, sample, v=V_INFERRED, n_states=n_states, scale=1.3)
    record(checks, "fig1", "levels below 4.8", np.abs(fine - coarse)[coarse < window].max(), "cutoffs x1.3")

    g_var = g[:: 2 if quick else 16]
    var = jax.jit(jax.vmap(lambda gg: cavity_qed.ad_gaussian_photon_periodic(gg, v=V_INFERRED, d=D_LAT, m_cut=96)))(
        jnp.asarray(g_var)
    )
    exact = spec[:: 2 if quick else 16, 0, 0]
    gap = np.asarray(var.energy) - exact
    record(checks, "fig1", "min of Gaussian bound minus exact", gap.min(), "k = 0")
    write_arrays(
        DATA_DIR / "fig1.nc",
        dict(
            g=g, k=k, spec=spec, xi=np.asarray(ad_frame_params(g).xi_g),
            g_var=g_var, e_var=np.asarray(var.energy), n_var=np.asarray(var.mean_photon_number),
        ),
        DIMS["fig1"],
    )
    write_csv(
        "fig1_periodic_spectrum.csv",
        [
            dict(
                g=f"{gg:.6g}", xi_g=f"{float(ad_frame_params(gg).xi_g):.6f}",
                E0_k0=f"{e0:.6f}", E_boson_gaussian_k0=f"{ev:.6f}", var_gap=f"{ev - e0:.3e}", gaussian_n_ph=f"{n:.3e}",
            )
            for gg, e0, ev, n in zip(g_var, exact, np.asarray(var.energy), np.asarray(var.mean_photon_number), strict=True)
        ],
    )


def compute_fig2(v: float, name: str, quick: bool, checks: list[dict]) -> None:
    k = np.linspace(-K_EDGE, K_EDGE, 21 if quick else 81)
    data: dict[str, np.ndarray] = dict(k=k, v=np.asarray(v))
    bare = jax.vmap(lambda kk: cavity_qed.periodic_bloch_bands(kk, v=v, d=D_LAT, m_cut=32)[0][:8])(jnp.asarray(k))
    data["bare"] = np.sort((np.asarray(bare)[:, :, None] + np.arange(6)).reshape(k.size, -1), axis=-1)[:, :24]
    for panel, (g, n_states) in FIG2_PANELS.items():
        data[f"bands_{panel}"] = lattice_sweep(k, [g], v=v, n_states=n_states)[0]
        fine = lattice_sweep(k[::10], [g], v=v, n_states=n_states, scale=1.3)[0]
        record(checks, name, f"panel ({panel}) bands", np.abs(fine - data[f"bands_{panel}"][::10]).max(), "cutoffs x1.3")
    kj = jnp.asarray(k)
    rows = []
    for g in FIG2_TB_COUPLINGS:
        cutoffs = lattice_cutoffs(g)
        # Panels (a-c) already hold the lowest band at three of these couplings.
        panel = next((name for name, (g_panel, _) in FIG2_PANELS.items() if g_panel == g), None)
        exact = data[f"bands_{panel}"][:, 0] if panel else lattice_sweep(k, [g], v=v, n_states=1)[0, :, 0]
        ad = np.asarray(cavity_qed.periodic_ad_tight_binding_spectrum(kj, g, v=v, d=D_LAT, **cutoffs))
        coulomb = np.asarray(
            cavity_qed.periodic_coulomb_tight_binding_spectrum(kj, g, v=v, d=D_LAT, m_cut=cutoffs["m_cut"])
        )
        data[f"tb_{g:g}"] = np.stack([exact, ad, coulomb])
        mid = k.size // 2
        rows.append(
            dict(
                g=g, v=v, exact_k0=f"{exact[mid]:.6f}", exact_kpi=f"{exact[-1]:.6f}",
                ad_tb_k0=f"{ad[mid]:.6f}", ad_tb_kpi=f"{ad[-1]:.6f}",
                coulomb_tb_k0=f"{coulomb[mid]:.6f}", coulomb_tb_kpi=f"{coulomb[-1]:.6f}",
                max_ad_tb_err=f"{np.abs(ad - exact).max():.3e}", max_coulomb_tb_err=f"{np.abs(coulomb - exact).max():.3e}",
            )
        )
    write_arrays(DATA_DIR / f"{name}.nc", data, DIMS["fig2"])
    write_csv(f"{name}_tight_binding.csv", rows)


def double_well_gaps(g, *, well: str, frame: str, n_m: int, n_c: int, levels: int = 6):
    """The lowest excitation energies of one well: six in Fig. 3, seven in Fig. S2."""
    lam, mu = WELLS[well]
    e = cavity_qed.double_well_cavity_spectrum(
        g, lam=lam, mu=mu, n_m=n_m, n_c=n_c, frame=frame, n_states=levels + 1, **DW_GRID
    )
    return e[1:] - e[0]


class DoubleWellSweep(Config):
    """Identity of one checkpointed double-well coupling sweep."""

    well: str
    frame: str
    n_m: int
    n_c: int
    levels: int = 6
    g: tuple[float, ...] = ()


def double_well_sweep(
    g, *, checkpoint: bool = False, checkpoint_root: Path | None = None, **settings
) -> np.ndarray:
    """Excitation energies on a coupling grid, compiled once; checkpoints via `experiment.Run.checkpointed`."""
    g_arr = np.asarray(g, dtype=np.float64)
    solve = jax.jit(lambda gg: double_well_gaps(gg, **settings))
    if not checkpoint:
        return np.stack([np.asarray(solve(gg), dtype=np.float64) for gg in g_arr])
    levels = int(settings.get("levels", 6))
    cfg = DoubleWellSweep(g=tuple(float(x) for x in g_arr), **settings)

    def _compute(run: Run):
        init = (np.int64(0), np.zeros((g_arr.size, levels), dtype=np.float64))

        def advance(carry):
            idx, gaps = carry
            i = int(idx)
            out = gaps.copy()
            out[i] = np.asarray(solve(g_arr[i]), dtype=np.float64)
            return np.int64(i + 1), out

        _, gaps = run.checkpointed(init, advance, lambda carry: int(carry[0]) >= g_arr.size)
        return {"n_couplings": int(g_arr.size)}, {"gaps": gaps}

    root = DATA_DIR / "checkpoints" if checkpoint_root is None else checkpoint_root
    return cache_or_run(cfg, _compute, root=root).load_arrays()["gaps"]


def ad_sweep(g: np.ndarray, well: str, scale: float = 1.0, checkpoint: bool = False) -> np.ndarray:
    """AD frame at photon cutoff 100: wide matter basis below `G_SWITCH`, 48 states above."""
    out = np.empty((g.size, 6))
    for mask, n_m in ((g < G_SWITCH, WIDE_BASIS[well]), (g >= G_SWITCH, 48)):
        if mask.any():
            out[mask] = double_well_sweep(
                g[mask], checkpoint=checkpoint, well=well, frame="ad", n_m=2 * round(scale * n_m / 2), n_c=100
            )
    return out


def compute_fig3(quick: bool, checks: list[dict]) -> None:
    g_ad = np.geomspace(1e-2, 1e2, 13 if quick else 97)
    g_pzw = g_ad[::3]
    data: dict[str, np.ndarray] = dict(g_ad=g_ad, g_pzw=g_pzw)
    rows = []
    for well in WELLS:
        data[f"ad_{well}"] = ad = ad_sweep(g_ad, well, checkpoint=True)
        data[f"pzw_{well}"] = pzw = double_well_sweep(g_pzw, well=well, frame="pzw", n_m=32, n_c=100)
        # Converged frames agree. Below g = 4 the PZW frame has converged at n_c = 100.
        low = g_pzw < G_SWITCH
        record(checks, "fig3", f"{well} AD minus PZW below g = 4", np.abs(ad[::3][low] - pzw[low]).max(), f"{low.sum()} couplings, n_c = 100")
        if not quick:
            wide = double_well_sweep(g_pzw[::4], well=well, frame="pzw", n_m=64, n_c=100)
            record(checks, "fig3", f"{well} PZW, matter states", np.abs(wide - pzw[::4]).max(), "n_m 32 -> 64, n_c = 100")
            high = g_ad >= G_SWITCH
            record(
                checks, "fig3", f"{well} AD above g = 4, matter states",
                np.abs(ad_sweep(g_ad[high][::6], well, scale=1.5) - ad[high][::6]).max(), "n_m 48 -> 72, n_c = 100",
            )
        rows += [
            dict(well=well, lam=WELLS[well][0], mu=WELLS[well][1], g=f"{gg:.6g}")
            | {f"ad_E{j + 1}": f"{a[j]:.6f}" for j in range(3)}
            | {f"pzw_E{j + 1}": f"{p[j]:.6f}" for j in range(3)}
            for gg, a, p in zip(g_pzw, ad[::3], pzw, strict=True)
        ]
    write_arrays(DATA_DIR / "fig3.nc", data, DIMS["fig3"])
    write_csv("fig3_double_well_spectra.csv", rows)
    shutil.rmtree(DATA_DIR / "checkpoints", ignore_errors=True)


def polarization_lengths() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form xi_g for linear and circular polarization (Fig. S1)."""
    g = np.geomspace(1e-2, 1e2, 200)
    return (
        g,
        np.asarray(ad_frame_params(g).xi_g),
        np.asarray(ad_frame_params(g, polarization="circular").xi_g),
    )


def compute_figS1(quick: bool, checks: list[dict]) -> None:
    write_csv(
        "figS1_xi_polarization.csv",
        [
            dict(g=f"{a:.6g}", xi_linear=f"{b:.6f}", xi_circular=f"{c:.6f}")
            for a, b, c in zip(*(x[::10] for x in polarization_lengths()), strict=True)
        ],
    )


def compute_figS2(quick: bool, checks: list[dict]) -> None:
    cutoffs = np.asarray([0, 2, 8, 20] if quick else [*range(0, 21, 2), *range(24, 101, 4)])
    data: dict[str, np.ndarray] = dict(n_c=cutoffs, g=np.asarray(S2_COUPLINGS))
    rows = []
    for frame in ("ad", "pzw"):
        # Every cutoff is a new matrix shape, so these few points run without compilation.
        data[frame] = np.asarray(
            [
                [
                    double_well_gaps(
                        g, well="shallow", frame=frame, n_c=int(n_c), levels=7,
                        n_m=32 if frame == "pzw" else (WIDE_BASIS["shallow"] if g < G_SWITCH else 48),
                    )
                    for n_c in cutoffs
                ]
                for g in S2_COUPLINGS
            ]
        )
    for i, g in enumerate(S2_COUPLINGS):
        record(checks, "figS2", f"g = {g:g}: AD at the largest cutoff minus n_c = 8", np.abs(data["ad"][i, -1] - data["ad"][i, list(cutoffs).index(8)]).max(), "shallow well")
        record(checks, "figS2", f"g = {g:g}: PZW minus AD at the largest cutoff", np.abs(data["pzw"][i, -1] - data["ad"][i, -1]).max(), "shallow well")
        rows += [
            dict(g=g, n_c=int(n_c))
            | {f"ad_E{j + 1}": f"{data['ad'][i, c, j]:.6f}" for j in range(3)}
            | {f"pzw_E{j + 1}": f"{data['pzw'][i, c, j]:.6f}" for j in range(3)}
            for c, n_c in enumerate(cutoffs)
        ]
    write_arrays(DATA_DIR / "figS2.nc", data, DIMS["figS2"])
    write_csv("figS2_cutoff_convergence.csv", rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

AD_BLUE, PZW_RED, DARK = "#1d2b64", "#c62828", "#1a1a1a"


def save(fig, stem: str) -> None:
    from gaussianx import plotting

    plotting.savefig(fig, OUT_DIR / f"{stem}.pdf", webp=ASSETS_DIR / f"{stem}.webp", close=True)


def k_colors():
    import matplotlib as mpl

    return mpl.colormaps["viridis"], mpl.colors.Normalize(vmin=0.0, vmax=K_EDGE)


def plot_fig1() -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    d = read_arrays(DATA_DIR / "fig1.nc", as_dict=True)
    cmap, norm = k_colors()
    fig = plt.figure(figsize=(6.4, 6.2), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.0, 3.3])
    top.plot(d["g"], d["xi"], color=DARK, lw=1.6)
    top.set(ylabel=r"$\xi_g$", ylim=(0.0, 0.48), yticks=[0.0, 0.2, 0.4])
    top.text(28.0, 0.20, r"$\propto 1/g^{1/2}$", fontsize=10.5)
    for ik in reversed(range(d["k"].size)):
        bottom.plot(d["g"], d["spec"][:, ik, :FIG1_LEVELS], color=cmap(norm(d["k"][ik])), lw=0.9, alpha=0.92)
    bottom.set(
        xscale="log", yscale="log", xlim=(1e-2, 1e2), ylim=(0.05, 4.8),
        xlabel=r"Coupling strength $g/\omega_c$", ylabel=r"Energy $E/\omega_c$",
    )
    bottom.text(38.0, 0.62, r"$\propto 1/g$", fontsize=11.0)
    cax = bottom.inset_axes([0.16, 0.11, 0.032, 0.20])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0.0, K_EDGE])
    bar.set_ticklabels([r"$0$", r"$\pi/d$"])
    cax.yaxis.set_ticks_position("left")
    cax.set_ylabel(r"$k$", rotation=0, labelpad=12, fontsize=10)
    save(fig, "repro_fig1_periodic_spectrum")


def plot_fig2(name: str, stem: str) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    d = read_arrays(DATA_DIR / f"{name}.nc", as_dict=True)
    k = d["k"]
    cmap, norm = k_colors()

    def colored(ax, y, lw):
        points = np.stack([k, y], axis=-1)[:, None]
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        ax.add_collection(
            mpl.collections.LineCollection(segments, cmap=cmap, norm=norm, array=np.abs(0.5 * (k[:-1] + k[1:])), linewidths=lw)
        )

    fig = plt.figure(figsize=(10.2, 6.0), layout="constrained")
    axes = fig.subplot_mosaic([["a", "b", "e"], ["c", "d", "e"]], width_ratios=[1.0, 1.0, 1.05])
    limits = {"a": (0.0, 5.2, 1.0), "b": (0.0, 5.2, 1.0), "c": (0.0, 0.78, 1.0), "d": (0.0, 10.0, 100.0)}
    titles = {"a": r"$g/\omega_c = 10^{-1}$", "b": r"$g/\omega_c = 1$", "c": r"$g/\omega_c = 10$", "d": r"$g/\omega_c = 10^2$"}
    ticks = dict(xlim=(-K_EDGE, K_EDGE), xticks=[-K_EDGE, 0.0, K_EDGE], xticklabels=[r"$-\pi/d$", r"$0$", r"$\pi/d$"])
    pill = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.86)
    for panel, (low, high, scale) in limits.items():
        ax = axes[panel]
        if panel != "d":
            ax.plot(k, d["bare"], color="#9e9e9e", ls="--", lw=0.7, alpha=0.8)
        for band in (scale * d[f"bands_{panel}"]).T:
            colored(ax, band, 1.15)
        ax.set(ylim=(low, high), **ticks)
        ax.set_ylabel(r"Energy [$\times 10^{-2}$]" if panel == "d" else r"Energy $E/\omega_c$")
        if panel in "cd":
            ax.set_xlabel(r"Wavevector $k$")
        ax.text(0.04, 0.91, f"({panel})", transform=ax.transAxes, fontweight="bold", fontsize=11, bbox=pill)
        ax.text(0.52, 0.91, titles[panel], transform=ax.transAxes, ha="center", fontsize=10.5, bbox=pill)
    ax = axes["e"]
    for g in FIG2_TB_COUPLINGS:
        exact, ad, coulomb = d[f"tb_{g:g}"]
        colored(ax, exact, 1.6)
        ax.plot(k, ad, color="#111111", ls="--", lw=1.25)
        ax.plot(k, coulomb, color=PZW_RED, ls=":", lw=1.35)
    ax.plot([], [], color=cmap(0.25), lw=1.8, label="Exact")
    ax.plot([], [], color=PZW_RED, ls=":", lw=1.35, label="Coulomb gauge")
    ax.plot([], [], color="#111111", ls="--", lw=1.25, label="AD frame")
    top = 0.47 if float(d["v"]) < 1.0 else 1.8
    ax.set(ylim=(0.0, top), xlabel=r"Wavevector $k$", ylabel=r"Energy $E/\omega_c$", **ticks)
    ax.text(0.05, 0.955, "(e)", transform=ax.transAxes, fontweight="bold", fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=8.8, bbox_to_anchor=(0.01, 0.36), title=rf"$v = {float(d['v']):g}$")
    save(fig, stem)


def plot_fig3() -> None:
    import matplotlib.pyplot as plt

    d = read_arrays(DATA_DIR / "fig3.nc", as_dict=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.2), sharey=True, layout="constrained")
    marker = dict(color=PZW_RED, ls=":", lw=1.1, marker="o", ms=3.6, mfc="white", mec=PZW_RED, mew=1.0)
    for ax, well, label in zip(axes, WELLS, "ab", strict=True):
        ad = ax.plot(d["g_ad"], np.maximum(d[f"ad_{well}"], 1e-12), color=AD_BLUE, lw=1.5)
        pzw = ax.plot(d["g_pzw"], np.maximum(d[f"pzw_{well}"], 1e-12), **marker)
        lam, mu = WELLS[well]
        ax.set(
            xscale="log", yscale="log", xlim=(1e-2, 1e2), ylim=(0.05, 3.8), xlabel=r"Coupling strength $g/\omega_c$",
            title=rf"({label}) {well.capitalize()} double well ($\lambda = {lam:g},\ \mu = {mu:g}$)",
        )
        ax.legend([ad[0], pzw[0]], ["AD frame", r"PZW frame ($n_c = 100$)"], loc="lower left", frameon=False, fontsize=9.2)
    axes[0].set_ylabel(r"Excitation energy $(E - E_0)/\omega_c$")
    save(fig, "repro_fig3_double_well")


def plot_figS1() -> None:
    import matplotlib.pyplot as plt

    g, linear, circular = polarization_lengths()
    fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
    ax.plot(g, circular, color=DARK, lw=1.8, label="Circular polarization")
    ax.plot(g, linear, color=PZW_RED, ls="--", lw=1.8, label="Linear polarization")
    ax.set(xscale="log", xlim=(1e-2, 1e2), ylim=(0.0, 0.55), xlabel=r"Coupling strength $g/\omega_c$", ylabel=r"Effective length scale $\xi_g$")
    ax.text(22.0, 0.16, r"$\propto 1/g^{1/2}$", color=PZW_RED, fontsize=11)
    ax.text(13.0, 0.095, r"$\propto 1/g$", color=DARK, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    save(fig, "repro_figS1_polarization_xi")


def plot_figS2() -> None:
    import matplotlib.pyplot as plt

    d = read_arrays(DATA_DIR / "figS2.nc", as_dict=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.2), layout="constrained")
    marker = dict(color=PZW_RED, ls=":", lw=1.0, marker="o", ms=3.3, mfc="white", mec=PZW_RED, mew=0.95)
    for ax, g, ad, pzw, top in zip(axes.flat, d["g"], d["ad"], d["pzw"], (3.5, 1.0, 0.5, 0.2), strict=True):
        zero = np.zeros((d["n_c"].size, 1))
        lines_ad = ax.plot(d["n_c"], np.hstack([zero, ad]), color=AD_BLUE, lw=1.4)
        lines_pzw = ax.plot(d["n_c"], np.hstack([zero, pzw]), **marker)
        ax.set(xlim=(0, 100), ylim=(0.0, top), title=rf"$g/\omega_c = {g:g}$", xlabel=r"Photon-number cutoff $n_c$", ylabel=r"Energy $E - E_0$")
    fig.legend([lines_ad[0], lines_pzw[0]], ["AD frame", "PZW frame"], loc="outside upper center", ncol=2, frameon=False, fontsize=10.5)
    save(fig, "repro_figS2_cutoff_convergence")


def plot_all() -> None:
    from gaussianx import plotting

    with plotting.style():
        plot_fig1()
        plot_fig2("fig2", "repro_fig2_bands_and_tb")
        plot_fig2("fig2_stated_depth", "repro_fig2_stated_depth")
        plot_fig3()
        plot_figS1()
        plot_figS2()


STAGES = {
    "fig1": compute_fig1,
    "fig2": lambda quick, checks: compute_fig2(V_INFERRED, "fig2", quick, checks),
    "fig2_stated_depth": lambda quick, checks: compute_fig2(V_STATED, "fig2_stated_depth", quick, checks),
    "fig3": compute_fig3,
    "figS1": compute_figS1,
    "figS2": compute_figS2,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stages", nargs="*", help=f"Stages to compute, from {list(STAGES)} (default: all).")
    parser.add_argument("--plot-only", action="store_true", help="Draw the figures from data/*.nc.")
    parser.add_argument("--no-plot", action="store_true", help="Compute without drawing.")
    parser.add_argument("--quick", action="store_true", help="Coarse grids for a smoke test. Do not commit the output.")
    args = parser.parse_args()
    if unknown := set(args.stages) - set(STAGES):
        parser.error(f"unknown stages {sorted(unknown)}")
    DATA_DIR.mkdir(exist_ok=True)
    with jax.enable_x64():
        if not args.plot_only:
            for stage in args.stages or STAGES:
                checks: list[dict] = []
                start = time.perf_counter()
                STAGES[stage](args.quick, checks)
                if checks:
                    record(checks, stage, "wall time in seconds", time.perf_counter() - start, "compute")
                    write_csv(f"data/convergence_{stage}.csv", checks)
        if args.plot_only or not (args.no_plot or args.stages):
            plot_all()

if __name__ == "__main__":
    main()
