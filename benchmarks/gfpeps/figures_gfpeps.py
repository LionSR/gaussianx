r"""Figures of `arXiv:0904.4667`, `arXiv:1308.0316` and `arXiv:1405.0447` from the tables in this folder.

`FIGURES` gives for every figure the function that draws it, its size and its tables, and `SHEETS` the figures on the
page of each paper. `AXES` holds the axes of the published figures. The points of Fig. 3(b) of the first paper and of
Figs. 2 and 10 of the third stand at other positions than the published labels say. We draw them at the published
positions, and our labels say what these are.
"""

from functools import partial

import jax
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import ListedColormap
from matplotlib.figure import FigureBase

from gaussianx.models import gfpeps
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL

PI = np.pi
LOG = {"xscale": "log", "yscale": "log"}
AXES = {
    "0904 3b": LOG | {"xlim": (1, 1e3), "ylim": (1e-10, 1)},
    "1308 2": LOG | {"xlim": (1, 300), "ylim": (0.1, 2e5)},
    "1308 3a": {"yscale": "log", "xlim": (0, 10), "ylim": (1e-5, 2)},
    "1308 3b": {"xlim": (0, 1.4), "ylim": (0, 1)},
    "1308 3c": {"xlim": (0, 1.4), "ylim": (0, 0.05)},
    "1308 3d": {"xlim": (-1.1, 1.1), "ylim": (0.01, 0.06)},
    "1405 2": LOG | {"xlim": (1, 500), "ylim": (1e-2, 1e7)},
    "1405 5": {"xlim": (0, 100), "ylim": (1.12, 1.37)},
    "1405 7": {"xlim": (0, 2 * PI), "ylim": (-10, 10), "yticks": [-10, -5, 0, 5, 10]},
    "1405 8": {"xlim": (-PI, PI), "ylim": (-5, 5)},
    "1405 9": {"xlim": (0, 12), "ylim": (-1, 8)},
    "1405 10": LOG | {"xlim": (1, 3e3), "ylim": (10, 2e4)},
    "1405 12 top": {"xlim": (-PI, PI), "ylim": (-10, 10), "yticks": [-10, -5, 0, 5, 10]},
    "1405 12 middle": {"xlim": (-PI, PI), "ylim": (-1.25, 1.25)},
    "1405 12 bottom": {"xlim": (-PI, PI), "ylim": (0, 1.1)},
    "1405 13": {"xlim": (-PI, PI), "ylim": (-10, 10), "yticks": [-10, -5, 0, 5, 10]},
}
DISTANCE = r"$|\mathbf{r}-\mathbf{r}'|$"


# ---------------------------------------------------------------------------
# arXiv:0904.4667
# ---------------------------------------------------------------------------


def critical_correlations(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 3(b): correlations of the critical state on an infinite lattice (symbols) and their asymptotic law."""
    looks = {"p": (":", "-.", "-"), "q": ("-", ":", "-.")}
    axes = fig.subplots(2, 1, sharex=True)
    for ax, (kind, rows) in zip(axes, data.groupby("kind")):
        curves = zip(rows.groupby("direction", sort=False), looks[kind], "o^s", (RUST, TEAL, BLUE))
        for (direction, curve), line, marker, color in curves:
            label = f"${direction}$".replace("n1", "n_1").replace("n2", "n_2")
            ax.plot(curve["j"], curve["asymptotic"], line, color=color, label=label)
            ax.plot(curve["j"], curve["exact"], marker, color=color, mfc="none", ms=4.5, clip_on=False)
        ax.set(**AXES["0904 3b"], ylabel=rf"$|{kind}_{{n_1, n_2}}|$", yticks=[1, 1e-3, 1e-6, 1e-9])
        ax.legend(loc="lower left")
    axes[1].set_xlabel("$j$, printed as $n_1$")


def gapped_decay(fig: FigureBase, data: pd.DataFrame) -> None:
    """Critical state and its deformations with a gap. The paper has no such figure."""
    ax = fig.subplots()
    looks = {"m0_critical": ("0", "o-", INK), "m0.2": ("0.2", "s--", BLUE), "m0.5": ("0.5", "^-.", TEAL)}
    for column, (mass, look, color) in (looks | {"m1.0": ("1", "d:", RUST)}).items():
        ax.semilogy(data["r"], data[column], look, color=color, label=f"$m={mass}$")
    ax.set(xlabel="$r$", ylabel=r"$\Vert\Gamma_{\mathrm{out}}(r, 0)\Vert_{\mathrm{tr}}$", xlim=(0, 40), ylim=(1e-16, 2))
    ax.legend(loc="lower left")


def superconductor(fig: FigureBase, data: pd.DataFrame) -> None:
    """Lowest states of a chiral p-wave superconductor. The paper has no such figure."""
    ax = fig.subplots()
    ax.semilogy(data["chi"], data["rel_err"], "o-", color=BLUE)
    ax.set(xlabel=r"$\chi$", ylabel=r"$(E - E_{\mathrm{ex}}) / |E_{\mathrm{ex}}|$", xticks=data["chi"])


# ---------------------------------------------------------------------------
# arXiv:1308.0316
# ---------------------------------------------------------------------------


def surface(ax: Axes, energy: np.ndarray, top: float, **size) -> None:
    """Gap above the flat band at momenta k_x and k_y between -π and π."""
    kx, ky = np.meshgrid(*2 * [np.linspace(-1, 1, len(energy))])
    ax.plot_surface(kx, ky, energy, cmap="viridis", rcount=26, ccount=26, lw=0.2, edgecolor=(1, 1, 1, 0.4))
    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(0, top), xticks=[-1, 0, 1], yticks=[-1, 0, 1], zticks=[0, top / 2, top])
    ax.set_proj_type("ortho")
    ax.view_init(elev=22, azim=-128)
    ax.set_box_aspect((1, 1, 0.8), zoom=1.05)
    ax.grid(False)
    ax.tick_params(pad=-4, **size)
    ax.set_xlabel(r"$k_x/\pi$", labelpad=-8)
    ax.set_ylabel(r"$k_y/\pi$", labelpad=-8)
    part_corner_labels(ax.yaxis, ax.xaxis)


def part_corner_labels(left: Axis, right: Axis) -> None:
    """Move the first tick labels of the axes to the left and to the right of the front corner apart."""
    left.get_major_ticks()[0].label1.set_ha("right")
    right.get_major_ticks()[0].label1.set_ha("left")


def parent_energies() -> dict[str, np.ndarray]:
    r"""Energy $2q$ of the parent Hamiltonian from the polynomials $q$ of versions 1 and 3 of the paper."""
    kx, ky = np.meshgrid(*2 * [np.linspace(-PI, PI, 51)])
    cx, cy, square = np.cos(kx), np.cos(ky), 0.5  # λ² = 1/2
    first = (1 + cx) * (1 + cy) * (1 - 2 * np.sqrt(square)) + 2 * square * (3 + 2 * cy + cx * (2 + cy))
    with jax.enable_x64():
        last = gfpeps.wahl_analytical_chiral_gfpeps(np.sqrt(square)).parent_symbol(kx, ky)
    return {"Version 1": 2 * first, "Version 3": 2 * np.asarray(last)}


def chiral_correlations(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 2: trace norm times the number of sites, along the axes and the diagonal, and the parent Hamiltonian."""
    ax = fig.subplots()
    ax.plot(data["r_axis"], 500**2 * data["corr_x"], "+", color=BLUE, ms=5)
    ax.plot(data["r_diag"], 500**2 * data["corr_diag"], "*", color=TEAL, ms=4)
    ax.set(xlabel=DISTANCE, ylabel=r"$N^2\,\Vert\Gamma_{\mathrm{out}}\Vert_{\mathrm{tr}}$", **AXES["1308 2"])
    inset = ax.inset_axes([0.03, 0.04, 0.46, 0.46], projection="3d")
    inset.patch.set_visible(False)
    surface(inset, parent_energies()["Version 3"], 20, labelsize=6)


def parent_hamiltonians(fig: FigureBase) -> None:
    """The published inset of Fig. 2 shows the polynomial of version 1."""
    for i, (version, energy) in enumerate(parent_energies().items(), 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        surface(ax, energy, 14, labelsize=8)
        centre = len(energy) // 2
        ax.set_title(f"{version}, {energy[centre, centre]:.2f} at $k = 0$")


def insulator(fig: FigureBase, fits: pd.DataFrame, thermal: pd.DataFrame, scan: pd.DataFrame) -> None:
    """Fig. 3 with its panels in clockwise order."""
    (a, b), (d, c) = fig.subplots(2, 2)
    fits = fits.loc[fits.groupby("chi")["distance"].idxmin()]
    for column, look, color, label in (
        ("distance", "o-", BLUE, r"$\delta$"),
        ("entropy", "x-", RUST, r"$S/N^2$"),
        ("hall_error", "*-", TEAL, r"$|\sigma_{xy}/2\pi + C|$"),
    ):
        a.plot(fits["chi"], fits[column], look, color=color, mfc="none", ms=5, label=label)
    a.set(xlabel=r"$\chi$", xticks=fits["chi"], **AXES["1308 3a"])
    a.legend(loc="lower left")
    b.plot(thermal["S_ex"], -thermal["hall_ex"], "--", color=BLUE, label="exact")
    b.plot(thermal["S_ex"], -thermal["hall_gfpeps"], color=TEAL, label="PEPS")
    b.set(xlabel=r"$S_{\mathrm{ex}}/N^2$", ylabel=r"$\sigma_{xy}/2\pi$", **AXES["1308 3b"])
    b.legend(loc="lower left")
    c.plot(thermal["S_ex"], thermal["rel_F_err"], color=BLUE)
    c.set(xlabel=r"$S_{\mathrm{ex}}/N^2$", ylabel=r"$\Delta F/F_{\mathrm{ex}}$", **AXES["1308 3c"])
    # The paper shows C = 0 for negative and C = -1 for positive e_S. Thin lines continue both.
    for chern, look, color, side, place in ((0, "+-", TEAL, -1, (-1, 0.045)), (-1, "o-", BLUE, 1, (0.2, 0.036))):
        lowest = scan[scan["chern"] == chern]
        shown = lowest[lowest["e_S"].between(*sorted((0, side)))]
        d.plot(lowest["e_S"], lowest["rel_F_err"], color=color, lw=0.5)
        d.plot(shown["e_S"], shown["rel_F_err"], look, color=color, mfc="none", ms=5)
        d.text(*place, f"$C={chern}$", color=color)
    d.set(xlabel="$e_S$", ylabel=r"$\Delta F/F_{\mathrm{ex}}$", **AXES["1308 3d"])
    for ax, text in zip((a, b, c, d), "abcd"):
        ax.set_title(f"({text})", loc="right", fontsize=9)


# ---------------------------------------------------------------------------
# arXiv:1405.0447
# ---------------------------------------------------------------------------

THIRDS = ((0.25, "1/4", "-", BLUE), (0.5, "1/2", "--", TEAL), (0.75, "3/4", "-.", RUST))


def bulk(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 2: Frobenius norm times the number of sites, one site to the right of the distance."""
    ax = fig.subplots()
    ax.plot(data["r"] + 1, 2000**2 * data["axis"], "+", color=BLUE, ms=4)
    ax.plot(np.sqrt(2) * (data["r"] + 1), 2000**2 * data["diag"], "*", color=TEAL, ms=3)
    ax.set(xlabel=f"{DISTANCE}, shifted by one site", ylabel=r"$N^2\,\Vert\gamma\Vert_F$", **AXES["1405 2"])


def parent_bands(fig: FigureBase) -> None:
    """Fig. 3: bands of the local, frustration-free parent Hamiltonian, for λ = 1/2."""
    kx, ky = np.meshgrid(*2 * [np.linspace(-PI, PI, 41)])
    with jax.enable_x64():
        _, energies = gfpeps.wahl_frustration_free_hamiltonian_k(kx, ky)
    ax = fig.add_subplot(projection="3d", proj_type="ortho")
    for band in np.moveaxis(np.asarray(energies), -1, 0):
        ax.plot_surface(kx, ky, band, cmap="viridis", vmin=-4, vmax=4, lw=0.15, edgecolor=INK)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([-PI, 0, PI], [r"$-\pi$", "0", r"$\pi$"])
    ax.set(xlim=(PI, -PI), ylim=(-PI, PI), zlim=(-4, 4), zticks=[-4, -2, 0, 2, 4])
    ax.set_xlabel("$k_x$", labelpad=-6)
    ax.set_ylabel("$k_y$", labelpad=-6)
    ax.set_zlabel("$E$", labelpad=-6)
    ax.tick_params(pad=-2)
    ax.view_init(elev=8, azim=-45)
    ax.set_box_aspect((1, 1, 1), zoom=1.15)
    part_corner_labels(ax.xaxis, ax.yaxis)


def phases(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 4: Chern numbers of the perturbed parent Hamiltonian. The gap closes on the solid lines."""
    ax = fig.subplots()
    inside = data[(data["mu0"] != 0) & (data["nu0"] != 0)]
    chern = inside.pivot(index="nu0", columns="mu0", values="chern")
    colors = {"cmap": ListedColormap([RUST, TEAL, BLUE]), "vmin": -2.5, "vmax": 0.5, "alpha": 0.35}
    ax.imshow(chern, extent=(-0.2, 0.2, -0.2, 0.2), origin="lower", aspect="auto", **colors)
    for number, cells in inside.groupby("chern"):
        ax.text(cells["mu0"].mean(), cells["nu0"].mean() + 0.03, f"$C={number:.0f}$", ha="center", fontsize=11)
    ax.axvline(0, color=INK)
    ax.plot([0, 0.2], [0, 0], color=INK)
    ax.plot([-0.2, 0], [0, 0], "--", color=GRAY, lw=0.6)
    ax.set(xlabel=r"$\mu_0$", ylabel=r"$\nu_0$", xticks=[-0.2, 0, 0.2], yticks=[-0.2, 0, 0.2])


def disorder(fig: FigureBase, data: pd.DataFrame, fits: dict) -> None:
    """Fig. 5: gaps with random potentials, and the fit of a decay to a constant."""
    ax = fig.subplots()
    ax.plot(data["Nv"], data["gap"], "o", color=BLUE, mfc="none", ms=2.5, mew=0.5, clip_on=False)
    N_v = np.linspace(0, 100, 101)
    a, b, c = (fits["disorder"][name] for name in "abc")
    ax.plot(N_v, a * np.exp(-b * N_v) + c, "--", color=INK, zorder=3)
    ax.set(xlabel="$N_v$", ylabel=r"$\Delta$", **AXES["1405 5"])


def momentum_axes(fig: FigureBase, figure: str, ylabel: str) -> Axes:
    ax = fig.subplots()
    names = {-2: r"$-\pi$", -1: r"$-\pi/2$", 0: "0", 1: r"$\pi/2$", 2: r"$\pi$", 3: r"$3\pi/2$", 4: r"$2\pi$"}
    ticks = {n * PI / 2: name for n, name in names.items() if min(AXES[figure]["xlim"]) <= n * PI / 2}
    ax.set_xticks(list(ticks), list(ticks.values()))
    ax.set(xlabel="$k_y$", ylabel=ylabel, **AXES[figure])
    return ax


def edge_bands(figure: str, momentum: str, prefix: str, symbol: str, fig: FigureBase, data: pd.DataFrame) -> None:
    """Figs. 7, 8 and 12 (top): single-particle bands of the right edge of a long cylinder."""
    ax = momentum_axes(fig, figure, r"$-i\hat H^R_\infty(k_y)$")
    for value, name, line, color in THIRDS:
        ax.plot(data[momentum], data[f"{prefix}{value:.2f}"], line, color=color, label=rf"$\{symbol} = {name}$")
    ax.legend(loc="upper left" if symbol == "mu" else "upper right")


def entropies(fig: FigureBase, data: pd.DataFrame, fits: dict) -> None:
    """Fig. 9: entropies of a cylinder. The lines are the fits for 4000 to 4600 sites around it."""
    ax = fig.subplots()
    small, N_v, fit = data[data["Nv"] <= 12], np.array([0, 12]), fits["entropy"]
    for column, line, marker, color, label in (
        ("S_vN", "-", "*", BLUE, r"$S_{\mathrm{vN}}$"),
        ("S_0", "--", "s", RUST, "$S_0$"),
    ):
        ax.plot(N_v, fit[f"{column}_slope"] * N_v + fit[f"{column}_intercept"], line, color=color, label=label)
        ax.plot(small["Nv"], small[column], marker, color=color, mfc="none", clip_on=False)
    ax.set(xlabel="$N_v$", ylabel="Entropy", **AXES["1405 9"])
    ax.legend(loc="upper left")


def hopping(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 10: hopping amplitudes of the boundary times the 20,000 sites around the cylinder."""
    ax = fig.subplots()
    ax.plot(data["y"] + 1, 20_000 * data["hop_amp"], "o", color=BLUE, ms=2, mew=0)
    ax.set(xlabel="$1 + y$, printed as $y$", ylabel=r"$N_v\,|[H^R_\infty]_{1,1+y}|$", **AXES["1405 10"])


def lengths(figure: str, prefix: str, ylabel: str, fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 12 (middle and bottom): right edge of cylinders with N columns, and its coupling to the left edge."""
    ax = momentum_axes(fig, figure, ylabel)
    for N, line, color in ((1, "-", INK), (3, "--", TEAL), (8, "-.", RUST), (100, "-", BLUE)):
        ax.plot(data["ky"], data[f"{prefix}{N}"], line, color=color, label=f"$N = {N}$")
    ax.legend(loc="upper right" if "middle" in figure else "upper center")


def two_bands(fig: FigureBase, data: pd.DataFrame) -> None:
    """Fig. 13: the two bands for Chern number 2, each followed through the pole of the other one."""
    ax = momentum_axes(fig, "1405 13", r"$\mathrm{spec}(-i\hat H^R_\infty)$")
    ky, inside = data["ky"], data["ky"].abs() < 1
    for pole, color in ((-1, BLUE), (1, RUST)):
        band = data["band0"].where(inside == (pole == -1), data["band1"])
        for part in (ky < pole, ky > pole):
            ax.plot(ky[part], band[part], color=color)
        ax.axvline(pole, color=color, ls="--", lw=0.8)


COVARIANCE, COUPLING = r"$-i\hat\Sigma^R_N(k_y)$", r"$|\hat D^{RL}_N(k_y)|$"
SPECTRA, FITS, CYLINDERS = "wahl_1405_boundary_spectra.csv", "wahl_1405_fits.json", "wahl_1405_cylinder_convergence.csv"
SCANS = ("wahl_1308_fits.csv", "wahl_1308_thermal.csv", "wahl_1308_ground_states.csv")
PANEL = (3.9, 2.8)
FIGURES = {
    "0904_fig3b": (critical_correlations, (4.1, 4.1), "kraus_0904_fig3b.csv"),
    "0904_crossover": (gapped_decay, PANEL, "kraus_0904_gapped_decay.csv"),
    "0904_variational": (superconductor, PANEL, "kraus_0904_var_chi.csv"),
    "1308_fig2": (chiral_correlations, (4.6, 3.9), "wahl_1308_analytical_decay.csv"),
    "1308_fig3": (insulator, (6.2, 4.8), *SCANS),
    "1308_inset": (parent_hamiltonians, (6.1, 3.0)),
    "1405_fig2": (bulk, (3.9, 3.2), "wahl_1405_bulk.csv"),
    "1405_fig3": (parent_bands, (3.9, 3.2)),
    "1405_fig4": (phases, PANEL, "wahl_1405_phases.csv"),
    "1405_fig5": (disorder, PANEL, "wahl_1405_disorder_gap.csv", FITS),
    "1405_fig7": (partial(edge_bands, "1405 7", "ky_0_2pi", "sc_lam", "lambda"), PANEL, SPECTRA),
    "1405_fig8": (partial(edge_bands, "1405 8", "ky_sym", "triv_mu", "mu"), PANEL, SPECTRA),
    "1405_fig9": (entropies, PANEL, "wahl_1405_entropy.csv", FITS),
    "1405_fig10": (hopping, PANEL, "wahl_1405_boundary_hopping.csv"),
    "1405_fig12_top": (partial(edge_bands, "1405 12 top", "ky", "eta", "eta"), PANEL, "wahl_1405_chern1_boundary.csv"),
    "1405_fig12_middle": (partial(lengths, "1405 12 middle", "sigmaR_N", COVARIANCE), PANEL, CYLINDERS),
    "1405_fig12_bottom": (partial(lengths, "1405 12 bottom", "DRL_N", COUPLING), PANEL, CYLINDERS),
    "1405_fig13": (two_bands, PANEL, "wahl_1405_chern2_spectrum.csv"),
}
SHEETS = {  # rows of figures on the page of a paper
    "fig1_kraus_0904_gfpeps": ((9.6, 3.6), [["0904_fig3b", "0904_crossover", "0904_variational"]]),
    "fig2_wahl_1308_chiral": ((9.6, 7.4), [["1308_fig2", "1308_fig3"], ["1308_inset"]]),
    "fig3_wahl_1405_boundary": (
        (9.6, 11.0),
        [
            ["1405_fig2", "1405_fig3", "1405_fig4"],
            ["1405_fig5", "1405_fig7", "1405_fig8"],
            ["1405_fig9", "1405_fig10", "1405_fig12_top"],
            ["1405_fig12_middle", "1405_fig12_bottom", "1405_fig13"],
        ],
    ),
}
