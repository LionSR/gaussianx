r"""Compute Figs. 2, 3 and 4(a) of `arXiv:1512.07238`.

    python benchmarks/boson_impurity_bound/reproduce_1512_07238.py                  # compute the exact states
    python benchmarks/boson_impurity_bound/reproduce_1512_07238.py --stage collect  # the tables and the figures
    python benchmarks/boson_impurity_bound/reproduce_1512_07238.py --stage plot     # only the figures

Energies are in units of the hopping $J$, and the binding energy is $|E_N - \min(\Delta, 0)|$.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter
from scipy.interpolate import CubicSpline

from digitize_1512_07238 import LINES, PANELS, SYMBOLS
from gaussianx import lattice, plotting
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, records, run_cli
from gaussianx.models import boson_impurity_bound as bi

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

CURVES = [(N, 0.0) for N in (2, 3, 4, 5)] + [(N, Delta) for N in (3, 4) for Delta in (0.2, -0.2)]
# Couplings of the published symbols for every detuning, and those of the lines
WEAK, STRONG = np.arange(4, 21) / 200, np.arange(3, 21) / 20
COUPLINGS = {0.0: np.append(WEAK[::2], STRONG[:8]), 0.2: np.append(WEAK[8:], STRONG), -0.2: np.append(WEAK, STRONG)}
GRID = np.unique([*np.geomspace(0.015, 1.05, 60).round(6), *WEAK, *STRONG])


def binding_energy(energy, Delta: float):
    return np.abs(energy - min(Delta, 0.0))


def curve(table: pd.DataFrame, N: int, Delta: float) -> pd.DataFrame:
    return table[(table["N"] == N) & (table["Delta"] == Delta)].sort_values("Omega")


def variational() -> pd.DataFrame:
    """The state with two modes on the infinite chain."""

    @jax.jit
    @jax.vmap
    def solve(Delta, Omega, N):
        return bi.variational_bound_state(bi.BosonImpurityModel(Delta, Omega), N)

    tables = []
    for N, Delta in CURVES:
        found = jax.tree.map(np.asarray, solve(*np.broadcast_arrays(Delta, GRID, float(N))))
        columns = {"N": N, "Delta": Delta, "Omega": GRID, "energy": found.objective}
        columns["binding_energy"] = binding_energy(found.objective, Delta)
        for names, name in ((("alpha", "beta", "gamma"), "amplitudes"), (("e1", "e2"), "poles")):
            columns |= dict(zip(names, found.aux[name].T, strict=True))
        columns |= {name: found.aux[name] for name in ("xi_g", "xi_e")}
        columns |= dict(zip(("p_plus", "p_minus"), found.aux["correlation_eigenvalues"].T[:2], strict=True))
        columns |= {"gradient": found.residual, "converged": found.converged.astype(int)}
        tables.append(pd.DataFrame(columns))
    return pd.concat(tables)


def published_chain(Delta: float, Omega: float) -> tuple[bi.BosonImpurityModel, float]:
    """Open chain of 1000 sites with the impurity on a middle one, and its lowest level, which the model has at zero."""
    sites = jnp.arange(1000)
    lowest = 2 - 2 * math.cos(math.pi / (sites.size + 1))
    hopping = (2 - lowest) * jnp.eye(sites.size) + lattice.open_chain_hopping(sites.size)
    distance = sites - sites.size // 2
    coupling, r2 = (distance == 0).astype(hopping.dtype), jnp.diag(distance.astype(hopping.dtype) ** 2)
    return bi.BosonImpurityModel(Delta - lowest, Omega, 1.0, hopping, coupling, r2), lowest


class ExactState(Config):
    """Exact state at a coupling of the published symbols.

    `coarse_*` are results on fewer levels, whose energies grow by a factor of three instead of two from one to the
    next. `open_*` belong to the chain of the published calculation, for the states that are wider than 50 sites.
    """

    N: int
    Delta: float
    Omega: float

    def compute(self, run) -> dict[str, float]:
        N, Delta = self.N, self.Delta
        chain = bi.BosonImpurityModel(Delta, self.Omega)
        state, coarse = (bi.exact_fock_bound_state(chain, N, factor=factor) for factor in (2.0, 3.0))
        levels, (p_plus, p_minus) = state.correlation_eigenvalues.size - 1, state.correlation_eigenvalues[:2]
        # N bosons, or N - 1 bosons and the excited impurity
        row = {"levels": levels, "states": math.comb(levels + N - 1, N) + math.comb(levels + N - 2, N - 1)}
        row |= {"energy": state.energy, "binding_energy": binding_energy(state.energy, Delta)}
        row |= {"impurity_occupation": state.impurity_occupation, "xi_g": state.xi_g, "xi_e": state.xi_e}
        row |= {"p_plus": p_plus, "p_minus": p_minus, "p_rest": N - p_plus - p_minus, "residual": state.residual}
        row |= {"coarse_binding_energy": binding_energy(coarse.energy, Delta), "coarse_xi_g": coarse.xi_g}
        row["coarse_residual"] = coarse.residual
        if state.xi_g > 50:
            finite, lowest = published_chain(Delta, self.Omega)
            opened = bi.exact_fock_bound_state(bi.effective_levels(finite, -jnp.geomspace(1e-7, 8, 21)), N)
            row["open_binding_energy"] = binding_energy(opened.energy + N * lowest, Delta)
            row |= {"open_xi_g": opened.xi_g, "open_residual": opened.residual}
        return {name: value if isinstance(value, int) else float(value) for name, value in row.items()}


def exact(runs) -> pd.DataFrame:
    columns = ["N", "Delta", "Omega", "levels", "states", "energy", "binding_energy", "impurity_occupation"]
    columns += ["xi_g", "xi_e", "p_plus", "p_minus", "p_rest", "residual"]
    columns += ["coarse_binding_energy", "coarse_xi_g", "coarse_residual"]
    columns += ["open_binding_energy", "open_xi_g", "open_residual"]
    return pd.DataFrame(records(runs))[columns]


def agreement() -> pd.DataFrame:
    """Relative differences of the published lines from the ansatz and of the symbols from the exact states.

    The symbols for N = 4, Delta = 0 and Omega = 0.15 differ from all others and have rows of their own.
    """
    published, tables = read_data(DATA / "published.csv"), {"line": read_data(DATA / "variational.csv")}
    tables["symbol"] = read_data(DATA / "exact.csv")
    tables["open chain"] = tables["symbol"].assign(
        binding_energy=lambda table: table["open_binding_energy"].fillna(table["binding_energy"])
    )
    apart = published.eval("kind == 'symbol' and N == 4 and Delta == 0 and Omega == 0.15")
    rows = []
    for key, points in published.groupby(["figure", "quantity", "kind", "N", "Delta", apart], sort=False):
        figure, quantity, kind, N, Delta, _ = key
        computed = {"line": "ansatz"} if kind == "line" else {"symbol": "exact, infinite chain"}
        if kind == "symbol" and quantity == "binding_energy" and Delta:
            computed["open chain"] = "exact, 1000 sites"
        for name, calculation in computed.items():
            states = curve(tables[name], N, Delta)
            ours = np.exp(CubicSpline(np.log(states["Omega"]), np.log(states[quantity]))(np.log(points["Omega"])))
            size = np.abs(points["value"] / ours - 1)
            rows.append((figure, quantity, N, Delta, kind, calculation, len(points), size.median(), size.max()))
    names = ["figure", "quantity", "N", "Delta", "published", "calculation", "points", "median", "largest"]
    return pd.DataFrame(rows, columns=names).round({"median": 7, "largest": 7})


# ---------------------------------------------------------------------------
# Figures in the layout and the colors of the paper
# ---------------------------------------------------------------------------

# Marker, color of its face and size of the symbols that have the given color in the paper
LOOKS = {
    "black": ("s", "0.667", 4.6), "blue": ("o", (0.871, 0.941, 1), 4.6), "red": ("^", (1, 0.851, 0.851), 5.4),
    "green": ("p", (0.882, 1, 0.882), 5.2),
}  # fmt: skip
TEAL, PALE = (0.784, 0.925, 0.933), (0.863, 0.953, 0.957)
# Exponents printed next to the lines of Fig. 2, with color, place and angle
SLOPES = (("4/3", "black", 0.33, 0.72, 17), ("2", "blue", 0.14, 0.33, 34), ("4", "red", 0.31, 0.22, 52))


def draw_curves(ax: Axes, panel: str, tables: dict[str, pd.DataFrame], ylim: tuple[float, float], shades: list) -> None:
    """Lines of the ansatz and symbols of the exact states in a panel of Fig. 2 or 3, on a background with shades."""
    edges = np.geomspace(0.0159, 1.088, 257)
    colors = LinearSegmentedColormap.from_list("shades", shades)
    ax.pcolormesh(edges, ylim, np.linspace(0, 1, 256)[None], cmap=colors, rasterized=True, zorder=0)
    ax.set(xlim=edges[[0, -1]], ylim=ylim)
    for color, (quantity, N, Delta) in PANELS[panel].curves.items():
        marker, face, ms = LOOKS[color]
        lines, symbols = (curve(tables[name], N, Delta) for name in ("variational", "exact"))
        ax.loglog(lines["Omega"], lines[quantity], color=LINES[color], lw=1.2)
        look = {"marker": marker, "ls": "none", "mfc": face, "mec": SYMBOLS[color], "ms": ms, "mew": 0.8}
        ax.loglog(symbols["Omega"], symbols[quantity], **look, label=f"$N = {N}$")


def coupling_axis(axes: np.ndarray) -> None:
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1]
    axes[1].set_xlabel(r"$\Omega/J$")
    axes[1].set_xticks(ticks, [f"{tick:.2f}" for tick in ticks])
    axes[1].xaxis.set_minor_formatter(NullFormatter())


def binding_energies(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True, layout="none")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.11, top=0.985, hspace=0)
    for ax, panel, N in zip(axes, ("2a", "2b"), (3, 4), strict=True):
        draw_curves(ax, panel, tables, (1e-4, 1), [(0, "white"), (0.3, "white"), (1, TEAL)])
        for power, color, *place, rotation in SLOPES:
            look = {"color": SYMBOLS[color], "rotation": rotation, "ha": "center", "va": "center"}
            ax.text(*place, rf"$\propto \Omega^{{{power}}}$", **look, transform=ax.transAxes)
        ax.set(yticks=10.0 ** np.arange(-4, 0), ylabel=rf"$\widetilde{{E}}_{N}/J$")
        ax.text(0.02, 0.91, f"({panel[1]})", transform=ax.transAxes)
    for y, color in ((0.34, "black"), (0.22, "red"), (0.1, "blue")):
        Delta = PANELS["2a"].curves[color][2]
        axes[0].text(0.6, y, rf"$\Delta/J = {Delta:g}$", color=SYMBOLS[color], transform=axes[0].transAxes)
    coupling_axis(axes)
    plotting.box_axes(axes)
    return fig


def lengths(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True, layout="none")
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.11, top=0.985, hspace=0)
    limits = {"3a": (2.5, [5, 10, 20, 50]), "3b": (3.5, [10, 15, 20, 30, 50])}
    for ax, (panel, (lowest, ticks)) in zip(axes, limits.items(), strict=True):
        draw_curves(ax, panel, tables, (lowest, 50), [PALE, "white"])
        ax.text(0.41, 0.8, r"$\propto \Omega^{-2/3}$", ha="center", transform=ax.transAxes)
        ax.text(0.98, 0.91, f"({panel[1]})", ha="right", transform=ax.transAxes)
        ax.set_ylabel(r"$\xi_{\mathrm{g}}$" if panel == "3a" else r"$\xi_{\mathrm{e}}$")
        ax.set_yticks(ticks, ticks)
        ax.yaxis.set_minor_formatter(NullFormatter())
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc="lower left")
    coupling_axis(axes)
    plotting.box_axes(axes)
    return fig


def eigenvalues(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.7, 2.5))
    states = tables["exact"].query("Delta == 0 and Omega == 0.5")
    names = {"p_plus": ("$p_+$", 2.75, 1.7), "p_minus": ("$p_-$", 3, 0.11), "p_rest": ("$N - p_+ - p_-$", 3.1, 3.8e-3)}
    for color, (quantity, *_) in PANELS["4a"].curves.items():
        marker, face, ms = LOOKS[color]
        ax.semilogy(states["N"], states[quantity], marker, mfc=face, mec=SYMBOLS[color], ms=1.1 * ms, clip_on=False)
        name, x, y = names[quantity]
        ax.text(x, y, name, color=LINES[color], ha="center", va="center")
    ax.set(xlim=(1.94, 5.06), ylim=(5e-4, 5.5), xticks=np.arange(4, 11) / 2, xlabel="$N$", ylabel="Eigenvalues")
    plotting.box_axes(ax)
    return fig


def plot() -> None:
    tables = {name: read_data(DATA / f"{name}.csv") for name in ("variational", "exact")}
    with plotting.style():
        for number, draw in ((2, binding_energies), (3, lengths), (4, eigenvalues)):
            plotting.savefig(draw(tables), HERE / f"repro_1512_fig{number}.pdf", close=True)


STATES = [ExactState(N=N, Delta=Delta, Omega=float(Omega)) for N, Delta in CURVES for Omega in COUPLINGS[Delta]]
FILES = {"variational.csv": (None, variational), "exact.csv": (STATES, exact), "agreement.csv": (None, agreement)}


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
