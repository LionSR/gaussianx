r"""Variational principles on manifolds that are not Kähler: Fig. 4 of `arXiv:2004.01015`.

    python benchmarks/geometry/fig4_principles.py               # the tables and the figures, 20 seconds
    python benchmarks/geometry/fig4_principles.py --stage plot  # only the figures

`digitize_2004_01015.py` reads the published curves. Two more examples have no counterpart among the figures of the
paper: a manifold that is Kähler only in one of two planes, and the excitations of a Holstein dimer from Sec. IV.
"""

import math
from copy import replace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline

from gaussianx import driver, fock, minimizers, operator, plotting, vqs
from gaussianx.experiment import SweepOptions, make_files, read_data, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.geometry import PhasedState, TangentGeometry, project_flow
from gaussianx.observable import spectra, tangent
from gaussianx.plotting import BLUE, GRAY, INK, RUST, TEAL

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/hackl_2020_geometry"

# r and φ of every panel in Fig. 4. The energies of the modes are 1 and 2, and all curves start at (1, 0).
PANELS = {"a": (0.3, 0.3), "b": (0.3, 0.0), "c": (0.0, 0.3), "d": (0.0, 0.0)}
DURATION = 4.5
SAMPLE, STRIDE = 0.05, 5  # time between two samples, and the number of steps between them

HOP, ETA = 0.6, 0.08  # of the Holstein dimer, in units of the phonon frequency
COUPLINGS = np.r_[0:0.3:4j, 0.35:0.45:3j, 0.48, 0.51, 0.53, 0.54, 0.545, 0.555, 0.565, 0.58, 0.6:0.9:7j, 1:1.3:4j]


# ---------------------------------------------------------------------------
# States and flows
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Submanifold:
    r"""Coherent states with the displacements $(q, p) = T z$, where $[q, p] = i$ and `rows` holds the fixed $T$."""

    z: jax.Array
    rows: tuple[tuple[float, ...], ...] = field(metadata={"static": True})
    sector = "boson"

    @property
    def T(self) -> jax.Array:
        return math.sqrt(2) * jnp.array(self.rows)  # in the library [x, p] = 2i

    @property
    def coherent(self) -> vqs.Coherent:
        return vqs.Coherent(self.T @ self.z)

    @property
    def Delta_R(self) -> jax.Array:
        return self.coherent.Delta_R

    @property
    def Gamma_b(self) -> jax.Array:
        return self.coherent.Gamma_b

    def tangent_geometry(self) -> TangentGeometry:
        return self.coherent.tangent_geometry().pullback(self.T)

    def berry_connection(self) -> jax.Array:
        return self.T.T @ self.coherent.berry_connection()

    def imaginary_force(self, H: operator.Harmonic) -> jax.Array:
        """Products of the tangent vectors with the exact velocity, in the metric of all coherent states."""
        return self.T.T @ self.coherent.tangent_geometry().metric @ self.coherent.real_time_rhs(H).Delta_R


def submanifold(T: np.ndarray, z: np.ndarray) -> Submanifold:
    return Submanifold(jnp.asarray(z), tuple(map(tuple, T.tolist())))


def hamiltonian(h: np.ndarray) -> operator.Harmonic:
    r"""$\sum_{ij} h_{ij} a_i^\dagger a_j$, under which every coherent state stays coherent."""
    return operator.Harmonic(jnp.kron(jnp.eye(2), h), constant=-jnp.trace(h) / 2)


def observe(moving: PhasedState, H: operator.Harmonic, _start: PhasedState) -> dict[str, jax.Array]:
    state = moving.state
    return {"z": state.z, "E": H.energy(state), "N": jnp.sum(state.Delta_R**2) / 4, "phase": moving.phase}


def evolve(H: operator.Harmonic, T: np.ndarray, z: np.ndarray, duration: float, **options) -> dict[str, jax.Array]:
    flow = driver.RealTime(H, submanifold(T, z), dt=SAMPLE / STRIDE, track_phase=True, **options)
    return flow.trajectory(STRIDE * round(duration / SAMPLE), observe, stride=STRIDE)[1]


def flows(H: operator.Harmonic, T: np.ndarray, z: np.ndarray, duration: float, principles: dict) -> pd.DataFrame:
    """The projected flows next to the exact evolution, which is read off with the symplectic projection."""
    sigma = np.kron([[0, 1], [-1, 0]], np.eye(len(T) // 2))
    projection = np.linalg.solve(T.T @ sigma @ T, T.T @ sigma)
    found = {"exact": evolve(H, np.eye(len(T)), T @ z, duration, principle="lagrangian")}
    found["exact"]["z"] @= projection.T
    found |= {name: evolve(H, T, z, duration, **options) for name, options in principles.items()}
    table = {"t": SAMPLE * np.arange(round(duration / SAMPLE) + 1)}
    names = ["q", "p"] if len(z) == 2 else ["q1", "p1", "q2", "p2"]
    for flow, values in found.items():
        table |= {f"{name}_{flow}": column for name, column in zip(names, values["z"].T, strict=True)}
        table |= {f"{name}_{flow}": values[name] for name in ("E", "N", "phase")}
    return pd.DataFrame(table)


def residuals(state: Submanifold, H: operator.Harmonic) -> dict[str, jax.Array]:
    r"""$\Vert (\partial_t + i H) |\psi\rangle \Vert$ for the velocities of three principles in the same state."""
    geometry, force = state.tangent_geometry(), state.imaginary_force(H)
    gradient = jax.grad(lambda z: H.energy(replace(state, z=z)))(state.z)
    velocities = {
        "lagrangian": project_flow(geometry, gradient),
        "mclachlan": project_flow(geometry, gradient, principle="mclachlan", f_im=force),
        "conserving": project_flow(geometry, gradient, principle="mclachlan", f_im=force, constraints=gradient),
    }
    exact = state.coherent.real_time_rhs(H).Delta_R
    return {f"residual_{name}": jnp.linalg.norm(state.T @ v - exact) / 2 for name, v in velocities.items()}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def trajectories() -> pd.DataFrame:
    """All curves of Fig. 4, and the residuals of three principles along the Lagrangian flow."""
    parts = []
    for panel, (r, phi) in PANELS.items():
        mixing = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        H = hamiltonian(mixing @ np.diag([1.0, 2.0]) @ mixing.T)
        T = np.array([[math.cosh(r), 0], [math.sinh(r), 0], [0, math.cosh(r)], [0, -math.sinh(r)]])
        principles = {
            "lagrangian": {"principle": "lagrangian"},
            "mclachlan": {"principle": "mclachlan"},
            "conserving": {"principle": "mclachlan", "conserve": (H,)},
        }
        table = flows(H, T, np.array([1.0, 0.0]), DURATION, principles)
        path = submanifold(T, table[["q_lagrangian", "p_lagrangian"]].to_numpy())
        parts.append(table.assign(**jax.vmap(residuals, in_axes=(0, None))(path, H)))
    return (pd.concat(parts, keys=PANELS, names=["panel", "sample"]).round(8) + 0).reset_index("panel")


def curve(data: pd.DataFrame, flow: str) -> np.ndarray:
    """A smooth line through the points of one flow."""
    return CubicSpline(data["t"], data[[f"q_{flow}", f"p_{flow}"]])(np.linspace(0, DURATION, 9001))


def marks(line: np.ndarray) -> np.ndarray:
    """Indices of the points at one third, two thirds and the end of the length, where the paper has its arrows."""
    length = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    return np.searchsorted(length, length[-1] * np.array([1 / 3, 2 / 3, 1 - 1e-12]))


def agreement() -> pd.DataFrame:
    """Largest distance of every published curve from each of the calculated ones, in units of the axes.

    It includes the distance between the last arrow and the end of the calculated curve. `arrows` is the largest
    distance of the three arrows from the marks on the nearest of the calculated curves.
    """
    ours, published = read_data(HERE / "fig4_trajectories.csv"), read_data(HERE / "published_fig4.csv")
    rows = []
    for (panel, name), points in published.groupby(["panel", "curve"], sort=False):
        line, tips = (points.loc[points["part"] == part, ["q", "p"]].to_numpy() for part in ("line", "arrow"))
        row, arrows = {"panel": panel, "curve": name}, {}
        for flow in ("exact", "lagrangian", "mclachlan"):
            path = curve(ours[ours["panel"] == panel], flow)
            distances = np.linalg.norm(tips - path[marks(path)], axis=1)
            row[flow], arrows[flow] = max(polyline_distance(line, path).max(), distances[-1]), distances.max()
        rows.append(row | {"arrows": min(arrows.values())})
    return pd.DataFrame(rows).round(5)


def three_modes() -> pd.DataFrame:
    """Two planes of coherent states of three modes that the Hamiltonian couples. Only the first is Kähler."""
    c, s = math.cosh(0.45), math.sinh(0.45)
    T = np.zeros((6, 4))
    T[0, 0] = T[3, 1] = 1
    T[1:3, 2], T[4:, 3] = (c, s), (c, -s)
    H = hamiltonian(np.array([[1.0, 0.45, 0.15], [0.45, 1.5, -0.4], [0.15, -0.4, 2.2]]))
    principles = {name: {"principle": name} for name in ("lagrangian", "mclachlan", "kahlerized")}
    return flows(H, T, np.array([0.7, 0.0, 0.9, 0.0]), 6.0, principles).round(8) + 0


def dimer(g: float) -> tuple[operator.DensityPhonon, vqs.ProductGaussian]:
    """An electron on two sites that shifts an oscillator in opposite directions, and its lowest product state."""
    hopping = jnp.array([[0.0, -HOP], [-HOP, 0.0]])
    H = operator.DensityPhonon(hopping, jnp.eye(1), jnp.eye(1), jnp.array([[g, -g]]), constant=-0.5)
    orbital = jnp.sqrt(jnp.array([0.7, 0.3]))
    electron = vqs.FermionGaussian.from_density(jnp.outer(orbital, orbital))
    start = vqs.ProductGaussian(vqs.BosonGaussian.vacuum(1), electron)
    return H, minimizers.minimize(H, start, tol=1e-11).checked().value


def excitations() -> pd.DataFrame:
    """Frequencies of the linearized flow, projected levels, sums of quasiparticle energies, and exact levels."""
    space = fock.ProductSpace((fock.FermionFock(2, 1), fock.BosonFock(1, 60)))
    rows = []
    for g in COUPLINGS:
        H, state = dimer(g)
        lin, levels = tangent.linearize(H, state), jnp.linalg.eigvalsh(fock.to_dense(H, space))
        boson, fermion = tangent.quasiparticle_energies(H, state)
        row = {"g": g, "E_variational": H.energy(state), "E_exact": levels[0]}
        for name, values in {
            "flow": lin.modes().frequencies,
            "projected": lin.projected_modes().frequencies,
            "quasiparticle": jnp.sort(jnp.array([boson[0], 2 * boson[0], fermion.sum()])),
            "exact": levels[1:5] - levels[0],
        }.items():
            row |= {f"{name}_{k}": value for k, value in enumerate(values, 1)}
        rows.append(row)
    return pd.DataFrame(rows).astype(float).round(8)


def position(state: vqs.ProductGaussian, _H: operator.DensityPhonon, _start: vqs.ProductGaussian) -> jax.Array:
    return state.bosons.Delta_R[0]


def response() -> pd.DataFrame:
    """Spectrum of the position at g = 0.45 from the tangent space, and from the flow after a weak kick."""
    H, state = dimer(0.45)
    lin = tangent.linearize(H, state)
    zero = jax.tree.map(jnp.zeros_like, lin.state)
    x = replace(zero, bosons=replace(zero.bosons, Delta_R=jnp.array([1.0, 0.0])))
    omega, dt, steps, kick = jnp.linspace(0, 2.2, 441), 0.01, 16_000, 1e-6
    linear = lin.susceptibility(x, x, omega + 1j * ETA)
    kicked = replace(state, bosons=replace(state.bosons, Delta_R=state.bosons.Delta_R - jnp.array([0.0, 2 * kick])))
    path = driver.RealTime(H, kicked, dt=dt).trajectory(steps, position)[1]
    flow = spectra.transform((path - path[0]) / kick, dt * jnp.arange(steps + 1), omega, eta=ETA)
    return pd.DataFrame({"omega": omega, "linear": -linear.imag / jnp.pi, "kick": -flow.imag / jnp.pi}).round(8) + 0


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

LOOKS = {
    "exact": {"label": "exact", "color": INK},
    "lagrangian": {"label": "Lagrangian", "color": RUST},
    "mclachlan": {"label": "McLachlan", "color": BLUE, "ls": "--"},
    "conserving": {"label": "McLachlan, energy conserved", "color": TEAL, "ls": ":"},
    "kahlerized": {"label": "Kählerized", "color": TEAL, "ls": ":"},
}


def portraits(data: pd.DataFrame) -> Figure:
    """Fig. 4. The published legend exchanges the names of the two projected flows."""
    titles = ("Non-Kähler, coupled", "Non-Kähler, uncoupled", "Kähler, coupled", "Kähler, uncoupled")
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.9), sharex=True, sharey=True, layout="none")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.9, wspace=0)
    for ax, panel, title in zip(axes, PANELS, titles, strict=True):
        ax.axhline(0, color=INK, lw=0.4)
        ax.axvline(0, color=INK, lw=0.4)
        for flow in ("exact", "lagrangian", "mclachlan"):
            line, look = curve(data[data["panel"] == panel], flow), LOOKS[flow]
            ax.plot(*line.T, lw=2.2 if (panel, flow) == ("d", "exact") else 1.1, **look)
            for tip in marks(line):
                arrow = {"arrowstyle": "-|>", "color": look["color"], "lw": 0, "shrinkA": 0, "shrinkB": 0}
                ax.annotate("", line[tip], line[tip - 150], arrowprops=arrow | {"mutation_scale": 9})
        ax.set_title(f"({panel}) {title}", loc="center", fontsize=7.5)
        ax.set(xlabel=r"$\tilde q$", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
        ax.set(xticks=[-1, 0, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    axes[0].set_ylabel(r"$\tilde p$")
    axes[-1].legend(loc="upper right", fontsize=6.5, handlelength=1.6, borderaxespad=0.2)
    plotting.box_axes(axes)
    return fig


def diagnostics(data: pd.DataFrame) -> Figure:
    """Energy, particle number, residual and phase along the curves of Fig. 4(a)."""
    data = data[data["panel"] == "a"]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.7), sharex=True)
    labels = {
        "E": "energy",
        "N": "particle number",
        "residual": r"$\Vert (\partial_t + i H) |\psi\rangle \Vert$",
        "phase": "phase",
    }
    for ax, letter, (name, label) in zip(axes.flat, "abcd", labels.items(), strict=True):
        for flow, look in LOOKS.items():
            if f"{name}_{flow}" in data and not (name == "phase" and flow == "conserving"):
                ax.plot(data["t"], data[f"{name}_{flow}"], **look)
        ax.set(ylabel=label, xlim=(0, DURATION))
        ax.set_title(f"({letter})", loc="left", fontsize=9)
    for flow in ("lagrangian", "mclachlan"):
        geometric = data[f"phase_{flow}"] + cumulative_simpson(data[f"E_{flow}"], x=data["t"], initial=0)
        axes[1, 1].plot(data["t"], geometric, **LOOKS[flow] | {"label": None, "lw": 0.7})
    axes[1, 1].annotate("geometric part", (3.0, 1.75), (0.6, 2.1), fontsize=8)
    axes[1, 0].set_xlabel("$t$")
    axes[1, 1].set_xlabel("$t$")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    return fig


def extension(three: pd.DataFrame, levels: pd.DataFrame, response: pd.DataFrame) -> Figure:
    """(a, b) Four flows on the partly Kähler manifold, (c) levels and (d) response of the Holstein dimer."""
    fig = plt.figure(figsize=(6.3, 5.0))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.05, 1))
    grid = top.add_gridspec(2, 2, width_ratios=(1, 1.5))
    plane = top.add_subplot(grid[:, 0])
    second, energy = (top.add_subplot(grid[k, 1]) for k in range(2))
    for flow in ("exact", "lagrangian", "mclachlan", "kahlerized"):
        plane.plot(three[f"q1_{flow}"], three[f"p1_{flow}"], **LOOKS[flow])
        second.plot(three["t"], three[f"q2_{flow}"], **LOOKS[flow])
        energy.plot(three["t"], three[f"E_{flow}"], **LOOKS[flow])
    plane.set(xlabel=r"$\tilde q_1$", ylabel=r"$\tilde p_1$", aspect="equal")
    plane.set_title("(a) Kähler plane", loc="left", fontsize=9)
    second.set(ylabel=r"$\tilde q_2$", xlim=(0, 6), xticklabels=[])
    second.set_title("(b) other plane, and energy", loc="left", fontsize=9)
    energy.set(xlabel="$t$", ylabel="$E$", xlim=(0, 6))
    top.legend(*plane.get_legend_handles_labels(), loc="outside upper center", ncols=4)

    left, right = bottom.subplots(1, 2)
    looks = {
        "exact": {"label": "exact levels", "color": GRAY, "lw": 0.8},
        "quasiparticle": {"label": "quasiparticle sums", "color": TEAL, "ls": ":"},
        "projected": {"label": "projected levels", "color": RUST, "ls": "--"},
        "flow": {"label": "linearized flow", "color": BLUE},
    }
    for name, look in looks.items():
        values = levels.filter(like=f"{name}_")
        label = [look["label"], *[None] * (values.shape[1] - 1)]
        left.plot(levels["g"], values, **look | {"label": label})
    left.set(xlabel=r"$g / \omega_b$", ylabel=r"excitation energy $/ \omega_b$", xlim=(0, 1.3), ylim=(0, 4))
    left.legend(loc="upper left", fontsize=7)
    left.set_title("(c) Holstein dimer", loc="left", fontsize=9)
    right.plot(response["omega"], response["linear"], color=BLUE, label="linearized flow")
    kicked = response[::8]
    right.plot(kicked["omega"], kicked["kick"], "o", color=INK, mfc="none", ms=3, label="flow after a kick")
    right.set(xlabel=r"$\omega / \omega_b$", ylabel=r"$-\mathrm{Im}\,\chi_{xx} / \pi$", xlim=(0, 2.2), ylim=(0, None))
    right.legend(fontsize=7)
    right.set_title(r"(d) response at $g = 0.45$", loc="left", fontsize=9)
    return fig


FIGURES = {
    "fig4_principles": (portraits, "fig4_trajectories.csv"),
    "fig4_diagnostics": (diagnostics, "fig4_trajectories.csv"),
    "kahlerized_and_modes": (extension, "three_modes.csv", "modes_comparison.csv", "response.csv"),
}
FILES = {
    "fig4_trajectories.csv": (None, trajectories),
    "agreement.csv": (None, agreement),
    "three_modes.csv": (None, three_modes),
    "modes_comparison.csv": (None, excitations),
    "response.csv": (None, response),
}


class Options(SweepOptions):
    stage: Literal["run", "collect", "plot"] = "collect"  # everything is fast, and no run is kept


@plotting.style()
def plot() -> None:
    for name, (draw, *sources) in FIGURES.items():
        fig = draw(*(read_data(HERE / source) for source in sources))
        plotting.savefig(fig, HERE / f"{name}.pdf", webp=ASSETS / f"repro_{name}.webp", close=True)


def main(options: Options) -> None:
    make_files(FILES, HERE, options, plot=plot)


if __name__ == "__main__":
    run_cli(Options, main)
