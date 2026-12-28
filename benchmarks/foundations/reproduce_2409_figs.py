r"""Reproduce the numerical figures of `arXiv:2409.11628` with the lifts in `gaussianx.gaussian.metaplectic`.

    python benchmarks/foundations/reproduce_2409_figs.py                  # the Hamiltonians of Fig. 4
    python benchmarks/foundations/reproduce_2409_figs.py --stage collect  # the tables and the figures

All three figures show the amplitude $\langle J|e^{-iHt}|J\rangle$ of a quadratic Hamiltonian $H$ in a Gaussian state
$|J\rangle$, taken here as the vacuum. Fig. 4 has its phase for two random Hamiltonians of four modes, which the paper
does not give, so they are inferred from the published curves. Figs. 6 and 8 are maps for one bosonic and two
fermionic modes. `digitize_2409_11628.py` reads the published figures.
"""

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from contourpy import contour_generator
from jax import Array
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from gaussianx import minimizers, plotting, solvers
from gaussianx.experiment import Config, SweepOptions, make_files, read_data, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.gaussian import fermions, metaplectic
from gaussianx.geometry.tangent import symmetric_function

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "docs/assets/benchmarks/foundations_u3"

N = 4  # modes in Fig. 4
FIGURES = {"bosons": "4a", "fermions": "4b"}
MAPS = {"bosons": ("6", "a", "c"), "fermions": ("8", "n_1", "n_3")}
LEVELS = (0.2, 0.4, 0.6, 0.8)  # moduli of the white lines
PIXEL = 2 * np.pi / 681  # of the published maps


def published(figure: str, part: str) -> pd.DataFrame:
    table = pd.read_csv(HERE / "published.csv", dtype={"figure": str})
    return table[(table["figure"] == figure) & (table["part"] == part)]


def amplitude(statistics: str, H: Array, t: Array | float = 1.0) -> Array:
    r"""Amplitude $\langle 0|e^{-iHt}|0\rangle$ of a quadratic Hamiltonian with the matrix `H`.

    The Hamiltonian is $\frac{1}{4} R^T H R$ with $R = (x, p)$ for bosons, and $\frac{1}{2} C^\dagger H C$ with
    $C = (c, c^\dagger)$ for fermions.
    """
    if statistics == "bosons":
        return metaplectic.metaplectic_vacuum_amplitude(metaplectic.metaplectic_from_generator(H, t=t))
    return metaplectic.spin_vacuum_amplitude(metaplectic.spin_from_generator(H, t=t))


# ---------------------------------------------------------------------------
# Fig. 4: Hamiltonians with the published phases
# ---------------------------------------------------------------------------


def normal_modes(x: Array, sign: int) -> tuple[Array, Array]:
    r"""Frequencies $\omega$ and pair amplitudes $Z$ from free parameters, with `sign` 1 for bosons, -1 for fermions."""
    entries = jnp.triu_indices(N, 0 if sign > 0 else 1)
    re, im = jnp.split(x[N:], 2)
    Z = jnp.zeros((N, N), complex).at[entries].set(re + 1j * im)
    Z = Z + sign * Z.T
    if sign > 0:  # a normalizable state has singular values below one
        Z = Z @ symmetric_function(jax.lax.rsqrt, jnp.eye(N) + Z.conj().T @ Z)[1]
    return x[:N], Z


def mismatch(x: Array, t: Array, phase: Array, sign: int) -> Array:
    r"""Phase of $\langle J|e^{-iHt}|J\rangle$ minus `phase`, up to a common sign and modulo $\pi$.

    In the normal modes $H = \sum_k \omega_k (b_k^\dagger b_k \pm \frac{1}{2})$, and $|J\rangle$ is proportional to
    $\exp(\frac{1}{2} \sum_{ij} Z_{ij} b_i^\dagger b_j^\dagger)|0\rangle$. The evolution multiplies $Z_{ij}$ by
    $e^{-i(\omega_i + \omega_j)t}$, and the square of the amplitude is
    $e^{\mp i\sum_k \omega_k t}\, [\det(1 \mp Z(t) Z^\dagger) / \det(1 \mp Z Z^\dagger)]^{\mp 1}$.
    """
    omega, Z = normal_modes(x, sign)
    turn = jnp.exp(-1j * jnp.outer(t, omega))
    overlap = jnp.linalg.det(jnp.eye(N) - sign * (turn[:, :, None] * Z * turn[:, None, :]) @ Z.conj().T)
    return 0.5 * jnp.angle(jnp.exp(-1j * (jnp.sum(omega) * t + 2 * sign * phase)) / overlap)


def fit(x: Array, t: Array, phase: Array, sign: int) -> tuple[Array, Array]:
    """Least-squares fit in growing windows of time, from the start `x`, and its root mean square deviation."""

    def step(x, end):
        inside = jnp.where(t <= end, 1.0, 0.0)
        return solvers.least_squares(lambda x: inside * mismatch(x, t, phase, sign), x, max_steps=100)[0], None

    x, _ = jax.lax.scan(step, x, jnp.array([0.05, 0.3, 1.0, 2.0, 3.5, 6.0, 10.0, 15.0, 21.0]))
    return x, jnp.sqrt(jnp.mean(mismatch(x, t, phase, sign) ** 2))


def hamiltonian(omega: Array, Z: Array, sign: int) -> Array:
    r"""Matrix of the same Hamiltonian in modes whose vacuum is $|J\rangle$, in the basis of `amplitude`."""
    u = symmetric_function(jax.lax.rsqrt, jnp.eye(N) - sign * Z @ Z.conj().T)[1]  # the new modes are u (b - Z b^+)
    B = jnp.linalg.inv(jnp.block([[u, -u @ Z], [-(u @ Z).conj(), u.conj()]]))
    H = B.conj().T @ jnp.diag(jnp.concatenate([omega, sign * omega])) @ B
    if sign < 0:
        return H
    T = jnp.kron(jnp.array([[1, 1j], [1, -1j]]), jnp.eye(N))  # (a, a^+) = T (x, p) / 2
    return 0.5 * (T.conj().T @ H @ T).real


class Generator(Config):
    """Hamiltonian of four modes whose amplitude has the published phase of one panel of Fig. 4."""

    statistics: Literal["bosons", "fermions"]
    starts: int = 8
    seed: int = 0

    def compute(self, run):
        curve = published(FIGURES[self.statistics], "exact").iloc[::6]
        sign = 1 if self.statistics == "bosons" else -1
        starts = np.random.default_rng(self.seed).normal(size=(self.starts, N + N * (N + sign)))
        t, phase = jnp.asarray(curve["x"]), jnp.asarray(curve["value"])
        x, deviation = minimizers.over_starts(lambda x: fit(x, t, phase, sign), jnp.asarray(starts))
        # Two Hamiltonians fit the fermions equally well. Rounding must not decide which one is taken.
        best = jnp.argmax(deviation < (1 + 1e-6) * jnp.nanmin(deviation))
        omega, Z = normal_modes(x[best], sign)
        metrics = {"deviation": float(deviation[best]), "found": int((deviation < 1.1 * deviation[best]).sum())}
        return metrics, {"omega": omega, "Z": Z, "H": hamiltonian(omega, Z, sign)}


GENERATORS = [Generator(statistics) for statistics in FIGURES]


def modes(runs) -> pd.DataFrame:
    """Frequencies of the normal modes, and pair amplitudes of the state in these modes."""
    tables = []
    for run in runs:
        found = run.load_arrays()
        order = np.argsort(-found["omega"])
        table = {"statistics": run.config.statistics, "frequency": found["omega"][order]}
        for j, z in enumerate(found["Z"][order][:, order].T, start=1):
            table |= {f"Z{j}_re": z.real, f"Z{j}_im": z.imag}
        tables.append(pd.DataFrame(table))
    return pd.concat(tables).round(6)


def phases(runs) -> pd.DataFrame:
    """Phases of Fig. 4 from the lifts, and from the principal square root of the squared amplitude."""
    t = np.linspace(0, 10, 1001)
    table = {"t": t}
    for run in runs:
        kind = run.config.statistics
        A = np.asarray(jax.jit(jax.vmap(lambda t, H: amplitude(kind, H, t), (0, None)))(t, run.load_arrays()["H"]))
        table |= {f"{kind}_modulus": np.abs(A), f"{kind}_exact": np.angle(A), f"{kind}_naive": np.angle(np.sqrt(A**2))}
    return pd.DataFrame(table).round(6)


# ---------------------------------------------------------------------------
# Figs. 6 and 8: maps for one bosonic and two fermionic modes
# ---------------------------------------------------------------------------


@jax.jit
@jax.vmap
def squeezed_oscillator(a: Array, c: Array) -> Array:
    r"""Amplitude of $e^{aX + cZ}$ with $X$ and $Z$ of Eq. (189), so $H = (c - a) x^2/4 + (c + a) p^2/4$."""
    return amplitude("bosons", jnp.diag(jnp.stack([c - a, c + a])))


def pair_creation(n1: Array, n3: Array) -> Array:
    r"""Two fermionic modes with $H = (n_1 \sigma_x + n_3 \sigma_z)/2$ in the states $|00\rangle, |11\rangle$."""
    pair = jnp.array([[0.0, 1.0], [-1.0, 0.0]])
    return 0.5 * fermions.nambu_hamiltonian(-n3 * jnp.eye(2), n1 * pair)


@jax.jit
@jax.vmap
def two_fermions(n1: Array, n3: Array) -> Array:
    return amplitude("fermions", pair_creation(n1, n3))


AMPLITUDES = {"bosons": squeezed_oscillator, "fermions": two_fermions}


def amplitude_map(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Points of either axis of Fig. 6 or 8, and the amplitudes on the grid."""
    axis = np.linspace(0, 5 * np.pi, 361)
    x, y = np.meshgrid(axis, axis)
    return axis, np.asarray(AMPLITUDES[kind](x.ravel(), y.ravel())).reshape(x.shape)


def rotation() -> pd.DataFrame:
    """Overlap of a paired state with itself after its first mode has rotated by up to two turns."""
    state = metaplectic.spin_from_generator(pair_creation(1.0, 0.5))
    number = jnp.diag(jnp.array([1.0, 0.0, -1.0, 0.0]))  # of particles in the first mode, minus one half
    turns = np.linspace(0, 2, 81)

    def overlap(angle):
        rotated = metaplectic.spin_compose(metaplectic.spin_from_generator(number, t=angle), state)
        return metaplectic.spin_overlap(state, rotated)

    values = np.asarray(jax.vmap(overlap)(2 * np.pi * turns))
    return pd.DataFrame({"turns": turns, "overlap_re": values.real, "overlap_im": values.imag}).round(10)


# ---------------------------------------------------------------------------
# Comparison with the published figures
# ---------------------------------------------------------------------------


def agreement(runs) -> pd.DataFrame:
    """Largest and root mean square differences from the published curves and maps."""
    rows = []

    def compare(figure, quantity, unit, difference):
        rms = np.sqrt(np.mean(difference**2))
        rows.append((figure, quantity, len(difference), unit, rms, np.abs(difference).max()))

    for run in runs:
        kind, H = run.config.statistics, run.load_arrays()["H"]
        figure = FIGURES[kind]
        exact, naive = published(figure, "exact"), published(figure, "naive")
        end = exact["x"].max()
        # The square root of the square has a free sign, so its phase is compared modulo pi.
        for quantity, line, turns in (
            ("exact phase, fitted modulo pi", exact, 1),
            ("naive phase", naive[naive["x"] <= end], 2),
            ("naive phase after the fitted times", naive[naive["x"] > end], 2),
        ):
            if len(line):
                A = np.asarray(jax.vmap(lambda t: amplitude(kind, jnp.asarray(H), t))(jnp.asarray(line["x"])))
                compare(figure, quantity, "rad", np.angle((A * np.exp(-1j * line["value"])) ** turns) / turns)

    for kind, (figure, *_) in MAPS.items():
        points, colors = published(figure, "line")[["x", "y"]].to_numpy(), published(figure, "phase")
        axis, A = amplitude_map(kind)
        contours = contour_generator(axis, axis, np.abs(A))
        distances = [
            polyline_distance(points, line, (PIXEL, PIXEL)) for level in LEVELS for line in contours.lines(level)
        ]
        compare(figure, "lines of constant modulus", "pixel", np.min(distances, axis=0))
        A = np.asarray(AMPLITUDES[kind](colors["x"].to_numpy(), colors["y"].to_numpy()))
        compare(figure, "phase", "rad", np.angle(A * np.exp(-1j * colors["value"].to_numpy())))
    table = pd.DataFrame(rows, columns=["figure", "quantity", "points", "unit", "rms", "largest"])
    return table.round({"rms": 5, "largest": 5})


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Colors of the published scale from -pi to pi in steps of pi/5.
COLORS = "#36b9cb #577cf0 #8348ef #c01dcb #dd1e7d #e9463e #f9a321 #d3d506 #5dd012 #2dcc73 #32bcc9"
PHASES = LinearSegmentedColormap.from_list("phases", COLORS.split())


def plot_phases() -> None:
    data = read_data(HERE / "fig4_2409_phase_evolution.csv")
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
        for ax, kind, panel in zip(axes, FIGURES, "ab", strict=True):
            for level in (-np.pi, -np.pi / 2, np.pi / 2, np.pi):
                ax.axhline(level, color="0.5", lw=0.8)
            ax.axhline(0, color="black", lw=0.6)
            ax.plot(data["t"], data[f"{kind}_naive"], color="#ff8000", lw=1.2, label="naive")
            ax.plot(data["t"], data[f"{kind}_exact"], "--", color="blue", lw=1.2, label="exact")
            ax.set(xlim=(0, 10), ylim=(-3.15, 3.15), xlabel="$t$", title=f"({panel}) {kind}, 4 degrees of freedom")
        axes[0].set_ylabel(r"$\arg \langle J|e^{\widehat{K}}|J\rangle$")
        plotting.box_axes(axes)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        plotting.savefig(fig, HERE / "fig4_2409_phase_evolution.pdf", webp=ASSETS / "repro_2409_fig4.webp", close=True)


def plot_map(kind: str, name: str) -> None:
    figure, xlabel, ylabel = MAPS[kind]
    darkest = 0.25 if kind == "bosons" else 0.0  # brightness of the published colors where the modulus is zero
    with jax.enable_x64():
        axis, A = amplitude_map(kind)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(3.6, 2.7))
        colors = PHASES(np.angle(A) / (2 * np.pi) + 0.5)[..., :3] * (darkest + (1 - darkest) * np.abs(A))[..., None]
        ax.imshow(colors, origin="lower", extent=(0, axis[-1], 0, axis[-1]), interpolation="bilinear")
        ax.contour(axis, axis, np.abs(A), LEVELS, colors="white", linewidths=0.8)
        ticks = {"ticks": (0, 2 * np.pi, 4 * np.pi), "labels": ("0", r"$2\pi$", r"$4\pi$")}
        ax.set_xticks(**ticks), ax.set_yticks(**ticks)
        ax.set(xlabel=f"${xlabel}$", ylabel=f"${ylabel}$")
        ax.spines[:].set_visible(False)
        gray = LinearSegmentedColormap.from_list("modulus", [str(darkest), "1"])
        modulus = fig.colorbar(ScalarMappable(Normalize(0, 1), gray), ax=ax, shrink=0.6, aspect=14)
        modulus.ax.hlines(LEVELS, 0, 1, color="white", lw=0.8)
        modulus.ax.set_title(r"$|\langle J|e^{\widehat{K}}|J\rangle|$", fontsize=7)
        phase = fig.colorbar(ScalarMappable(Normalize(-np.pi, np.pi), PHASES), ax=ax, shrink=0.6, aspect=14)
        phase.set_ticks(np.pi * np.arange(-2, 3) / 2, labels=[r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        phase.ax.set_title(r"$\arg \langle J|e^{\widehat{K}}|J\rangle$", fontsize=7)
        plotting.savefig(fig, HERE / f"{name}.pdf", webp=ASSETS / f"repro_2409_fig{figure}.webp", close=True)


def plot() -> None:
    plot_phases()
    plot_map("bosons", "fig6_2409_boson_overlap")
    plot_map("fermions", "fig8_2409_fermion_overlap")


FILES = {
    "fig4_modes.csv": (GENERATORS, modes),
    "fig4_2409_phase_evolution.csv": (GENERATORS, phases),
    "rotation.csv": (None, rotation),  # for the gallery of the website
    "agreement.csv": (GENERATORS, agreement),
}


def main(options: SweepOptions) -> None:
    make_files(FILES, HERE, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
