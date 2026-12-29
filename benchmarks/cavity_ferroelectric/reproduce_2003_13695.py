r"""Figs. 3 to 14 of `arXiv:2003.13695`: phonon polaritons of a dipolar insulator between two metals.

    python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --stage collect  # the tables and the figures

`README.md` explains the settings. Units are $c = \hbar = k_B = 1$. The unit of energy is the temperature in
Figs. 3, 8 and 14 and $\Omega$ in the other ones.
"""

from functools import cache, partial
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from digitize_2003_13695 import AXES, FAMILIES, PROFILE_LIMITS, PROFILE_PIXELS
from figures_2003 import draw
from gaussianx import quadrature
from gaussianx.experiment import SweepOptions, make_files, run_cli
from gaussianx.experiment.digitize import polyline_distance
from gaussianx.models.cavity_ferroelectric import (
    DipolarSlab,
    bulk_polaritons,
    guided_modes,
    lossy_soft_mode,
    mode_profile,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

TM = [*FAMILIES[0], *FAMILIES[1], "RTM0"]
TE = ["TE1", "TE0", "RTE5", "RTE4", "RTE3", "RTE2", "RTE1", "RTE0"]
SLAB = DipolarSlab()  # Omega = 1, g = 3.5, omega_p = 5 and d = 1
SOFTENED = {"bulk": 4.2, "4": 3.0, "3": 1.2, "2": 0.4, "1": 0.1}  # r_eff* of the lines of Fig. 14, read from them


def curve(panel: str, name: str, x, y) -> pd.DataFrame:
    return pd.DataFrame({"panel": panel, "curve": name, "x": np.asarray(x), "y": np.asarray(y)})


@cache
def published() -> pd.DataFrame:
    return pd.read_csv(DATA / "published.csv", dtype={"panel": str, "curve": str})


def published_line(panel: str, name: str) -> pd.DataFrame:
    return published().set_index(["panel", "curve"]).loc[(panel, name)].sort_values("x")


# ---------------------------------------------------------------------------
# Quadratic theory
# ---------------------------------------------------------------------------


def dispersions() -> list[pd.DataFrame]:
    """Figs. 4, 6, 12 and 14."""
    k, q, q_12 = np.linspace(0, 7, 141), np.linspace(0.1, 7, 139), np.linspace(0, 5, 101)
    lower, upper, longitudinal = bulk_polaritons(k, SLAB.Omega, SLAB.g)
    tables = [curve("4", "upper", k, upper), curve("4", "longitudinal", k, longitudinal), curve("4", "lower", k, lower)]
    tables += [curve("6", mode, q, omega) for mode, omega in zip(TM + TE, guided_modes(SLAB, q, TM + TE), strict=True)]
    tables.append(curve("6", "L", q, longitudinal))
    for g in (0.5, 1.5, 4):
        (omega,) = guided_modes(DipolarSlab(g=g, omega_p=2.0), q_12, ["RTM0"])
        tables.append(curve(f"12 g={g}", "RTM0", q_12, omega))
    for d, r_eff in SOFTENED.items():
        if d == "bulk":
            omega = np.sqrt(r_eff)
        else:
            (omega,) = guided_modes(DipolarSlab(Omega=np.sqrt(r_eff), d=float(d)), q, ["RTM0"])
        tables.append(curve("14", d, q, omega))
    return tables


def losses() -> list[pd.DataFrame]:
    """Fig. 7: the complex frequency of RTM0 at q = 0 between lossy metals."""
    gamma, tables = np.linspace(0.01, 1, 100), []
    for Omega in ("1", "0.5", "0.1", "0.01"):
        omega, _ = lossy_soft_mode(DipolarSlab(Omega=float(Omega)), gamma)
        tables += [curve("7a", Omega, gamma, omega.real), curve("7b", Omega, gamma, omega.imag)]
    return tables


PROFILES = {f"9 {mode} {name}": (mode, q) for mode in TM[:-1] for name, q in (("low", 0.1), ("high", 7.0))}
PROFILES |= {f"10 {mode}": (mode, 0.1) for mode in TE} | {"11c": ("RTM0", 0.1), "11d": ("RTM0", 7.0)}


def profile(panel: str, step: float) -> list[pd.DataFrame]:
    """The components of a mode function, divided by the largest value, with the signs of the published lines.

    The out-of-plane component jumps at the interfaces, so the metals begin at a small distance from them.
    """
    mode, q = PROFILES[panel]
    metal = np.arange(0.5, 2 + step / 2, step)
    metal[0] += 1e-6
    z = np.concatenate([-metal[::-1], np.linspace(-0.5, 0.5, round(1 / step) + 1), metal])
    omega = guided_modes(SLAB, jnp.array([q]), [mode])[0, 0]
    components = np.array(mode_profile(SLAB, z, q, omega, mode))
    ours = {"in-plane": components[0]} | ({} if mode.startswith(("TE", "RTE")) else {"out-of-plane": components[1]})
    lines = [published_line(panel, name) for name in ours]

    def correlation(signs):
        parts = [sign * np.interp(line["x"], z, u) for sign, line, u in zip(signs, lines, ours.values(), strict=True)]
        return np.corrcoef(np.concatenate(parts), pd.concat(lines)["y"])[0, 1]

    signs = max(product((1, -1), repeat=len(ours)), key=correlation)
    scale = abs(components).max()
    return [curve(panel, name, z, sign * u / scale) for sign, (name, u) in zip(signs, ours.items(), strict=True)]


# ---------------------------------------------------------------------------
# Thermal fluctuations of the phonons and the interaction U
# ---------------------------------------------------------------------------

G, OMEGA_P = SLAB.g, SLAB.omega_p
CELL, CUTOFF = 1e-3, 100.0  # volume of a unit cell and the largest wavevector
SOFT_CUTOFF = CUTOFF - 5, CUTOFF + 5  # the weight of a mode falls from 1 to 0 between these wavevectors


def weight(k):
    """Weight of a mode with the wavevector k. A sharp cutoff would add the standing waves in a slab one by one."""
    return jnp.clip((SOFT_CUTOFF[1] - k) / (SOFT_CUTOFF[1] - SOFT_CUTOFF[0]), 0, 1)


def summands(r_eff, omega, slope, square=1.0, quartic=1.0):
    r"""What a mode of the frequency $\omega$ adds to the three sums of `slab_sums`.

    `slope` is $\partial\omega / \partial r_\mathrm{eff}$. The mode function $f$ enters through two integrals over the
    slab, $\int |f|^2 dz$ and $(d \int |f|^4 dz)^{1/2}$. Both are 1 for a plane wave.
    """
    printed = G**4 / (G**4 + (r_eff - omega**2) ** 2) / (2 * jnp.sqrt(r_eff))
    return jnp.stack(jnp.broadcast_arrays(slope, printed * square, printed * quartic)) / jnp.tanh(omega / 2)


def bulk_sums(r_eff):
    """The sums of `slab_sums` for the bulk, where the mode functions are plane waves."""
    rule = quadrature.QuadratureGrid.gauss_legendre(400, 0.0, SOFT_CUTOFF[1])
    k = rule.nodes

    def frequencies(r_eff):
        """Those of the two transverse polarizations and of the longitudinal one."""
        lower, _, longitudinal = bulk_polaritons(k, jnp.sqrt(r_eff), G)
        return jnp.stack(jnp.broadcast_arrays(lower, lower, longitudinal))

    terms = summands(r_eff, *jax.jvp(frequencies, (r_eff,), (1.0,)))
    return CELL / (2 * jnp.pi**2) * jnp.sum(terms * weight(k) * k**2 * rule.weights, axis=(-2, -1))


def slab_sums(r_eff, d: int, omega_p=OMEGA_P):
    r"""Three sums per unit cell over the longitudinal and the lower transverse modes of a slab. The summands are

    1. $\coth(\omega / 2T) \, \partial\omega / \partial r_\mathrm{eff}$, which gives the exact variance of the phonons,
    2. $c \coth(\omega / 2T) / (2 \sqrt{r_\mathrm{eff}})$ with the weight $c$ of Eq. (G4), and
    3. the same with the weight $\tilde c$ of Eq. (G6).
    """
    count = int(SOFT_CUTOFF[1] * d / np.pi) + 2
    # A mode function depends on the mode only through its frequency, polarization and parity.
    families = {
        "RTM0": [f"RTM{n}" for n in range(0, count, 2)],
        "RTM1": ["AS1", *(f"RTM{n}" for n in range(1, count, 2))],
        "RTE0": [f"RTE{n}" for n in range(0, count, 2)],
        "RTE1": [f"RTE{n}" for n in range(1, count, 2)],
    }
    rule = quadrature.QuadratureGrid.gauss_legendre(150, 0.0, SOFT_CUTOFF[1])
    inside = quadrature.QuadratureGrid.gauss_legendre(400, -d / 2, d / 2)
    q = rule.nodes

    # The longitudinal modes are standing waves with 1, 2, ... half waves across the slab, all of the same frequency.
    across = jnp.arange(1, count)[:, None] * jnp.pi / d
    k = jnp.hypot(q, across)
    longitudinal = jnp.sqrt(r_eff + G**2)
    quartic = jnp.sqrt(1.5 - 2 * (q * across / k**2) ** 2)
    terms = summands(r_eff, longitudinal, 1 / (2 * longitudinal), quartic=quartic) * weight(k)
    total = jnp.sum(terms * q * rule.weights, axis=(-2, -1))

    def moments(name, omega, q):
        slab = DipolarSlab(jnp.sqrt(r_eff), G, omega_p, d)
        density = sum(u**2 for u in mode_profile(slab, inside.nodes, q, omega, name))
        return inside.weights @ density, jnp.sqrt(d * (inside.weights @ density**2))

    for name, modes in families.items():
        omega, slope = jax.jvp(
            lambda r, modes=modes: guided_modes(DipolarSlab(jnp.sqrt(r), G, omega_p, d), q, modes), (r_eff,), (1.0,)
        )
        k = omega * jnp.sqrt(1 + G**2 / (r_eff - omega**2))
        both = jax.vmap(jax.vmap(partial(moments, name)), (0, None))(omega, q)
        # A surface mode has k < q and decays from the interfaces, so its cutoff applies to q.
        terms = summands(r_eff, omega, slope, *both) * weight(jnp.maximum(k, q))
        total += jnp.sum(jnp.where(k < SOFT_CUTOFF[1], terms, 0) * q * rule.weights, axis=(-2, -1))
    return CELL / (2 * jnp.pi * d) * total


@partial(jax.jit, static_argnames="d")
def ratios(r_eff, d: int, omega_p=OMEGA_P):
    """`slab_sums` divided by `bulk_sums` for an array of effective phonon frequencies squared."""
    return jax.lax.map(lambda r: slab_sums(r, d, omega_p) / bulk_sums(r), r_eff).T


def bulk_variance(r_eff):
    r"""The sum $S$ behind the green lines of Fig. 8(a), which obey $F_v = r S + U S^2$."""
    return CELL * CUTOFF**3 / (6 * np.pi**2) / np.tanh(np.sqrt(r_eff) / 2)


# The value of r_eff* that belongs to the published transition of the bulk at r = -165 for U = 1, so S = -r / 2U = 82.5.
# For r_eff* = 0, where S diverges, there would be no transition at a finite r.
THRESHOLD = 4 * np.arctanh(bulk_variance(np.inf) / 82.5) ** 2


def variance(r_eff, d: str):
    """`bulk_variance`, for a slab times the exact ratio of the variances in the slab and in the bulk.

    The ratio changes by at most 3% between r_eff = 0.1 and 10, so it is enough to compute it at 11 points.
    """
    if d == "bulk":
        return bulk_variance(r_eff)
    few = np.geomspace(r_eff[0], r_eff[-1], 11)
    return bulk_variance(r_eff) * np.interp(r_eff, few, ratios(few, int(d))[0])


def free_energies() -> list[pd.DataFrame]:
    """Fig. 8(a)."""
    r_eff = np.geomspace(0.1, 10, 201)
    S = {d: variance(r_eff, d) for d in ("1", "3", "bulk")}
    return [curve(f"8a r={r}", d, r_eff, r * S[d] + S[d] ** 2) for r in (-20, -40, -60) for d in S]


def boundaries() -> pd.DataFrame:
    """Transitions of Figs. 3(c) and 8(b) in the published figures and from the exact sum over the modes.

    The main panel of Fig. 3(c) repeats the case U = 1 of Fig. 8(b).
    """
    slabs = [(d, OMEGA_P) for d in range(1, 6)] + [(1, omega_p) for omega_p in (10.0, 15.0, 20.0, 25.0)]
    ratio = {(d, omega_p): float(ratios(np.array([THRESHOLD]), d, omega_p)[0, 0]) for d, omega_p in slabs}
    points, rows = published(), []
    for panel, U in (("8b U=1", 1), ("8b U=2", 2), ("8b U=3", 3), ("3c inset", 1)):
        for _, line, r, y in points[points["panel"] == panel].itertuples(index=False):
            d, omega_p = (1, float(round(y))) if panel == "3c inset" else (round(y), OMEGA_P)
            ours = -2 * U * bulk_variance(THRESHOLD) * (1 if line == "bulk" else ratio[d, omega_p])
            rows.append((panel, line, U, omega_p, np.inf if line == "bulk" else d, round(r), round(ours, 1)))
    return pd.DataFrame(rows, columns=["panel", "curve", "U", "omega_p", "d", "published", "ours"])


def published_variance(d: str) -> tuple[np.ndarray, np.ndarray]:
    """r_eff and S from a line of Fig. 8(a) for r = -60: the solution of F = -60 S + S^2 to the right of its minimum."""
    x, F = published_line("8a r=-60", d).to_numpy().T
    right = slice(F.argmin() + 1, None)
    return x[right], 30 - np.sqrt(900 + F[right])


def variances() -> pd.DataFrame:
    """Variance of the phonons in a slab divided by that in the bulk: in Fig. 8(a) and from the sums over the modes."""
    r_eff, tables = np.array([1.0, 2.0, 4.0, 6.0, 9.0]), []
    for d in (1, 3):
        read = np.interp(r_eff, *published_variance(str(d))) / bulk_variance(r_eff)
        exact, c, c_tilde = ratios(r_eff, d)
        columns = {"fig_8a": read, "exact": exact, "printed_c": c, "printed_c_tilde": c_tilde}
        tables.append(pd.DataFrame({"d": d, "r_eff": r_eff, **columns}))
    return pd.concat(tables).round(3)


def softening() -> pd.DataFrame:
    """r_eff* for r = -45 and U = 1, where S = 22.5: in Fig. 14, in Fig. 8(a), and from the exact sum over the modes."""
    r_eff, rows = np.linspace(3, 5, 201), []
    for d, drawn in SOFTENED.items():
        x, S = published_variance(d) if d in ("1", "3", "bulk") else (np.array([np.nan]), np.zeros(1))
        rows.append((d, drawn, np.interp(-22.5, -S, x), np.interp(-22.5, -variance(r_eff, d), r_eff)))
    return pd.DataFrame(rows, columns=["d", "fig_14", "fig_8a", "exact"]).round(3)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def figures() -> pd.DataFrame:
    tables = [*dispersions(), *losses(), *free_energies()]
    for panel in PROFILES:
        tables += profile(panel, 0.02)
    table = pd.concat(tables)
    return table.assign(x=table["x"].round(6), y=[float(f"{y:.6g}") for y in table["y"]])


def our_lines() -> pd.DataFrame:
    return pd.read_csv(DATA / "figures.csv", dtype={"panel": str, "curve": str})


def mode_distances(panel: str) -> dict[str, np.ndarray]:
    """Distances of the published points from our lines in a panel of Figs. 9 to 11.

    The captions state no normalization, so the zero and the scale of the panel are those of best agreement.
    """
    lines = {table["curve"].iloc[0]: table[["x", "y"]].to_numpy().T for table in profile(panel, 0.005)}
    points = [published_line(panel, name).to_numpy() for name in lines]
    pixel = np.divide(np.ptp(PROFILE_LIMITS, axis=1), PROFILE_PIXELS[panel.split()[0]])

    def distances(fit):
        """To the nearest of the three parts of each line, in the slab and in the two metals."""
        found = []
        for (z, component), dots in zip(lines.values(), points, strict=True):
            line = np.stack([z, fit[0] + fit[1] * component], axis=1)
            parts = line[z < -0.5], line[abs(z) <= 0.5], line[z > 0.5]
            found.append(np.min([polyline_distance(dots, part, pixel) for part in parts], axis=0))
        return found

    fit = least_squares(lambda fit: np.concatenate(distances(fit)), (0, 0.9), loss="soft_l1").x
    return dict(zip(lines, distances(fit), strict=True))


def agreement() -> pd.DataFrame:
    """Distances of the published points from our lines in pixels of the published bitmaps."""
    ours = our_lines().groupby(["panel", "curve"])
    distances = {}
    for (panel, name), points in published().groupby(["panel", "curve"], sort=False):
        line = ("6" if panel.startswith("6") else panel, name)
        if panel in AXES and line in ours.groups and (panel[0] != "8" or name == "bulk"):
            both = [AXES[panel].positions(rows[["x", "y"]].to_numpy()) for rows in (points, ours.get_group(line))]
            distances[panel, name] = polyline_distance(*both)
    for panel in PROFILES:
        distances |= {(panel, name): distance for name, distance in mode_distances(panel).items()}
    rows = [(*line, len(x), np.sqrt(np.mean(x**2)), x.max()) for line, x in distances.items()]
    return pd.DataFrame(rows, columns=["panel", "curve", "points", "rms", "largest"]).round(2)


FILES = {
    "figures.csv": (None, figures),
    "boundaries.csv": (None, boundaries),
    "variances.csv": (None, variances),
    "softening.csv": (None, softening),
    "agreement.csv": (None, agreement),
}


def plot() -> None:
    draw(our_lines(), pd.read_csv(DATA / "boundaries.csv"), HERE)


def main(options: SweepOptions) -> None:
    make_files(FILES, DATA, options, root=HERE / "runs", plot=plot)


if __name__ == "__main__":
    run_cli(SweepOptions, main)
