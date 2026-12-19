"""Reproduce Figs. 2, 3 and 4(a) of arXiv:1512.07238 (bound states in boson impurity models).

Stages, each reading and writing CSV files under `data/`:

    python reproduce_1512_07238.py variational             # ansatz on the infinite chain (lines)
    python reproduce_1512_07238.py exact --list            # exact marker points, cheapest first
    python reproduce_1512_07238.py exact --point 17        # one point; `--point all` runs every one in turn
    python reproduce_1512_07238.py collect                 # merge new point files into data/exact.csv and summary.json
    python reproduce_1512_07238.py plot                    # figures from the stored CSV files

The paper's markers are DMRG on 1000 bath sites. The markers here are exact: the
two-excitation T-matrix on 1001 sites or more, the three-excitation T-matrix on the same
chain where its root is isolated (energy only), and otherwise diagonalization of the
N-excitation sector on an open chain whose half-width is a fixed multiple of the
variational localization length. Sectors above `--max-dimension` states and chains
longer than `MAX_HALF_WIDTH` are not listed. Every point is stored on its own, so points
can run independently, for instance as one job-array task each.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import plotting as plots
from gaussianx.experiment import dump, read_rows, write_rows
from gaussianx.models import boson_impurity_bound as bi

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
POINTS = DATA / "exact_points"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2016_boson_impurity"

# Marker couplings read off the published figures: 0.02-0.10 in steps of 0.01, then steps of 0.05.
MARKER_OMEGAS = [round(0.01 * k, 2) for k in range(2, 11)] + [round(0.05 * k, 2) for k in range(3, 21)]
LINE_OMEGAS = np.geomspace(0.015, 1.05, 60)
# (N, Delta) pairs shown in Figs. 2-4.
CASES = [(N, 0.0) for N in (2, 3, 4, 5)] + [(N, Delta) for N in (3, 4) for Delta in (0.2, -0.2)]
FIG4_OMEGA = 0.5
T_MATRIX_HALF_WIDTH = 500  # 1001 sites, the bath size of the paper's DMRG
MAX_HALF_WIDTH = 1200  # longer bound states are skipped; the paper's 1000 sites would not hold them either
WIDTH_FACTOR = 10.0  # half-width of the diagonalized chain in units of the variational xi_g
MAX_RESTARTS = 300  # Lanczos cycles of 80 steps; the gap closes at weak coupling
RESIDUAL = 1e-9  # points with a larger residual norm are not stored

VARIATIONAL_FIELDS = (
    "N", "Delta", "Omega", "energy", "binding_energy", "alpha", "beta", "gamma", "e1", "e2",
    "xi_g", "xi_e", "p_plus", "p_minus", "gradient", "converged",
)  # fmt: skip
EXACT_FIELDS = (
    "N", "Delta", "Omega", "method", "half_width", "dimension", "energy", "binding_energy",
    "impurity_occupation", "xi_g", "xi_e", "p_plus", "p_minus", "p_rest", "residual", "seconds",
)  # fmt: skip


def binding_energy(energy, Delta):
    """Distance of E_N below the lowest state without a bound boson: |E_N - Delta Theta(-Delta)|."""
    return abs(energy - min(Delta, 0.0))


def table(path: Path) -> list[dict]:
    """Rows of a stored table; empty fields (quantities a method does not give) read as NaN."""
    return read_rows(path, types={"method": str}, default=lambda text: float(text) if text else math.nan)


def run_variational() -> None:
    omegas = np.unique(np.concatenate([LINE_OMEGAS, MARKER_OMEGAS]))
    sweep = jax.jit(
        jax.vmap(
            lambda Omega, Delta, N: bi.variational_bound_state(bi.BosonImpurityModel(Delta, Omega), N),
            in_axes=(0, None, None),
        )
    )
    rows = []
    for N, Delta in CASES:
        start = time.perf_counter()
        states = jax.tree.map(np.asarray, sweep(jnp.asarray(omegas), Delta, float(N)))
        for i, Omega in enumerate(omegas):
            energy = states.energy[i]
            rows.append(
                [N, Delta, f"{Omega:.12g}", repr(float(energy)), repr(float(binding_energy(energy, Delta)))]
                + [repr(float(v)) for v in states.amplitudes[i]]
                + [repr(float(v)) for v in states.poles[i]]
                + [repr(float(states.xi_g[i])), repr(float(states.xi_e[i]))]
                + [repr(float(v)) for v in states.correlation_eigenvalues[i, :2]]
                + [f"{states.gradient[i]:.3e}", int(states.converged[i])]
            )
        print(
            f"variational N={N} Delta={Delta:+.1f}: {len(omegas)} couplings, "
            f"{int(states.converged.sum())} converged, max gradient {states.gradient.max():.1e}, "
            f"{time.perf_counter() - start:.1f} s",
            flush=True,
        )
    write_rows(DATA / "variational.csv", rows, VARIATIONAL_FIELDS, lineterminator="\n")


def exact_points(max_dimension: float) -> list[dict]:
    """Marker points within reach, cheapest first: T-matrix points, then sectors by dimension."""
    xi = {(row["N"], row["Delta"], row["Omega"]): row["xi_g"] for row in table(DATA / "variational.csv")}
    points = []
    for N, Delta in CASES:
        for Omega in MARKER_OMEGAS:
            half_width = max(30, math.ceil(WIDTH_FACTOR * xi[N, Delta, Omega]))
            # N bath bosons, or N - 1 with the impurity excited.
            dimension = math.comb(half_width + N, N) + math.comb(half_width + N - 1, N - 1)
            # The three-excitation root is isolated only at positive detuning (see the README).
            t_matrix = N == 2 or (N == 3 and Delta > 0)
            if half_width <= MAX_HALF_WIDTH and (t_matrix or dimension <= max_dimension):
                points.append({"N": N, "Delta": Delta, "Omega": Omega, "half_width": half_width, "dimension": dimension, "t_matrix": t_matrix})
    return sorted(points, key=lambda point: (not point["t_matrix"], point["dimension"]))


def point_file(point: dict) -> Path:
    return POINTS / f"N{point['N']}_Delta{point['Delta']:+.1f}_Omega{point['Omega']:.2f}.csv"


def stored_rows() -> dict[tuple, dict]:
    """Collected rows and point files not yet collected, keyed by (N, Delta, Omega)."""
    paths = [path for path in (DATA / "exact.csv", *sorted(POINTS.glob("*.csv"))) if path.exists()]
    rows = [row for path in paths for row in read_rows(path)]
    return {(int(row["N"]), float(row["Delta"]), float(row["Omega"])): row for row in rows}


def run_exact(point: dict, max_dimension: float) -> None:
    N, Delta, Omega, half_width = point["N"], point["Delta"], point["Omega"], point["half_width"]
    start = time.perf_counter()
    long_chain = bi.BosonImpurityModel.folded_chain(Delta, Omega, max(half_width, T_MATRIX_HALF_WIDTH))
    row = {"N": N, "Delta": Delta, "Omega": Omega, "method": "t_matrix", "half_width": long_chain.hopping.shape[0] - 1}
    three_energy = float(bi.exact_three_excitation_energy(long_chain)) if N == 3 and point["t_matrix"] else math.nan
    if N == 2:
        state = bi.exact_two_excitation_bound_state(long_chain)
    elif np.isfinite(three_energy):
        state = None  # the three-excitation T-matrix gives the energy only
        energy = three_energy
    elif point["dimension"] > max_dimension:
        print(f"skip N={N} Delta={Delta:+.1f} Omega={Omega}: {point['dimension']} states", flush=True)
        return
    else:
        chain = bi.BosonImpurityModel.folded_chain(Delta, Omega, half_width)
        state = bi.exact_fock_bound_state(chain, N, max_restarts=MAX_RESTARTS)
        row |= {"method": "fock", "half_width": half_width, "dimension": point["dimension"]}
        if not state.residual < RESIDUAL:
            print(f"not converged N={N} Delta={Delta:+.1f} Omega={Omega}: residual {state.residual:.1e}", flush=True)
            return
    if state is not None:
        state = jax.tree.map(np.asarray, state)
        energy = float(state.energy)
        p_plus, p_minus = state.correlation_eigenvalues[:2]
        row |= {
            "impurity_occupation": repr(float(state.impurity_occupation)),
            "xi_g": repr(float(state.xi_g)),
            "xi_e": repr(float(state.xi_e)),
            "p_plus": repr(float(p_plus)),
            "p_minus": repr(float(p_minus)),
            "p_rest": repr(float(N - p_plus - p_minus)),
            "residual": f"{state.residual:.3e}",
        }
    row |= {
        "energy": repr(energy),
        "binding_energy": repr(float(binding_energy(energy, Delta))),
        "seconds": f"{time.perf_counter() - start:.1f}",
    }
    write_rows(point_file(point), [row], EXACT_FIELDS, lineterminator="\n")
    print(
        f"exact N={N} Delta={Delta:+.1f} Omega={Omega}: {row['method']}, M={row['half_width']}, "
        f"dim={row.get('dimension', 'n/a')}, E={energy:.10f}, residual={row.get('residual', 'n/a')}, {row['seconds']} s",
        flush=True,
    )


def run_collect() -> None:
    rows = stored_rows()
    ordered = [rows[key] for key in sorted(rows, key=lambda key: (key[0], -key[1], -key[2]))]
    write_rows(DATA / "exact.csv", ordered, EXACT_FIELDS, lineterminator="\n")
    for path in POINTS.glob("*.csv"):
        path.unlink()
    print(f"collected {len(ordered)} points into {DATA / 'exact.csv'}")
    write_summary()


SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def power_of_ten(value: float) -> str:
    """`1.06 × 10⁸` for 105810824."""
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{float(mantissa):g} × 10{str(int(exponent)).translate(SUPERSCRIPT)}"


def write_summary() -> None:
    """Marker coverage per curve, read by the paper record's measurements."""
    exact = table(DATA / "exact.csv")
    curves = {}
    for N, Delta in CASES:
        rows = [row for row in exact if (row["N"], row["Delta"]) == (N, Delta)]
        sectors = [row["dimension"] for row in rows if row["method"] == "fock"]
        curves[f"N{N}_Delta{Delta:+.1f}"] = {
            "markers": len(rows),
            "weakest_coupling": min(row["Omega"] for row in rows),
            "chain_sites": int(2 * max(row["half_width"] for row in rows) + 1),
            **({"largest_sector": power_of_ten(max(sectors))} if sectors else {}),
        }
    largest = max(row["dimension"] for row in exact if row["method"] == "fock")
    done = {(row["N"], row["Delta"], row["Omega"]) for row in exact}
    missing = sorted(p["dimension"] for p in exact_points(math.inf) if (p["N"], p["Delta"], p["Omega"]) not in done)
    dump(
        DATA / "summary.json",
        {
            "points": len(exact),
            "largest_sector": power_of_ten(largest),
            "missing": {
                "points": len(missing),
                "sectors": f"{power_of_ten(missing[0])} to {power_of_ten(missing[-1])}" if missing else "none",
            },
            "curves": curves,
        },
    )


def run_plot() -> None:
    from matplotlib.lines import Line2D
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    variational = table(DATA / "variational.csv")
    exact = table(DATA / "exact.csv")

    def column(rows, N, Delta, x, y):
        chosen = sorted(
            (row[x], row[y]) for row in rows if (row["N"], row["Delta"]) == (N, Delta) and np.isfinite(row[y])
        )
        return np.asarray(chosen).reshape(-1, 2).T

    def plain_ticks(axis, values):
        axis.set_ticks(values, [f"{value:g}" for value in values])
        axis.set_minor_formatter(NullFormatter())

    def save(fig, k):
        plots.savefig(fig, HERE / f"repro_1512_fig{k}.pdf", webp=ASSETS / f"repro_1512_fig{k}.webp", close=True)

    method = [Line2D([], [], color=plots.GRAY, lw=1.2), Line2D([], [], color=plots.GRAY, marker="o", mfc="none", ls="")]
    with plots.style():
        # Fig. 2: binding energy against coupling on the three paths, N = 3 and 4.
        paths = [(0.0, plots.INK, "s"), (0.2, plots.RUST, "^"), (-0.2, plots.BLUE, "o")]
        fig, axes = plt.subplots(2, 1, figsize=(3.6, 5.2), sharex=True, constrained_layout=True)
        for ax, N, label in zip(axes, (3, 4), "ab", strict=True):
            for Delta, color, marker in paths:
                ax.loglog(*column(variational, N, Delta, "Omega", "binding_energy"), color=color, lw=1.2)
                ax.loglog(
                    *column(exact, N, Delta, "Omega", "binding_energy"),
                    marker, color=color, mfc="none", ms=4.5, label=rf"$\Delta/J = {Delta:g}$",
                )  # fmt: skip
            # Small-coupling power laws of Table I, checked by the fitted slopes in the README.
            for x, y, color, power in [(0.06, 0.035, plots.INK, "4/3"), (0.03, 0.0022, plots.BLUE, "2"), (0.045, 3e-4, plots.RUST, "4")]:
                ax.text(x, y, rf"$\propto \Omega^{{{power}}}$", color=color, ha="center")
            ax.set_ylim(1e-4, 0.9)
            ax.set_ylabel(rf"$\widetilde{{E}}_{N}/J$")
            ax.text(0.03, 0.93, f"({label})", transform=ax.transAxes, va="top")
        axes[0].legend(loc="lower right")
        axes[1].legend(method, ["ansatz, infinite chain", "exact, finite chain"], loc="lower right")
        axes[1].set_xlim(0.015, 1.1)
        plain_ticks(axes[1].xaxis, [0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        axes[1].set_xlabel(r"$\Omega/J$")
        save(fig, 2)

        # Fig. 3: localization lengths at resonance, N = 2..5.
        colors = {2: plots.INK, 3: plots.BLUE, 4: plots.RUST, 5: plots.TEAL}
        markers = {2: "s", 3: "o", 4: "^", 5: "p"}
        fig, axes = plt.subplots(2, 1, figsize=(3.6, 5.2), sharex=True, constrained_layout=True)
        for ax, field, label in zip(axes, ("xi_g", "xi_e"), "ab", strict=True):
            for N in (5, 4, 3, 2):
                ax.loglog(*column(variational, N, 0.0, "Omega", field), color=colors[N], lw=1.2)
                omega, xi = column(exact, N, 0.0, "Omega", field)
                shown = omega <= 0.5
                ax.loglog(omega[shown], xi[shown], markers[N], color=colors[N], mfc="none", ms=4.5, label=f"$N = {N}$")
            ax.set_ylabel(rf"$\xi_{{\mathrm{{{field[-1]}}}}}$")
            ax.text(0.97, 0.93, f"({label})", transform=ax.transAxes, va="top", ha="right")
        axes[0].set_ylim(2.5, 50)
        plain_ticks(axes[0].yaxis, [5, 10, 20, 50])
        axes[1].set_ylim(3.5, 50)
        plain_ticks(axes[1].yaxis, [5, 10, 15, 20, 30, 50])
        axes[0].legend(loc="lower left")
        axes[1].legend(method, ["ansatz, infinite chain", "exact, finite chain"], loc="lower left")
        axes[1].set_xlim(0.016, 1.05)
        plain_ticks(axes[1].xaxis, [0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        axes[1].set_xlabel(r"$\Omega/J$")
        save(fig, 3)

        # Fig. 4(a): eigenvalues of the one-body correlation matrix at Delta = 0, Omega = 0.5.
        fig, ax = plt.subplots(figsize=(3.6, 2.9), constrained_layout=True)
        at_point = [
            row for row in exact if (row["Delta"], row["Omega"]) == (0.0, FIG4_OMEGA) and np.isfinite(row["p_plus"])
        ]
        ansatz = [row for row in variational if (row["Delta"], row["Omega"]) == (0.0, FIG4_OMEGA)]
        numbers = [row["N"] for row in at_point]
        series = [("p_plus", "s", plots.INK, r"$p_+$"), ("p_minus", "o", plots.BLUE, r"$p_-$")]
        for field, marker, color, label in series:
            ax.semilogy(numbers, [row[field] for row in at_point], marker, color=color, ms=5, label=f"{label} exact")
            ax.semilogy(
                [row["N"] for row in ansatz], [row[field] for row in ansatz], "x", color=color, ms=7, label=f"{label} ansatz"
            )
        ax.semilogy(numbers, [row["p_rest"] for row in at_point], "^", color=plots.RUST, ms=5, label=r"$N - p_+ - p_-$ exact")
        ax.set_xlabel(r"$N$")
        ax.set_ylabel("Eigenvalues")
        ax.set_xticks([2, 3, 4, 5])
        ax.set_ylim(3e-4, 9)
        ax.legend(loc="center right", fontsize=7)
        save(fig, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("variational")
    exact = stages.add_parser("exact")
    exact.add_argument("--max-dimension", type=float, default=1.5e8, help="largest sector to diagonalize")
    which = exact.add_mutually_exclusive_group(required=True)
    which.add_argument("--list", action="store_true", help="print the points and exit")
    which.add_argument("--point", help="index in the list, or `all`")
    stages.add_parser("collect")
    stages.add_parser("plot")
    args = parser.parse_args()
    with jax.enable_x64():
        if args.stage == "variational":
            run_variational()
        elif args.stage == "exact":
            points = exact_points(args.max_dimension)
            done = stored_rows()
            if args.list:
                for index, point in enumerate(points):
                    print(index, point, "done" if (point["N"], point["Delta"], point["Omega"]) in done else "")
            else:
                for point in points if args.point == "all" else [points[int(args.point)]]:
                    if (point["N"], point["Delta"], point["Omega"]) not in done:
                        run_exact(point, args.max_dimension)
        elif args.stage == "collect":
            run_collect()
        else:
            run_plot()


if __name__ == "__main__":
    main()
