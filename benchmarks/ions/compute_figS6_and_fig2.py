"""Fig. S6 domain walls (N <= 96) and the Fig. 2 phase boundaries of 2108.13730.

Fig. 2 scans (filling, xi, F_z) at N = 48 with every Slater seed of `ground` (array tasks run
`--fig2-shard INDEX COUNT`, one cached run per start), then `--fig2-merge` keeps the lowest energy of each branch
(phase separated, polarized CDW, uniform) and interpolates where the branches cross.

Fig. S6 runs one (N, F_z) point per array task (`--s6-point INDEX`) from the phase-separated
seed, without warm starts, and `--s6-merge` keeps the converged phase-separated points.

At xi = 3.0 (soft limit, K = I + 1000 L), non-uniform phonon modes have Omega_n ~ 10-65
so fixing lam = polaron(H, 1.0) and root = vacuum_root(H) reproduces full-chart
energies to 3e-5 per site and domain-wall widths W_z to 4 significant digits while
avoiding stiff O(4200) phonon curvature in L-BFGS and compiling only one XLA graph.
We verify this against full-chart minimization at N = 24 and N = 48.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from gaussianx.gaussian import fermions
from gaussianx.models import ions
from gaussianx.observable.spectra import first_downward_zero
from gaussianx.experiment import Config, Run, read_rows, records, runs, sweep, write_rows

from . import ground, solve

HERE = Path(__file__).resolve().parent


def _fast_obs(H, state) -> dict:
    N = H.K.shape[-1]
    b, Gamma_f = state.reference.bosons, state.reference.fermions.Gamma_f
    lam = state.transformation.lam
    n, _ = fermions.density_correlations(Gamma_f)
    _, cdw, _ = ions.textures(Gamma_f, lam, b.Delta_R[:N])
    q = jnp.linspace(0.0, 2.0 * jnp.pi, 2 * N + 1)
    S = ions.structure_factor(Gamma_f, q)
    return {
        "density": np.asarray(n),
        "cdw": float(cdw),
        "q": np.asarray(q),
        "structure": np.asarray(S),
    }


def _make_orb_solver(N: int, N_e: int):
    """Compile ONE orbitals-only value_and_grad kernel reusable across all (xi, F_z)."""
    vg_orb = jax.jit(
        jax.value_and_grad(
            lambda orb, lam, root, H_: solve._objective(
                {"orbitals": orb, "lam": lam, "root": root}, H_, None, 0.0, 0.0
            )
        )
    )
    t0 = time.perf_counter()
    H0 = solve.model(N, 0.0, jnp.asarray(1.0, dtype=jnp.float64))
    orb0 = jnp.asarray(ground.orbitals(H0, N_e, "free", np.random.default_rng(0)), dtype=jnp.float64)
    lam0 = solve.polaron(H0, 1.0)
    root0 = solve.vacuum_root(H0)
    v1, g1 = vg_orb(orb0, lam0, root0, H0)
    jax.block_until_ready((v1, g1))
    print(f"[orb compile N={N}, N_e={N_e}] {time.perf_counter() - t0:.1f}s", flush=True)

    def run(
        xi: float,
        F_z: float,
        *,
        seed: str = "ps",
        fraction: float = 1.0,
        orb_init: np.ndarray | None = None,
        maxiter: int = 35,
        gtol: float = 1e-4,
    ):
        H = solve.model(N, float(xi), jnp.asarray(float(F_z), dtype=jnp.float64))
        t_s = time.perf_counter()
        if orb_init is None:
            orb = jnp.asarray(ground.orbitals(H, N_e, seed, np.random.default_rng(0)), dtype=jnp.float64)
        else:
            orb = jnp.asarray(orb_init, dtype=jnp.float64)
        lam = solve.polaron(H, fraction)
        root = solve.vacuum_root(H)

        def fg_orb(v):
            val, gr = vg_orb(jnp.asarray(v.reshape(N, N_e), dtype=jnp.float64), lam, root, H)
            return float(val), np.asarray(gr, dtype=np.float64).ravel()

        r1 = minimize(
            fg_orb,
            np.asarray(orb, dtype=np.float64).ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "gtol": gtol, "ftol": 1e-11, "maxcor": 20},
        )
        orb_opt = jnp.asarray(r1.x.reshape(N, N_e), dtype=jnp.float64)
        chart = {"orbitals": orb_opt, "lam": lam, "root": root}
        state = solve.state_of(H, chart, None)
        obs = _fast_obs(H, state)
        return {
            "chart": chart,
            "obs": obs,
            "E_2N": float(r1.fun) / (2 * N),
            "grad": float(np.max(np.abs(r1.jac))),
            "nit": int(r1.nit),
            "converged": bool(r1.success),
            "dt": time.perf_counter() - t_s,
        }

    return run


S6_XI = 3.0
S6_POINTS = tuple(
    (N, F_z)
    for N, couplings in (
        (32, (10.0, 9.0, 8.0, 7.0, 6.5)),
        (48, (10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.75, 4.5)),
        (64, (10.0, 9.0, 8.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0)),
        (96, (10.0, 8.0, 6.5, 6.0, 5.0, 4.0, 3.5)),
    )
    for F_z in couplings
)
S6_RUNS = HERE / "runs" / "s6"


def run_s6_point(index: int, maxiter: int = 20000, gtol: float = 1e-5) -> None:
    """One Fig. S6 point from the phase-separated seed; a run that hits `maxiter` is kept with converged = False."""
    N, Fz = S6_POINTS[index]
    path = S6_RUNS / f"N{N}_F{Fz:g}.csv"
    if path.exists():
        return
    res = _make_orb_solver(N, N // 2)(S6_XI, Fz, seed="ps", fraction=1.0, maxiter=maxiter, gtol=gtol)
    n = res["obs"]["density"]
    pos = np.arange(1.0, N + 1.0)
    w = 1.0 - np.abs(2.0 * n - 1.0)
    zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
    wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
    row = {
        "N": N,
        "F_z": Fz,
        "E_2N": res["E_2N"],
        "contrast": abs(float(n[: N // 2].mean() - n[N // 2 :].mean())),
        "W_z_s46": wz_s46,
        "W_z_rms": float(np.sqrt(max(wz_s46, 0.0))),
        "W_z_l1": float(np.sum(w)),
        "z_c": zc,
        "grad": res["grad"],
        "iterations": res["nit"],
        "converged": res["converged"],
        "seconds": res["dt"],
    }
    print(row, flush=True)
    S6_RUNS.mkdir(parents=True, exist_ok=True)
    write_rows(path, [row])
    print(f"wrote {path}", flush=True)


def merge_s6() -> None:
    """Converged phase-separated points of every size -> s6_domain_wall.csv (the plotted table)."""
    rows = pd.concat([pd.read_csv(path) for path in sorted(S6_RUNS.glob("*.csv"))])
    print(f"s6: {int((~rows['converged']).sum())} of {len(rows)} points unconverged, dropped", flush=True)
    keep = rows[rows["converged"] & (rows["contrast"] > 0.25)].sort_values(["N", "F_z"])
    write_rows(HERE / "s6_domain_wall.csv", keep.to_dict("records"))
    print(f"wrote {HERE / 's6_domain_wall.csv'}", flush=True)


FIG2_N = 48
FIG2_XI = tuple(float(x) for x in np.round(np.linspace(-3.0, 3.0, 21), 1))
FIG2_FZ = tuple(float(f) for f in np.round(np.geomspace(0.8, 5.0, 16), 3))
FIG2_SEEDS = ("free", "cdw", "ps", "half")
FIG2_FRACTIONS = (1.0, 0.5)  # initial lambda as a fraction of the full polaron shift
FIG2_STARTS = len(FIG2_SEEDS) * len(FIG2_FRACTIONS)
FIG2_RUNS = HERE / "runs" / "fig2_starts"


class Fig2Start(Config):
    """One Slater start of the Fig. 2 scan. Every field enters the run's identity."""

    nu: float
    xi: float
    F_z: float
    seed: str
    fraction: float
    N: int = FIG2_N
    gtol: float = 1e-6
    maxiter: int = 10000

    @property
    def slug(self) -> str:
        return f"nu{self.nu:g}_xi{self.xi:+.1f}_F{self.F_z:.3f}_{self.seed}{self.fraction:g}"


def fig2_starts() -> list[Fig2Start]:
    """Every start of the scan: filling, xi, F_z, then the seeds and fractions in the order they are drawn."""
    return [
        Fig2Start(nu=nu, xi=xi, F_z=F_z, seed=seed, fraction=fraction)
        for nu in (0.5, 0.25)
        for xi in FIG2_XI
        for F_z in FIG2_FZ
        for seed in FIG2_SEEDS
        for fraction in FIG2_FRACTIONS
    ]


def stop_reason(converged: bool, exhausted: bool) -> str:
    """Why L-BFGS stopped: at the tolerance, on a line search that found no step, or at the step cap."""
    if converged:
        return "converged"
    return "line_search" if exhausted else "max_steps"


@jax.enable_x64()
def solve_fig2_start(config: Fig2Start, run: Run) -> dict:
    """Minimize one start in checkpointed pieces, with a trace row (steps, energy, residual) per piece.

    All starts of a point are drawn from one generator in the order of `fig2_starts`, so a start
    is the same whether its point is run whole or one start at a time."""
    H = solve.model(config.N, config.xi, config.F_z)
    charts = ground.initial_charts(
        H, round(config.nu * config.N), FIG2_SEEDS, FIG2_FRACTIONS, np.random.default_rng(0)
    )
    trace_path = run.path / "trace.csv"
    trace = read_rows(trace_path) if trace_path.exists() else []

    def each(found):
        trace.append({"steps": int(found.steps), "energy": float(found.objective), "residual": float(found.residual)})
        write_rows(trace_path, trace)

    start = time.perf_counter()
    solution, exhausted = solve.solve_checkpointed(
        run, H, charts[config.seed, config.fraction], gtol=config.gtol, maxiter=config.maxiter, each=each
    )
    row = ground.summary(solution, solve.observables(H, solution.state))
    row |= {"stop": stop_reason(row["converged"], exhausted), "seconds": time.perf_counter() - start}
    print(f"{run.path.name}: {row}", flush=True)
    return row


def fig2_records() -> pd.DataFrame:
    """One row per start from the runs under FIG2_RUNS; of several caps for one start, the largest."""
    rows = pd.DataFrame(records(runs(FIG2_RUNS)))
    start = ["nu", "xi", "F_z", "seed", "fraction"]
    return rows.sort_values("maxiter").drop_duplicates(start, keep="last").sort_values(start)


def _branch(adjacency: float, contrast: float) -> str:
    """PS: an occupied block; pCDW: one empty half; otherwise a uniform (SC or CDW) state."""
    if adjacency > 0.75:
        return "PS"
    return "pCDW" if contrast > 0.3 else "uniform"


def merge_fig2() -> None:
    """Tables of the Fig. 2 scan from the stored runs.

    fig2_starts.csv: every start with its stop reason. fig2_points.csv: per grid point the number
    of starts, the lowest start (label, energy, residual, stop reason) and the lowest PS and
    non-PS energies among converged starts. fig2_boundaries.csv: per (filling, xi) the adjacent
    pair of complete grid points between which the label changes, with the interpolated crossing
    of the converged branch energies where both branches exist at both points.
    """
    rows = fig2_records()
    rows["branch"] = [_branch(a, c) for a, c in zip(rows["adjacency"], rows["contrast"])]
    start_columns = ["nu", "xi", "F_z", "seed", "fraction", "N", "maxiter", "energy", "gradient", "iterations",
                     "converged", "stop", "branch", "adjacency", "contrast", "cdw", "seconds"]
    write_rows(HERE / "fig2_starts.csv", rows[start_columns].to_dict("records"))

    points = []
    for (nu, xi, F_z), point in rows.groupby(["nu", "xi", "F_z"]):
        lowest = point.loc[point["energy"].idxmin()]
        converged = point[point["converged"]]
        ps = converged[converged["branch"] == "PS"]["energy"].min()
        other = converged[converged["branch"] != "PS"]
        points.append({
            "nu": nu, "xi": xi, "F_z": F_z, "N": FIG2_N, "starts": len(point),
            "complete": len(point) == FIG2_STARTS, "branch": lowest["branch"], "energy": lowest["energy"],
            "gradient": lowest["gradient"], "iterations": lowest["iterations"], "stop": lowest["stop"],
            "seed": lowest["seed"], "fraction": lowest["fraction"],
            "unconverged_starts": int((~point["converged"]).sum()),
            "energy_ps": ps, "energy_other": other["energy"].min(),
            "branch_other": other.loc[other["energy"].idxmin(), "branch"] if len(other) else "",
        })
    scan = pd.DataFrame(
        [(nu, xi, F_z) for nu in (0.5, 0.25) for xi in FIG2_XI for F_z in FIG2_FZ], columns=["nu", "xi", "F_z"]
    )
    points = scan.merge(pd.DataFrame(points), how="left", on=["nu", "xi", "F_z"])  # points without a start stay listed
    points = points.fillna({"N": FIG2_N, "starts": 0, "complete": False, "unconverged_starts": 0, "branch": "", "stop": ""})
    points = points.astype({"N": int, "starts": int, "complete": bool, "unconverged_starts": int})
    write_rows(HERE / "fig2_points.csv", points.to_dict("records"))

    boundaries = []
    grid = {F_z: k for k, F_z in enumerate(FIG2_FZ)}
    for (nu, xi), line in points[points["complete"]].groupby(["nu", "xi"]):
        line = line.sort_values("F_z").reset_index(drop=True)
        for lo, hi in zip(line.index[:-1], line.index[1:]):
            a, b = line.loc[lo], line.loc[hi]
            if a["branch"] == b["branch"] or grid[b["F_z"]] - grid[a["F_z"]] != 1:
                continue
            crossing = float("nan")
            if "PS" in (a["branch"], b["branch"]):
                gap = np.array([a["energy_ps"] - a["energy_other"], b["energy_ps"] - b["energy_other"]])
                if np.isfinite(gap).all():
                    sign = 1.0 if b["branch"] == "PS" else -1.0
                    crossing = first_downward_zero([a["F_z"], b["F_z"]], sign * gap)
            boundaries.append({
                "N": FIG2_N, "nu": nu, "xi": xi, "from": a["branch"], "to": b["branch"],
                "F_z_lo": a["F_z"], "F_z_hi": b["F_z"], "F_z_c": crossing,
                "converged": a["stop"] == "converged" and b["stop"] == "converged",
            })
    write_rows(HERE / "fig2_boundaries.csv", boundaries)
    done = points.groupby("nu")["complete"].agg(["sum", "size"])
    print(f"fig2 complete points per filling:\n{done}", flush=True)
    for name in ("fig2_starts.csv", "fig2_points.csv", "fig2_boundaries.csv"):
        print(f"wrote {HERE / name}", flush=True)


@jax.enable_x64()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s6-point", type=int, metavar="INDEX", help=f"0..{len(S6_POINTS) - 1}")
    parser.add_argument("--s6-merge", action="store_true")
    parser.add_argument("--fig2-shard", type=int, nargs=2, metavar=("INDEX", "COUNT"))
    parser.add_argument("--fig2-merge", action="store_true")
    args = parser.parse_args()
    if args.s6_point is not None:
        run_s6_point(args.s6_point)
    if args.s6_merge:
        merge_s6()
    if args.fig2_shard:
        sweep(fig2_starts(), solve_fig2_start, shard=tuple(args.fig2_shard), root=FIG2_RUNS)
    if args.fig2_merge:
        merge_fig2()


if __name__ == "__main__":
    main()
