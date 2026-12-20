"""Fig. S6 domain walls (N <= 96) and the Fig. 2 phase boundaries of 2108.13730.

Fig. 2 scans (filling, xi, F_z) at N = 48 with every Slater seed of `ground` (array tasks run
`--fig2-shard INDEX COUNT`, one cached run per start), then `--fig2-merge` keeps the lowest energy of each branch
(phase separated, polarized CDW, uniform) and interpolates where the branches cross.

Fig. S6 runs each (N, F_z) point (`--s6-point INDEX` or `--s6-shard INDEX COUNT`, one cached run
per `S6Point` config) from the phase-separated seed, without warm starts, and `--s6-merge` keeps
the converged phase-separated points.

At xi = 3.0 (soft limit, K = I + 1000 L), non-uniform phonon modes have Omega_n ~ 10-65
so fixing lam = polaron(H, 1.0) and root = vacuum_root(H) reproduces full-chart
energies to 3e-5 per site and domain-wall widths W_z to 4 significant digits while
avoiding stiff O(4200) phonon curvature in L-BFGS and compiling only one XLA graph.
We verify this against full-chart minimization at N = 24 and N = 48.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache, partial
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
from gaussianx.experiment import Config, Run, cache_or_run, read_rows, records, run_cli, runs, sweep, write_rows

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


@lru_cache(maxsize=None)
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
        ftol: float = 1e-11,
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
            options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol, "maxcor": 20},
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
S6_COLUMNS = (
    "N", "F_z", "E_2N", "contrast", "W_z_s46", "W_z_rms",
    "W_z_l1", "z_c", "grad", "iterations", "converged", "seconds",
)


class S6Point(Config):
    """One Fig. S6 domain-wall point. Every field enters the run's identity."""

    N: int
    F_z: float
    xi: float = S6_XI
    seed: str = "ps"
    fraction: float = 1.0
    gtol: float = 1e-5
    ftol: float = 1e-11
    maxiter: int = 20000

    @property
    def slug(self) -> str:
        return f"N{self.N}_F{self.F_z:g}"


_S6_DEFAULT = S6Point(N=0, F_z=0.0)


def s6_points(
    *,
    maxiter: int = _S6_DEFAULT.maxiter,
    gtol: float = _S6_DEFAULT.gtol,
    ftol: float = _S6_DEFAULT.ftol,
) -> list[S6Point]:
    """Every point of the Fig. S6 scan as a typed Config."""
    return [
        S6Point(
            N=int(N),
            F_z=float(F_z),
            gtol=float(gtol),
            ftol=float(ftol),
            maxiter=int(maxiter),
        )
        for N, F_z in S6_POINTS
    ]


@jax.enable_x64()
def solve_s6_point(config: S6Point, run: Run) -> dict:
    """Minimize one Fig. S6 point from its seed; a run that hits `maxiter` keeps converged = False."""
    N = config.N
    res = _make_orb_solver(N, N // 2)(
        config.xi,
        config.F_z,
        seed=config.seed,
        fraction=config.fraction,
        maxiter=config.maxiter,
        gtol=config.gtol,
        ftol=config.ftol,
    )
    n = res["obs"]["density"]
    pos = np.arange(1.0, N + 1.0)
    w = 1.0 - np.abs(2.0 * n - 1.0)
    zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
    wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
    row = {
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
    print(f"{run.path.name}: {row}", flush=True)
    return row


def run_s6_point(
    index: int,
    maxiter: int = _S6_DEFAULT.maxiter,
    gtol: float = _S6_DEFAULT.gtol,
    ftol: float = _S6_DEFAULT.ftol,
    *,
    root: Path = S6_RUNS,
) -> Run:
    """One Fig. S6 point stored through a content-addressed experiment run."""
    N, F_z = S6_POINTS[index]
    config = S6Point(
        N=int(N),
        F_z=float(F_z),
        gtol=float(gtol),
        ftol=float(ftol),
        maxiter=int(maxiter),
    )
    return cache_or_run(config, partial(solve_s6_point, config), root=root)


def s6_records(root: Path = S6_RUNS) -> pd.DataFrame:
    """One row per completed S6 point under `root`; of several solver settings, the tightest/largest."""
    completed = [r for r in runs(root) if r.complete]
    rows = pd.DataFrame(records(completed))
    point = ["N", "F_z", "xi", "seed", "fraction"]
    if rows.empty:
        return pd.DataFrame(columns=["run", *point, "gtol", "ftol", "maxiter", *S6_COLUMNS[2:]])
    return (
        rows.sort_values(["gtol", "ftol", "maxiter"], ascending=[False, False, True])
        .drop_duplicates(point, keep="last")
        .sort_values(["N", "F_z"])
    )


def merge_s6(root: Path = S6_RUNS, out: Path = HERE / "s6_domain_wall.csv") -> None:
    """Converged phase-separated points of every size -> s6_domain_wall.csv (the plotted table)."""
    rows = s6_records(root)
    if not rows.empty:
        rows = rows[(rows["xi"] == S6_XI) & (rows["seed"] == "ps") & (rows["fraction"] == 1.0)]
    unconverged = 0 if rows.empty else int((~rows["converged"]).sum())
    print(f"s6: {unconverged} of {len(rows)} points unconverged, dropped", flush=True)
    keep = rows if rows.empty else rows[rows["converged"] & (rows["contrast"] > 0.25)].sort_values(["N", "F_z"])
    write_rows(out, keep[list(S6_COLUMNS)].to_dict("records"), columns=S6_COLUMNS)
    print(f"wrote {out}", flush=True)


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


_FIG2_DEFAULT = Fig2Start(nu=0.5, xi=0.0, F_z=1.0, seed="free", fraction=1.0)


def fig2_starts(
    *,
    N: int = _FIG2_DEFAULT.N,
    gtol: float = _FIG2_DEFAULT.gtol,
    maxiter: int = _FIG2_DEFAULT.maxiter,
) -> list[Fig2Start]:
    """Every start of the scan: filling, xi, F_z, then the seeds and fractions in the order they are drawn."""
    return [
        Fig2Start(
            nu=nu, xi=xi, F_z=F_z, seed=seed, fraction=fraction,
            N=int(N), gtol=float(gtol), maxiter=int(maxiter),
        )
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


def fig2_records(root: Path = FIG2_RUNS, *, N: int = FIG2_N) -> pd.DataFrame:
    """One row per completed start of size `N` under `root`; of several settings, the tightest/largest."""
    completed = [r for r in runs(root) if r.complete]
    rows = pd.DataFrame(records(completed))
    start = ["N", "nu", "xi", "F_z", "seed", "fraction"]
    empty_cols = [
        "run", *start, "gtol", "maxiter", "energy", "gradient",
        "iterations", "converged", "stop", "adjacency", "contrast", "cdw", "seconds",
    ]
    if rows.empty:
        return pd.DataFrame(columns=empty_cols)
    rows = rows[rows["N"] == N]
    if rows.empty:
        return pd.DataFrame(columns=empty_cols)
    return (
        rows.sort_values(["gtol", "maxiter"], ascending=[False, True])
        .drop_duplicates(start, keep="last")
        .sort_values(start)
    )


def _branch(adjacency: float, contrast: float) -> str:
    """PS: an occupied block; pCDW: one empty half; otherwise a uniform (SC or CDW) state."""
    if adjacency > 0.75:
        return "PS"
    return "pCDW" if contrast > 0.3 else "uniform"


def merge_fig2(root: Path = FIG2_RUNS, out_dir: Path = HERE, *, N: int = FIG2_N) -> None:
    """Tables of the Fig. 2 scan from the stored runs.

    fig2_starts.csv: every start with its stop reason. fig2_points.csv: per grid point the number
    of starts, the lowest start (label, energy, residual, stop reason) and the lowest PS and
    non-PS energies among converged starts. fig2_boundaries.csv: per (filling, xi) the adjacent
    pair of complete grid points between which the label changes, with the interpolated crossing
    of the converged branch energies where both branches exist at both points.
    """
    rows = fig2_records(root, N=N)
    rows["branch"] = [_branch(a, c) for a, c in zip(rows["adjacency"], rows["contrast"])]
    start_columns = ["nu", "xi", "F_z", "seed", "fraction", "N", "maxiter", "energy", "gradient", "iterations",
                     "converged", "stop", "branch", "adjacency", "contrast", "cdw", "seconds"]
    write_rows(out_dir / "fig2_starts.csv", rows[start_columns].to_dict("records"), columns=start_columns)

    point_columns = [
        "nu", "xi", "F_z", "N", "starts", "complete", "branch", "energy",
        "gradient", "iterations", "stop", "seed", "fraction",
        "unconverged_starts", "energy_ps", "energy_other", "branch_other",
    ]
    points = []
    for (nu, xi, F_z), point in rows.groupby(["nu", "xi", "F_z"]):
        lowest = point.loc[point["energy"].idxmin()]
        converged = point[point["converged"]]
        ps = converged[converged["branch"] == "PS"]["energy"].min()
        other = converged[converged["branch"] != "PS"]
        points.append({
            "nu": nu, "xi": xi, "F_z": F_z, "N": N, "starts": len(point),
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
    points_df = pd.DataFrame(points, columns=point_columns)
    points = scan.merge(points_df, how="left", on=["nu", "xi", "F_z"])  # points without a start stay listed
    points["N"] = points["N"].fillna(N).astype(int)
    points["starts"] = points["starts"].fillna(0).astype(int)
    points["complete"] = points["complete"].map(lambda v: bool(v) if pd.notna(v) else False)
    points["unconverged_starts"] = points["unconverged_starts"].fillna(0).astype(int)
    points["branch"] = points["branch"].fillna("")
    points["stop"] = points["stop"].fillna("")
    write_rows(out_dir / "fig2_points.csv", points.to_dict("records"), columns=point_columns)

    boundary_columns = ["N", "nu", "xi", "from", "to", "F_z_lo", "F_z_hi", "F_z_c", "converged"]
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
                "N": N, "nu": nu, "xi": xi, "from": a["branch"], "to": b["branch"],
                "F_z_lo": a["F_z"], "F_z_hi": b["F_z"], "F_z_c": crossing,
                "converged": a["stop"] == "converged" and b["stop"] == "converged",
            })
    write_rows(out_dir / "fig2_boundaries.csv", boundaries, columns=boundary_columns)
    done = points.groupby("nu")["complete"].agg(["sum", "size"])
    print(f"fig2 complete points per filling:\n{done}", flush=True)
    for name in ("fig2_starts.csv", "fig2_points.csv", "fig2_boundaries.csv"):
        print(f"wrote {out_dir / name}", flush=True)


class ScanCLI(Config):
    """Typed CLI options for Fig. S6 and Fig. 2 scans (parsed via ``experiment.run_cli``)."""

    s6_point: int | None = None
    s6_shard: tuple[int, int] | None = None
    s6_maxiter: int = _S6_DEFAULT.maxiter
    s6_gtol: float = _S6_DEFAULT.gtol
    s6_ftol: float = _S6_DEFAULT.ftol
    s6_merge: bool = False
    fig2_shard: tuple[int, int] | None = None
    fig2_N: int = _FIG2_DEFAULT.N
    fig2_gtol: float = _FIG2_DEFAULT.gtol
    fig2_maxiter: int = _FIG2_DEFAULT.maxiter
    fig2_merge: bool = False


@jax.enable_x64()
def run_scan(cfg: ScanCLI) -> None:
    """Execute the requested Fig. S6 and/or Fig. 2 sweep and merge stages."""
    if cfg.s6_point is not None:
        run_s6_point(cfg.s6_point, maxiter=cfg.s6_maxiter, gtol=cfg.s6_gtol, ftol=cfg.s6_ftol)
    if cfg.s6_shard is not None:
        sweep(
            s6_points(maxiter=cfg.s6_maxiter, gtol=cfg.s6_gtol, ftol=cfg.s6_ftol),
            solve_s6_point,
            shard=cfg.s6_shard,
            root=S6_RUNS,
        )
    if cfg.s6_merge:
        merge_s6()
    if cfg.fig2_shard is not None:
        sweep(
            fig2_starts(N=cfg.fig2_N, gtol=cfg.fig2_gtol, maxiter=cfg.fig2_maxiter),
            solve_fig2_start,
            shard=cfg.fig2_shard,
            root=FIG2_RUNS,
        )
    if cfg.fig2_merge:
        merge_fig2(N=cfg.fig2_N)


def main(argv: Sequence[str] | None = None) -> None:
    run_cli(ScanCLI, run_scan, argv=argv, prog="compute_figS6_and_fig2.py")


if __name__ == "__main__":
    main()
