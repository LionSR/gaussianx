"""Fig. S6 domain walls (N <= 96) and the Fig. 2 phase boundaries of 2108.13730.

Fig. 2 scans (filling, xi, F_z) at N = 48 with every Slater seed of `ground` (array tasks run
`--fig2-block BLOCK BLOCKS`), then `--fig2-merge` keeps the lowest energy of each branch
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
from gaussianx.experiment import write_rows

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
FIG2_RUNS = HERE / "runs" / "fig2"


def fig2_points() -> list[tuple[float, float, float]]:
    """(filling, xi, F_z) of the Fig. 2 scan, filling-major so that a block mostly shares one shape."""
    return [(nu, xi, F_z) for nu in (0.5, 0.25) for xi in FIG2_XI for F_z in FIG2_FZ]


def run_fig2_block(block: int, blocks: int) -> None:
    """Minimize all Slater seeds at one contiguous block of the scan, skipping points already written."""
    points = fig2_points()
    size = -(-len(points) // blocks)
    for nu, xi, F_z in points[block * size : (block + 1) * size]:
        N_e = round(nu * FIG2_N)
        name = ground.tag(FIG2_N, N_e, xi, F_z, solve.HOPPING, solve.COEFFICIENT)
        path = FIG2_RUNS / f"{name}.csv"
        if path.exists() and len(pd.read_csv(path)) == FIG2_STARTS:
            continue
        ground.main(
            FIG2_N, N_e, xi, F_z, FIG2_RUNS, seeds=FIG2_SEEDS, fractions=FIG2_FRACTIONS, gtol=1e-6, maxiter=10000, states=False
        )
        print(f"wrote {path}", flush=True)


def _branch(adjacency: float, contrast: float) -> str:
    """PS: an occupied block; pCDW: one empty half; otherwise a uniform (SC or CDW) state."""
    if adjacency > 0.75:
        return "PS"
    return "pCDW" if contrast > 0.3 else "uniform"


def _crossing(F_z: np.ndarray, gap: np.ndarray) -> float:
    """Coupling where `gap` first turns from positive to negative, linearly interpolated."""
    k = np.flatnonzero((gap[:-1] >= 0.0) & (gap[1:] < 0.0))
    if not k.size:
        return float("nan")
    k = k[0]
    return float(F_z[k] + gap[k] * (F_z[k + 1] - F_z[k]) / (gap[k] - gap[k + 1]))


def merge_fig2() -> None:
    """Lowest energy per branch at every point (fig2_branches.csv) and the boundaries between them."""
    rows = pd.concat([pd.read_csv(path) for path in sorted(FIG2_RUNS.glob("*.csv"))])
    # A start that stopped at the iteration cap is not a stationary point and never enters a branch.
    print(f"fig2: {int((~rows['converged']).sum())} of {len(rows)} starts unconverged, dropped", flush=True)
    rows = rows[rows["converged"]].copy()
    rows["nu"] = rows["N_e"] / rows["N"]
    rows["branch"] = [_branch(a, c) for a, c in zip(rows["adjacency"], rows["contrast"])]
    keys = ["nu", "xi", "F_z", "branch"]
    best = rows.loc[rows.groupby(keys)["energy"].idxmin()].sort_values(keys)
    columns = [*keys, "N", "energy", "gradient", "converged", "seed", "fraction", "adjacency", "contrast", "cdw"]
    write_rows(HERE / "fig2_branches.csv", best[columns].to_dict("records"))

    boundaries = []
    for (nu, xi), point in best.groupby(["nu", "xi"]):
        E = point.pivot(index="F_z", columns="branch", values="energy")
        others = E.drop(columns="PS", errors="ignore").min(axis=1)
        if "PS" in E:
            both = E["PS"].notna() & others.notna()
            F_c = _crossing(E.index[both].to_numpy(), (E["PS"] - others)[both].to_numpy())
            boundaries.append({"N": FIG2_N, "nu": nu, "boundary": "PS", "xi": xi, "F_z_c": F_c})
        if nu == 0.25 and {"pCDW", "uniform"} <= set(E):
            both = E["pCDW"].notna() & E["uniform"].notna()
            gap = (E["pCDW"] - E["uniform"])[both]
            F_c = _crossing(gap.index.to_numpy(), gap.to_numpy())
            boundaries.append({"N": FIG2_N, "nu": nu, "boundary": "pCDW", "xi": xi, "F_z_c": F_c})
    write_rows(HERE / "fig2_boundaries.csv", boundaries)
    print(f"wrote {HERE / 'fig2_branches.csv'} and {HERE / 'fig2_boundaries.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s6-point", type=int, metavar="INDEX", help=f"0..{len(S6_POINTS) - 1}")
    parser.add_argument("--s6-merge", action="store_true")
    parser.add_argument("--fig2-block", type=int, nargs=2, metavar=("BLOCK", "BLOCKS"))
    parser.add_argument("--fig2-merge", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.s6_point is not None:
        run_s6_point(args.s6_point)
    if args.s6_merge:
        merge_s6()
    if args.fig2_block:
        run_fig2_block(*args.fig2_block)
    if args.fig2_merge:
        merge_fig2()


if __name__ == "__main__":
    main()
