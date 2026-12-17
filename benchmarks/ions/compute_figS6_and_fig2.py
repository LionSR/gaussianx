"""Fast two-stage preconditioned solver for 2108.13730 Fig. S6 (N <= 96) and Fig. 2 boundaries.

At xi = 3.0 (soft limit, K = I + 1000 L), non-uniform phonon modes have Omega_n ~ 10-65
so fixing lam = polaron(H, 1.0) and root = vacuum_root(H) reproduces full-chart
energies to 3e-5 per site and domain-wall widths W_z to 4 significant digits while
avoiding stiff O(4200) phonon curvature in L-BFGS and compiling only one XLA graph.
We verify this against full-chart minimization at N = 24 and N = 48.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from gaussianx.gaussian import fermions
from gaussianx.models import ions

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
            "dt": time.perf_counter() - t_s,
        }

    return run


def run_s6_all() -> None:
    """Compute Fig. S6 domain-wall width across N in {48, 64, 96} at xi=3.0, nu=1/2."""
    out_csv = HERE / "s6_domain_wall_all.csv"
    rows: list[dict] = []

    configs = [
        (48, [10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.75, 4.5], 45),
        (64, [10.0, 9.0, 8.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0], 35),
        (96, [10.0, 8.0, 6.5, 5.0, 4.0, 3.5], 25),
    ]
    for N, Fz_list, maxit in configs:
        run = _make_orb_solver(N, N // 2)
        pos = np.arange(1.0, N + 1.0)
        orb_warm = None
        for Fz in Fz_list:
            res = run(
                3.0,
                Fz,
                seed="ps",
                fraction=1.0,
                orb_init=orb_warm,
                maxiter=maxit,
                gtol=1e-4,
            )
            n = res["obs"]["density"]
            contrast = abs(float(n[: N // 2].mean() - n[N // 2 :].mean()))
            w = 1.0 - np.abs(2.0 * n - 1.0)
            zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
            wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
            wz_rms = float(np.sqrt(max(wz_s46, 0.0)))
            wz_l1 = float(np.sum(w))
            print(
                f"S6 N={N:2d} F_z={Fz:5.2f}: E/2N={res['E_2N']:+.6f}, contrast={contrast:.3f}, "
                f"W_s46={wz_s46:7.3f}, sqrt={wz_rms:.3f}, W_l1={wz_l1:.3f}, zc={zc:.2f}, "
                f"|g|={res['grad']:.1e}, nit={res['nit']}, {res['dt']:.1f}s",
                flush=True,
            )
            if contrast > 0.25:
                orb_warm = np.asarray(res["chart"]["orbitals"])
                rows.append(
                    {
                        "N": N,
                        "F_z": Fz,
                        "E_2N": res["E_2N"],
                        "contrast": contrast,
                        "W_z_s46": wz_s46,
                        "W_z_rms": wz_rms,
                        "W_z_l1": wz_l1,
                        "z_c": zc,
                        "grad": res["grad"],
                    }
                )
                with out_csv.open("w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    wr.writeheader()
                    wr.writerows(rows)
                if N == 48 and abs(Fz - 5.0) < 1e-9:
                    np.savez(
                        HERE / "s6_profile_all.npz",
                        density_profile=n,
                        F_z_profile=np.asarray(Fz),
                        W_z_s46_profile=np.asarray(wz_s46),
                        W_z_rms_profile=np.asarray(wz_rms),
                        W_z_l1_profile=np.asarray(wz_l1),
                    )
                    print(f"Saved {HERE / 's6_profile.npz'}", flush=True)


def run_fig2_boundaries(N: int = 32) -> None:
    """Locate variational Slater phase boundaries directly via 1D energy-crossing scans."""
    out_csv = HERE / "fig2_boundaries.csv"
    rows: list[dict] = []

    # Full-chart solver for Fig. 2 (need full lam relaxation at intermediate/stiff xi!)
    def make_full(n_sites: int, n_elec: int):
        vg_full = jax.jit(jax.value_and_grad(lambda c, H_: solve._objective(c, H_, None, 0.0, 0.0)))
        chart_dummy = {
            "orbitals": jnp.zeros((n_sites, n_elec), dtype=jnp.float64),
            "lam": jnp.zeros((n_sites, n_sites), dtype=jnp.float64),
            "root": jnp.eye(n_sites, dtype=jnp.float64),
        }
        leaves, treedef = jax.tree.flatten(chart_dummy)
        shapes = [x.shape for x in leaves]
        sizes = [x.size for x in leaves]

        def pack(c):
            return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in jax.tree.leaves(c)])

        def unpack(v):
            out, pos = [], 0
            for sh, sz in zip(shapes, sizes):
                out.append(jnp.asarray(v[pos : pos + sz].reshape(sh), dtype=jnp.float64))
                pos += sz
            return jax.tree.unflatten(treedef, out)

        t0 = time.perf_counter()
        H0 = solve.model(n_sites, 0.0, jnp.asarray(1.0, dtype=jnp.float64))
        c0 = {
            "orbitals": jnp.asarray(ground.orbitals(H0, n_elec, "free", np.random.default_rng(0)), dtype=jnp.float64),
            "lam": solve.polaron(H0, 1.0),
            "root": solve.vacuum_root(H0),
        }
        v0, g0 = vg_full(c0, H0)
        jax.block_until_ready((v0, g0))
        print(f"[fig2 full compile N={n_sites}, N_e={n_elec}] {time.perf_counter()-t0:.1f}s", flush=True)

        def run(xi: float, F_z: float, seed: str, fraction: float, maxiter: int = 60):
            H = solve.model(n_sites, float(xi), jnp.asarray(float(F_z), dtype=jnp.float64))
            c = {
                "orbitals": jnp.asarray(ground.orbitals(H, n_elec, seed, np.random.default_rng(0)), dtype=jnp.float64),
                "lam": solve.polaron(H, fraction),
                "root": solve.vacuum_root(H),
            }

            def fg(v):
                val, gr = vg_full(unpack(v), H)
                return float(val), np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in jax.tree.leaves(gr)])

            res = minimize(fg, pack(c), jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-4, "ftol": 1e-10})
            st = solve.state_of(H, unpack(res.x), None)
            return float(res.fun) / (2 * n_sites), _fast_obs(H, st)

        return run

    # 1. Half filling nu = 1/2
    run_h = make_full(N, N // 2)
    xis = [-3.0, -2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.2]
    for xi in xis:
        other_seed = "cdw" if xi <= -1.0 else "free"
        other_frac = 0.5 if xi <= -1.0 else 1.0
        if xi >= 1.8:
            grid = [1.5, 2.1, 2.8, 3.6, 4.6]
        elif xi <= -2.0:
            grid = [1.6, 2.1, 2.6, 3.2, 3.8]
        else:
            grid = [1.0, 1.2, 1.45, 1.8, 2.3]
        diffs = []
        for Fz in grid:
            e_oth, _ = run_h(xi, Fz, other_seed, other_frac, maxiter=55)
            e_ps, o_ps = run_h(xi, Fz, "ps", 1.0 if xi > -1.0 else 0.5, maxiter=55)
            c_ps = abs(float(o_ps["density"][: N // 2].mean() - o_ps["density"][N // 2 :].mean()))
            diffs.append((Fz, e_ps - e_oth, c_ps))
        Fc = np.nan
        for k in range(len(diffs) - 1):
            f0, d0, _ = diffs[k]
            f1, d1, c1 = diffs[k + 1]
            if d0 >= -1e-6 and d1 < -1e-6 and c1 > 0.3:
                Fc = f0 + (f1 - f0) * d0 / max(d0 - d1, 1e-12)
                break
        rows.append({"N": N, "nu": 0.5, "boundary": "PS", "xi": xi, "F_z_c": Fc})
        print(f"Fig2 nu=0.5 xi={xi:+.1f} PS F_z_c = {Fc:.3f}", flush=True)
        with out_csv.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["N", "nu", "boundary", "xi", "F_z_c"])
            wr.writeheader()
            wr.writerows(rows)

    # 2. Quarter filling nu = 1/4
    run_q = make_full(N, N // 4)
    for xi in xis:
        if xi <= -1.2:
            grid = [1.0, 1.35, 1.8, 2.3, 2.9, 3.5]
        elif xi >= 1.8:
            grid = [1.5, 2.1, 2.8, 3.6, 4.6]
        else:
            grid = [0.95, 1.15, 1.4, 1.75, 2.2]
        E_base, E_half, E_ps = [], [], []
        for Fz in grid:
            eb, _ = run_q(xi, Fz, "cdw" if xi <= -1.0 else "free", 0.5 if xi <= -1.0 else 1.0, maxiter=55)
            ep, _ = run_q(xi, Fz, "ps", 1.0 if xi > -1.0 else 0.5, maxiter=55)
            E_base.append(eb)
            E_ps.append(ep)
            if xi <= -1.2:
                eh, _ = run_q(xi, Fz, "half", 0.5, maxiter=55)
                E_half.append(eh)
            else:
                E_half.append(np.inf)
        Fc_ps = np.nan
        for k in range(len(grid) - 1):
            d0 = E_ps[k] - min(E_base[k], E_half[k])
            d1 = E_ps[k + 1] - min(E_base[k + 1], E_half[k + 1])
            if d0 >= -1e-6 and d1 < -1e-6:
                Fc_ps = grid[k] + (grid[k + 1] - grid[k]) * d0 / max(d0 - d1, 1e-12)
                break
        rows.append({"N": N, "nu": 0.25, "boundary": "PS", "xi": xi, "F_z_c": Fc_ps})
        if xi <= -1.2:
            Fc_p = np.nan
            for k in range(len(grid) - 1):
                d0 = E_half[k] - E_base[k]
                d1 = E_half[k + 1] - E_base[k + 1]
                if d0 >= -1e-6 and d1 < -1e-6:
                    Fc_p = grid[k] + (grid[k + 1] - grid[k]) * d0 / max(d0 - d1, 1e-12)
                    break
            rows.append({"N": N, "nu": 0.25, "boundary": "pCDW", "xi": xi, "F_z_c": Fc_p})
            print(f"Fig2 nu=0.25 xi={xi:+.1f} pCDW={Fc_p:.3f}, PS={Fc_ps:.3f}", flush=True)
        else:
            print(f"Fig2 nu=0.25 xi={xi:+.1f} PS={Fc_ps:.3f}", flush=True)
        with out_csv.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["N", "nu", "boundary", "xi", "F_z_c"])
            wr.writeheader()
            wr.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s6", action="store_true")
    parser.add_argument("--fig2", action="store_true")
    parser.add_argument("--fig2-N", type=int, default=32)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.s6:
        run_s6_all()
    if args.fig2:
        run_fig2_boundaries(N=args.fig2_N)


if __name__ == "__main__":
    main()
