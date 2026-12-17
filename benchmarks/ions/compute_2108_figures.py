"""Compute standalone 1-to-1 ground-state datasets for Knörzer et al. (arXiv:2108.13730v2).

Generates cached `.npz` / `.csv` files consumed by ``benchmarks/ions/plot_2108_figures.py``:

- ``--s4`` -> ``s4_textures.npz``: the 4 quarter-filling (nu=1/4, N=48) ground states of
  Fig. S4 / Fig. 3 (Pi_{ji}, site density, and S(q) for panels S5(b,c)).
- ``--s5`` -> ``s5_structure.npz``: combines S5(b, c) from ``s4_textures.npz`` with
  S5(a) (nu=1/2, N=48, xi=-2.4, F_z=2.1).
- ``--s6`` -> ``s6_domain_wall.csv`` & ``s6_profile.npz``: Fig. S6 phase-separated
  domain-wall density profile (N=48) and domain-wall width W_z(F_z) across N in {48, 64, 96}
  at nu=1/2, xi=3.0 (warm-started downward from large F_z).
- ``--fig2`` -> ``fig2_phase_diagram.csv``: variational Slater phase diagram scan for
  nu=1/2 and nu=1/4 across xi in [-3, 3] and F_z in [1.0, 4.0].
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


def _fast_observables(H, state) -> dict[str, np.ndarray]:
    """Compute density, textures, phonons, and structure factor without eager pairing Pfaffians."""
    N = H.K.shape[-1]
    b, Gamma_f = state.reference.bosons, state.reference.fermions.Gamma_f
    lam = state.transformation.lam
    omega, M, _ = ions.modes(H.K)
    x, cdw, Pi = ions.textures(Gamma_f, lam, b.Delta_R[:N])
    coherent, fluctuation = ions.phonons(
        omega, M, Gamma_f, lam, b.Delta_R[:N], b.Gamma_b
    )
    q = jnp.linspace(0.0, 2.0 * jnp.pi, 2 * N + 1)
    return {
        "density": np.asarray(fermions.density_correlations(Gamma_f)[0]),
        "displacement": np.asarray(x),
        "cdw": float(cdw),
        "Pi": np.asarray(Pi),
        "n_coherent": float(coherent),
        "n_fluctuation": float(fluctuation),
        "q": np.asarray(q),
        "structure": np.asarray(ions.structure_factor(Gamma_f, q)),
    }


def _make_slater_solver(N: int, N_e: int):
    """Compile ONE JAX value_and_grad kernel reusable across all (xi, F_z) at fixed (N, N_e)."""
    H_dummy = solve.model(N, 0.0, jnp.asarray(1.0, dtype=jnp.float64))
    chart_dummy = {
        "orbitals": jnp.zeros((N, N_e), dtype=jnp.float64),
        "lam": jnp.zeros((N, N), dtype=jnp.float64),
        "root": jnp.eye(N, dtype=jnp.float64),
    }
    leaves, treedef = jax.tree.flatten(chart_dummy)
    shapes = [x.shape for x in leaves]
    sizes = [x.size for x in leaves]

    def pack(chart) -> np.ndarray:
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in jax.tree.leaves(chart)])

    def unpack(v: np.ndarray):
        out = []
        pos = 0
        for sh, sz in zip(shapes, sizes):
            out.append(jnp.asarray(v[pos : pos + sz].reshape(sh), dtype=jnp.float64))
            pos += sz
        return jax.tree.unflatten(treedef, out)

    vg = jax.jit(jax.value_and_grad(lambda c, H_: solve._objective(c, H_, None, 0.0, 0.0)))

    # Trigger single XLA compile once
    t0 = time.perf_counter()
    H0 = solve.model(N, 0.0, jnp.asarray(1.0, dtype=jnp.float64))
    rng0 = np.random.default_rng(0)
    c0 = {
        "orbitals": jnp.asarray(ground.orbitals(H0, N_e, "free", rng0), dtype=jnp.float64),
        "lam": solve.polaron(H0, 1.0),
        "root": solve.vacuum_root(H0),
    }
    v0, g0 = vg(c0, H0)
    jax.block_until_ready((v0, g0))
    print(f"[compile N={N}, N_e={N_e}] {time.perf_counter() - t0:.1f}s", flush=True)

    def run(
        xi: float,
        F_z: float,
        *,
        seed: str = "free",
        fraction: float = 1.0,
        x_init: np.ndarray | None = None,
        maxiter: int = 250,
        gtol: float = 1e-5,
        ftol: float = 1e-12,
        rng_seed: int = 0,
    ):
        H = solve.model(N, float(xi), jnp.asarray(float(F_z), dtype=jnp.float64))
        if x_init is None:
            rng = np.random.default_rng(rng_seed)
            orb = ground.orbitals(H, N_e, seed, rng)
            chart = {
                "orbitals": jnp.asarray(orb, dtype=jnp.float64),
                "lam": solve.polaron(H, fraction),
                "root": solve.vacuum_root(H),
            }
            x0 = pack(chart)
        else:
            x0 = np.asarray(x_init, dtype=np.float64).copy()

        def fg(v):
            val, gr = vg(unpack(v), H)
            g_flat = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in jax.tree.leaves(gr)])
            return float(val), g_flat

        t_s = time.perf_counter()
        res = minimize(
            fg,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol, "maxcor": 25},
        )
        dt = time.perf_counter() - t_s
        chart_opt = unpack(res.x)
        state = solve.state_of(H, chart_opt, None)
        obs = _fast_observables(H, state)
        return {
            "H": H,
            "x": res.x,
            "chart": chart_opt,
            "state": state,
            "obs": obs,
            "E_2N": float(res.fun) / (2 * N),
            "grad": float(np.max(np.abs(res.jac))),
            "nit": int(res.nit),
            "dt": dt,
        }

    return run


def compute_s4(maxiter: int = 350) -> None:
    """Compute the 4 quarter-filling states (N=48, N_e=12) for Fig. S4 / Fig. 3."""
    run = _make_slater_solver(48, 12)
    specs = [
        ("a", 2.1, 1.6, [("free", 1.0)]),
        ("b", -2.1, 0.6, [("free", 1.0)]),
        ("c", -2.1, 1.2, [("free", 0.5), ("cdw", 0.5)]),
        ("d", -2.1, 1.5, [("half", 0.5)]),
    ]
    out: dict[str, np.ndarray] = {}
    for lbl, xi, Fz, starts in specs:
        best = None
        for seed, frac in starts:
            res = run(xi, Fz, seed=seed, fraction=frac, maxiter=maxiter, gtol=1e-6, ftol=1e-13)
            print(
                f"S4({lbl}) ({Fz}, {xi}) [{seed}, f={frac}]: E/2N={res['E_2N']:.6f}, "
                f"nc={float(res['obs']['n_coherent']):.4f}, ns={float(res['obs']['n_fluctuation'])+0.5:.4f}, "
                f"|g|={res['grad']:.2e}, nit={res['nit']}, {res['dt']:.1f}s",
                flush=True,
            )
            if best is None or res["E_2N"] < best["E_2N"]:
                best = res
        out[f"Pi_{lbl}"] = np.asarray(best["obs"]["Pi"])
        out[f"dens_{lbl}"] = np.asarray(best["obs"]["density"])
        out[f"q_{lbl}"] = np.asarray(best["obs"]["q"])
        out[f"S_{lbl}"] = np.asarray(best["obs"]["structure"])
        out[f"E_{lbl}"] = np.asarray(best["E_2N"])
        out[f"nc_{lbl}"] = np.asarray(float(best["obs"]["n_coherent"]))
        out[f"ns_{lbl}"] = np.asarray(float(best["obs"]["n_fluctuation"]) + 0.5)
    np.savez(HERE / "s4_textures.npz", **out)
    print(f"Saved {HERE / 's4_textures.npz'}", flush=True)


def compute_s5_and_s6_n48(maxiter_s5: int = 350, maxiter_s6: int = 160) -> tuple[list[dict], dict]:
    """Compute S5(a) and Fig. S6 at N=48, N_e=24 using ONE compiled kernel."""
    run = _make_slater_solver(48, 24)

    # S5(a): nu=1/2, xi=-2.4, F_z=2.1
    res_a = run(-2.4, 2.1, seed="cdw", fraction=0.5, maxiter=maxiter_s5, gtol=1e-6, ftol=1e-13)
    print(
        f"S5(a) (2.1, -2.4): E/2N={res_a['E_2N']:.6f}, cdw={float(res_a['obs']['cdw']):.4f}, "
        f"nc={float(res_a['obs']['n_coherent']):.4f}, |g|={res_a['grad']:.2e}, nit={res_a['nit']}, {res_a['dt']:.1f}s",
        flush=True,
    )
    s4 = np.load(HERE / "s4_textures.npz")
    np.savez(
        HERE / "s5_structure.npz",
        q_a=np.asarray(res_a["obs"]["q"]),
        S_a=np.asarray(res_a["obs"]["structure"]),
        dens_a=np.asarray(res_a["obs"]["density"]),
        q_b=s4["q_b"],
        S_b=s4["S_b"],
        q_c=s4["q_c"],
        S_c=s4["S_c"],
    )
    print(f"Saved {HERE / 's5_structure.npz'}", flush=True)

    # Fig. S6 (N=48, nu=1/2, xi=3.0): sweep F_z downward from 10.0 to 4.5 (warm-started!)
    Fz_list = [10.0, 9.0, 8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.75, 4.5]
    rows: list[dict] = []
    profile_data: dict[str, np.ndarray] = {}
    x_warm = None
    pos = np.arange(1.0, 49.0)
    for Fz in Fz_list:
        res = run(
            3.0,
            Fz,
            seed="ps",
            fraction=1.0,
            x_init=x_warm,
            maxiter=maxiter_s6,
            gtol=1e-5,
            ftol=1e-12,
        )
        n = np.asarray(res["obs"]["density"])
        # Check if still phase separated (half-chain contrast > 0.3)
        contrast = abs(float(n[:24].mean() - n[24:].mean()))
        w = 1.0 - np.abs(2.0 * n - 1.0)
        zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
        wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
        wz_rms = float(np.sqrt(max(wz_s46, 0.0)))
        wz_l1 = float(np.sum(w))
        print(
            f"S6 N=48 F_z={Fz:4.2f}: E/2N={res['E_2N']:+.6f}, contrast={contrast:.3f}, "
            f"W_s46={wz_s46:.3f}, sqrt={wz_rms:.3f}, W_l1={wz_l1:.3f}, zc={zc:.2f}, "
            f"|g|={res['grad']:.2e}, nit={res['nit']}, {res['dt']:.1f}s",
            flush=True,
        )
        if contrast > 0.3:
            x_warm = res["x"]
            rows.append(
                {
                    "N": 48,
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
            if abs(Fz - 5.0) < 1e-9:
                profile_data = {
                    "density_profile": n,
                    "F_z_profile": np.asarray(Fz),
                    "W_z_s46_profile": np.asarray(wz_s46),
                    "W_z_l1_profile": np.asarray(wz_l1),
                }
    if profile_data:
        np.savez(HERE / "s6_profile.npz", **profile_data)
    return rows, profile_data


def compute_s6_size(N: int, Fz_list: list[float], maxiter: int = 120) -> list[dict]:
    """Compute Fig. S6 domain-wall width sweep at system size N (nu=1/2, xi=3.0)."""
    run = _make_slater_solver(N, N // 2)
    rows: list[dict] = []
    x_warm = None
    pos = np.arange(1.0, N + 1.0)
    for Fz in Fz_list:
        res = run(
            3.0,
            Fz,
            seed="ps",
            fraction=1.0,
            x_init=x_warm,
            maxiter=maxiter,
            gtol=1e-4,
            ftol=1e-11,
        )
        n = np.asarray(res["obs"]["density"])
        contrast = abs(float(n[: N // 2].mean() - n[N // 2 :].mean()))
        w = 1.0 - np.abs(2.0 * n - 1.0)
        zc = float(np.sum(pos * w) / max(np.sum(w), 1e-12))
        wz_s46 = float(ions.domain_wall(jnp.asarray(n), jnp.asarray(pos), zc))
        wz_rms = float(np.sqrt(max(wz_s46, 0.0)))
        wz_l1 = float(np.sum(w))
        print(
            f"S6 N={N} F_z={Fz:4.2f}: E/2N={res['E_2N']:+.6f}, contrast={contrast:.3f}, "
            f"W_s46={wz_s46:.3f}, sqrt={wz_rms:.3f}, W_l1={wz_l1:.3f}, zc={zc:.2f}, "
            f"|g|={res['grad']:.2e}, nit={res['nit']}, {res['dt']:.1f}s",
            flush=True,
        )
        if contrast > 0.3:
            x_warm = res["x"]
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
    return rows


def compute_fig2_phase_diagram(N: int = 32, maxiter: int = 120) -> None:
    """Compute variational Slater phase diagram across (F_z, xi) for nu=1/2 and nu=1/4.

    At N=32, value_and_grad is ~4x faster than N=48 while reproducing all four phases
    (SC, CDW, pCDW, PS) and the re-entrant phase-separation boundary; existing N=48
    exact boundary points from sizes.csv / families.csv are overlaid in plot_1to1.py.
    """
    xis = [-3.0, -2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.4]
    Fzs = [1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 3.6]
    rows: list[dict] = []

    for nu, N_e, seed_set in [
        (0.5, N // 2, [("free", 1.0), ("cdw", 0.5), ("ps", 1.0)]),
        (0.25, N // 4, [("free", 1.0), ("cdw", 0.5), ("half", 0.5), ("ps", 1.0)]),
    ]:
        run = _make_slater_solver(N, N_e)
        for xi in xis:
            # Track branch energies across Fz to locate crossings
            for Fz in Fzs:
                branch_E = {}
                best = None
                best_seed = ""
                for seed, frac in seed_set:
                    res = run(xi, Fz, seed=seed, fraction=frac, maxiter=maxiter, gtol=1e-4, ftol=1e-10)
                    branch_E[seed] = res["E_2N"]
                    if best is None or res["E_2N"] < best["E_2N"]:
                        best = res
                        best_seed = seed
                n = np.asarray(best["obs"]["density"])
                cdw_amp = abs(float(best["obs"]["cdw"]))
                # Classify phase from density profile:
                # PS: contiguous block of 1s (contrast between halves > 0.35 and low stagger inside)
                half_contrast = abs(float(n[: N // 2].mean() - n[N // 2 :].mean()))
                max_dens = float(np.max(n))
                min_dens = float(np.min(n))
                q = np.asarray(best["obs"]["q"])
                S = np.asarray(best["obs"]["structure"]) / 4.0
                S_pi = float(S[np.argmin(np.abs(q - np.pi))])
                S_pi2 = float(S[np.argmin(np.abs(q - 0.5 * np.pi))])
                if half_contrast > 0.20:
                    # Distinguish PS (uniform block, low stagger) vs pCDW (polarized staggered, high stagger)
                    if nu == 0.25 and cdw_amp > 0.10:
                        phase = "pCDW"
                    else:
                        phase = "PS"
                elif (nu == 0.5 and cdw_amp > 0.15) or (nu == 0.25 and S_pi2 > 0.6 and xi < -0.5):
                    phase = "CDW"
                else:
                    phase = "SC" if xi > -1.0 else "CDW"
                print(
                    f"Fig2 nu={nu} xi={xi:+.1f} Fz={Fz:.1f}: phase={phase:4s} (seed={best_seed:4s}, "
                    f"E/2N={best['E_2N']:+.4f}, contrast={half_contrast:.2f}, cdw={cdw_amp:.2f}, Spi2={S_pi2:.2f})",
                    flush=True,
                )
                rows.append(
                    {
                        "N": N,
                        "nu": nu,
                        "xi": xi,
                        "F_z": Fz,
                        "phase": phase,
                        "seed": best_seed,
                        "E_2N": best["E_2N"],
                        "contrast": half_contrast,
                        "cdw": cdw_amp,
                        "S_pi": S_pi,
                        "S_pi2": S_pi2,
                        "boundary_ps_Fz": np.nan,
                        "boundary_pcdw_Fz": np.nan,
                    }
                )

    with (HERE / "fig2_phase_diagram.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {HERE / 'fig2_phase_diagram.csv'}", flush=True)


def _save_s6_csv(rows: list[dict]) -> None:
    if not rows:
        return
    with (HERE / "s6_domain_wall.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {HERE / 's6_domain_wall.csv'} ({len(rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s4", action="store_true")
    parser.add_argument("--s5s6", action="store_true")
    parser.add_argument("--s6-large", action="store_true")
    parser.add_argument("--fig2", action="store_true")
    parser.add_argument("--fig2-N", type=int, default=32)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    if args.s4:
        compute_s4()
    if args.s5s6:
        rows_48, _ = compute_s5_and_s6_n48()
        _save_s6_csv(rows_48)
    if args.s6_large:
        existing = []
        csv_p = HERE / "s6_domain_wall.csv"
        if csv_p.exists():
            with csv_p.open(newline="") as f:
                existing = [r for r in csv.DictReader(f) if int(r["N"]) == 48]
        rows_64 = compute_s6_size(64, [10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0], maxiter=100)
        _save_s6_csv(existing + rows_64)
        rows_96 = compute_s6_size(96, [10.0, 8.0, 6.0, 5.0, 4.0, 3.5], maxiter=80)
        _save_s6_csv(existing + rows_64 + rows_96)
    if args.fig2:
        compute_fig2_phase_diagram(N=args.fig2_N)


if __name__ == "__main__":
    main()
