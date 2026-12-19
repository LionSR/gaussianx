"""Reproduce Kraus, Lewenstein & Cirac (arXiv:1305.4577, PRA 88, 022335, 2013): FSBS_4 on 2D repulsive Hubbard.

Strict 1-to-1 reproduction of Table I and Fig. 2(a-c) (excluding schematics Figs. 1 & 3):
  1. Exact H_4 control test (Eq. 12): verifies exact ground-state recovery in both
     the Gaussian U=0 and non-Gaussian quartet t=0 limits.
  2. Exact 2x2 Fock ED vs gHFT vs FSBS_4 check at (U, mu) = (6, -1.5).
  3. Full 10x10 PBC doped repulsive 2D Fermi-Hubbard Table I (saved to `1305_4577_table1.csv`)
     and standalone 3-panel Fig. 2(a-c) (`repro_1305_fig2.pdf` / `repro_1305_fig2.webp`)
     matching `deFinetti_numerics.pdf`'s exact layout without jamming Table I into Fig. 2.

Usage:
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py              # compute missing & plot Fig. 2
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py --force      # recompute all 3 Table I pts
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py --plot-only  # instant re-plot from cache
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import fock, plotting
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable import pairing_witness
from gaussianx.solvers import SolveResult
from gaussianx.vqs import FermionGaussian, QuartetGaussian
from gaussianx.experiment import write_rows

OUT_DIR = Path(__file__).resolve().parent
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
SHAPE = (10, 10)
CORR_CACHE = OUT_DIR / "1305_4577_corr6.npz"
TABLE1_CSV = OUT_DIR / "1305_4577_table1.csv"

# Published Table I targets of arXiv:1305.4577 (10x10 PBC repulsive Hubbard)
TABLE1_REF = [
    (3.0, -0.5, 74, -152.4284, -155.0148, 1.2),
    (5.0, -1.0, 80, -166.9931, -172.1345, 1.3),
    (6.0, -1.5, 98, -206.8040, -209.3691, 1.1),
]


def verify_h4_limits() -> tuple[float, float]:
    """Verify exact recovery of the H_4 control model (Eq. 12) in U=0 and t=0 limits."""
    m = 2
    M = 4 * m
    U_val = 2.5
    q_t0 = QuartetGaussian(
        O=jnp.eye(2 * M, dtype=jnp.float64),
        beta=jnp.full((m,), -0.25 * jnp.pi, dtype=jnp.float64),
    )
    e_t0 = float(q_t0.expect_quartic_h4(jnp.zeros((M, M), dtype=jnp.float64), U_val))
    err_t0 = abs(e_t0 - (-abs(U_val) * m))

    rng = np.random.default_rng(11)
    A = rng.normal(size=(M, M))
    h_hop = jnp.asarray(0.5 * (A + A.T), dtype=jnp.float64)
    evals, evecs = jnp.linalg.eigh(h_hop)
    occ = (evals < 0.0).astype(jnp.float64)
    e_exact_u0 = float(jnp.sum(evals * occ))
    C = (evecs * occ[None, :]) @ evecs.T
    q_u0 = QuartetGaussian.from_gaussian(FermionGaussian.from_density(C))
    e_u0 = float(q_u0.expect_quartic_h4(h_hop, 0.0))
    err_u0 = abs(e_u0 - e_exact_u0)
    print(f"[1305.4577 H_4 control] t=0 err={err_t0:.2e} (E={e_t0:.6f}), U=0 err={err_u0:.2e} (E={e_u0:.6f})")
    return err_t0, err_u0


def verify_2x2_exact() -> dict[str, float]:
    """Cross-check 2x2 PBC repulsive Hubbard: exact Fock ED vs gHFT vs FSBS_4."""
    H22, _ = kh.kraus_hubbard_hamiltonian((2, 2), u=6.0, mu=-1.5, pbc=True, shifted_interaction=False)
    e_ed = float(fock.ground_state(fock.compile_operator(H22, fock.FermionFock(8)))[0])

    sol_g = kh.solve_ghft_ground_state(H22, (2, 2), u=6.0, tol=1e-11, max_steps=600)
    q0 = QuartetGaussian.dimer_tiling((2, 2), n_occ_dimers=2, beta=-0.35, bog_scale=0.15)
    sol_q = kh.optimize_quartet_hubbard(H22, q0, tol=1e-10, max_steps=400)
    M_g = float(pairing_witness(sol_g.value, key=jax.random.PRNGKey(0)).M_value)
    M_q = float(pairing_witness(sol_q.value, key=jax.random.PRNGKey(0)).M_value)
    print(
        f"[1305.4577 2x2 ED check] E_ED={e_ed:.6f} <= E_FSBS4={float(sol_q.objective):.6f} "
        f"< E_gHFT={float(sol_g.objective):.6f}; M(gHFT)={M_g:.4f}, M(FSBS4)={M_q:.4f}"
    )
    return {
        "E_ed": e_ed,
        "E_ghft": float(sol_g.objective),
        "E_fsbs4": float(sol_q.objective),
        "M_ghft": M_g,
        "M_fsbs4": M_q,
        "converged_ghft": bool(sol_g.converged),
        "converged_fsbs4": bool(sol_q.converged),
    }


def _best_pairing_witness(state: QuartetGaussian | FermionGaussian, seeds: tuple[int, ...] = (0, 1)) -> float:
    best = 0.0
    for s in seeds:
        res = pairing_witness(
            state,
            key=None if s == 0 else jax.random.PRNGKey(s),
            tol=1e-7,
            max_steps=220,
        )
        best = max(best, float(res.M_value))
    return best


def _lowest_ghft(H, U: float, seed: FermionGaussian, *, normal_only: bool, n_displaced: int = 3) -> SolveResult:
    """Lowest gHFT minimum from `seed` and seeded 1e-6 displacements of it.

    The seeds are exactly S^z symmetric, and the doped points have several local minima.
    """
    seeds = [seed, *(seed.perturb(jax.random.PRNGKey(k), 1e-6) for k in range(n_displaced))]
    sols = [
        kh.solve_ghft_ground_state(H, SHAPE, u=U, init=s, normal_only=normal_only, tol=1e-10, max_steps=600)
        for s in seeds
    ]
    return min(sols, key=lambda sol: float(sol.objective))


def compute_corr6_only() -> dict[str, np.ndarray]:
    """Compute and cache the (U, mu) = (6, -1.5), N=98 FSBS_4 correlation functions for Fig. 2."""
    t0 = time.perf_counter()
    U, mu, ref_N = 6.0, -1.5, 98
    H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=U, mu=mu, pbc=True, shifted_interaction=False)
    beta_init = float(-0.5 * np.arctan(U / 4.0))
    q_fixed = QuartetGaussian.dimer_tiling(
        SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05, bog_scale=0.0
    )
    sol_q_fixed = kh.optimize_quartet_hubbard(
        H, q_fixed, tol=1e-7, max_steps=2200
    )
    C_y, A_y, S_k = sol_q_fixed.value.spin_correlations_from_origin(SHAPE, origin=0)
    corr_6 = {
        "C_y": np.asarray(C_y),
        "A_y": np.asarray(A_y),
        "S_k": np.asarray(S_k),
        "E_FSBS4_doped": np.asarray(float(sol_q_fixed.objective)),
        "converged": np.asarray(bool(sol_q_fixed.converged)),
    }
    np.savez_compressed(CORR_CACHE, **corr_6)
    print(
        f"[1305.4577 Fig. 2 corr6] Done in {time.perf_counter()-t0:.1f}s: "
        f"E={float(sol_q_fixed.objective):.4f}, C(0,0)={float(C_y[0,0]):.4f}, S(pi,pi)={float(S_k[5,5]):.2f}"
    )
    return corr_6


def run_table1_10x10() -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
    """Run all three Table I (U, mu) points on 10x10 PBC repulsive Hubbard."""
    t0 = time.perf_counter()
    results: list[dict[str, float]] = []
    corr_6: dict[str, np.ndarray] = {}

    x_grid = jnp.arange(10)[:, None]
    y_grid = jnp.arange(10)[None, :]
    stag = ((-1.0) ** (x_grid + y_grid)).reshape(-1).astype(jnp.float64)

    for idx_pt, (U, mu, ref_N, ref_Eg, ref_Eq, ref_M) in enumerate(TABLE1_REF):
        pt_t0 = time.perf_counter()
        H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=U, mu=mu, pbc=True, shifted_interaction=False)

        n_each = ref_N // 2
        h_mat = H.hopping
        h_dn = h_mat + 0.3 * U * jnp.diag(stag)
        h_up = h_mat - 0.3 * U * jnp.diag(stag)
        _, u_dn = jnp.linalg.eigh(h_dn)
        _, u_up = jnp.linalg.eigh(h_up)
        C_dn = u_dn[:, :n_each] @ u_dn[:, :n_each].T
        C_up = u_up[:, :n_each] @ u_up[:, :n_each].T
        seed_fixed = FermionGaussian.from_density(jax.scipy.linalg.block_diag(C_dn, C_up))
        sol_g_fixed = _lowest_ghft(H, U, seed_fixed, normal_only=True)
        sol_g_gc = _lowest_ghft(H, U, kh.make_hubbard_ghft_seed(H, SHAPE, u=U), normal_only=False)
        E_ghft_matched = float(sol_g_fixed.objective)
        E_ghft_gc = float(sol_g_gc.objective)
        N_ghft_gc = float(jnp.real(jnp.trace(sol_g_gc.value.density_matrix)))

        beta_init = float(-0.5 * np.arctan(U / 4.0))
        q_fixed = QuartetGaussian.dimer_tiling(
            SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05, bog_scale=0.0
        )
        sol_q_fixed = kh.optimize_quartet_hubbard(
            H, q_fixed, tol=1e-7, max_steps=2200
        )
        q_bog = QuartetGaussian.dimer_tiling(
            SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05,
            bog_scale=0.35, key=jax.random.PRNGKey(100 + idx_pt),
        )
        sol_q_bog = kh.optimize_quartet_hubbard(
            H, q_bog, tol=1e-7, max_steps=2200
        )

        best_sol = sol_q_bog if float(sol_q_bog.objective) < float(sol_q_fixed.objective) else sol_q_fixed
        q_opt: QuartetGaussian = best_sol.value
        q_doped: QuartetGaussian = sol_q_fixed.value

        M_ghft = _best_pairing_witness(sol_g_gc.value, seeds=(0,))
        M_doped = _best_pairing_witness(q_doped, seeds=(0, 1))
        M_best = _best_pairing_witness(q_opt, seeds=(0, 1))

        C_y, A_y, S_k = q_doped.spin_correlations_from_origin(SHAPE, origin=0)
        S_pipi = float(S_k[5, 5])
        C00 = float(C_y[0, 0])

        row = {
            "U": U,
            "mu": mu,
            "ref_N": float(ref_N),
            "ref_E_gHFT": ref_Eg,
            "ref_E_FSBS4": ref_Eq,
            "ref_M": ref_M,
            "N_gHFT_gc": N_ghft_gc,
            "E_gHFT_matchedN": E_ghft_matched,
            "E_gHFT_gc": E_ghft_gc,
            "N_FSBS4_doped": float(q_doped.n_particles()),
            "E_FSBS4_doped": float(sol_q_fixed.objective),
            "M_FSBS4_doped": M_doped,
            "N_FSBS4_best": float(q_opt.n_particles()),
            "E_FSBS4_best": float(best_sol.objective),
            "M_FSBS4_best": M_best,
            "M_gHFT": M_ghft,
            "C00": C00,
            "S_pipi": S_pipi,
            "steps": float(sol_q_fixed.steps),
            "converged_gHFT_matchedN": bool(sol_g_fixed.converged),
            "converged_gHFT_gc": bool(sol_g_gc.converged),
            "converged_FSBS4_doped": bool(sol_q_fixed.converged),
            "converged_FSBS4_best": bool(best_sol.converged),
        }
        results.append(row)
        print(
            f"[Table I] (U={U:.0f}, mu={mu:.1f}) [{time.perf_counter()-pt_t0:.1f}s]: "
            f"E_gHFT(N={ref_N})={E_ghft_matched:.4f} (ref {ref_Eg:.4f}) | "
            f"E_FSBS4(doped N={row['N_FSBS4_doped']:.0f})={row['E_FSBS4_doped']:.4f} (M={M_doped:.3f}, ref {ref_Eq:.4f}/{ref_M}) | "
            f"E_FSBS4(best N={row['N_FSBS4_best']:.0f})={row['E_FSBS4_best']:.4f} (M={M_best:.3f}) | "
            f"S(pi,pi)={S_pipi:.2f}"
        )

        if U == 6.0 and mu == -1.5:
            corr_6 = {
                "C_y": np.asarray(C_y),
                "A_y": np.asarray(A_y),
                "S_k": np.asarray(S_k),
                "E_FSBS4_doped": np.asarray(float(sol_q_fixed.objective)),
            }
            np.savez_compressed(CORR_CACHE, **corr_6)

    write_rows(TABLE1_CSV, results)
    print(f"[1305.4577] Total 10x10 runtime: {time.perf_counter()-t0:.1f}s")
    return results, corr_6


def make_figure(corr_6: dict[str, np.ndarray]) -> None:
    """Strict 1-to-1 3-panel reproduction of arXiv:1305.4577 Fig. 2(a-c)."""
    with plotting.style():
        fig = plt.figure(figsize=(8.2, 4.8), layout="none")
        gs = GridSpec(2, 4, figure=fig, hspace=0.40, wspace=0.52)
        ax_a = fig.add_subplot(gs[0, 0:2])
        ax_b = fig.add_subplot(gs[0, 2:4])
        ax_c = fig.add_subplot(gs[1, 1:3])

        # (a) Equal-time spin-spin correlation C(y) along (0,0)->(5,0)->(5,5)->(0,0)
        C_y = corr_6["C_y"]
        path_y = (
            [(i, 0) for i in range(6)]
            + [(5, j) for j in range(1, 6)]
            + [(5 - i, 5 - i) for i in range(1, 6)]
        )
        c_vals = [C_y[ix % 10, iy % 10] for ix, iy in path_y]
        ax_a.plot(range(len(c_vals)), c_vals, "s:", color="#111111", mfc="none", mec="#111111", ms=5.2, mew=1.4, lw=1.4)
        ax_a.axhline(0.0, ls=":", color="0.65", lw=0.8)
        ax_a.set_xlim(-0.4, 15.4)
        ax_a.set_ylim(-0.85, 1.0)
        ax_a.set_xticks([0, 5, 10, 15])
        ax_a.set_xticklabels(["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
        ax_a.set_yticks([-0.5, 0.0, 0.5, 1.0])
        ax_a.set_xlabel("$\\vec{y}$")
        ax_a.set_ylabel("$C(\\vec{y})$")
        ax_a.text(-0.18, 1.02, "a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top")

        # (b) Magnetic structure factor S(k) along (0,0)->(pi,0)->(pi,pi)->(0,0)
        S_k = corr_6["S_k"]
        s_vals = [S_k[ix % 10, iy % 10] for ix, iy in path_y]
        ax_b.plot(range(len(s_vals)), s_vals, "s:", color="#111111", mfc="none", mec="#111111", ms=5.2, mew=1.4, lw=1.4)
        ax_b.set_xlim(-0.4, 15.4)
        ax_b.set_ylim(0, max(65.0, float(np.max(s_vals)) * 1.08))
        ax_b.set_xticks([0, 5, 10, 15])
        ax_b.set_xticklabels(["(0,0)", "$(\\pi,0)$", "$(\\pi,\\pi)$", "(0,0)"])
        ax_b.set_xlabel("$\\vec{k}$")
        ax_b.set_ylabel("$S(\\vec{k})$")
        ax_b.text(-0.18, 1.02, "b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top")

        # (c) Antiferromagnetic order A(y) = <n_{0,up} n_{y,dn}> along (1,2)..(1,10)
        A_y = corr_6["A_y"]
        ys = np.arange(1, 10)
        a_vals = [A_y[0, j] for j in ys]
        ax_c.plot(ys + 1, a_vals, "s:", color="#111111", mfc="none", mec="#111111", ms=5.2, mew=1.4, lw=1.4)
        ax_c.set_xlim(1.7, 10.3)
        ax_c.set_xticks([2, 6, 10])
        ax_c.set_xticklabels(["(1,2)", "(1,6)", "(1,10)"])
        ax_c.set_ylabel("$A(\\vec{y})$")
        ax_c.text(-0.18, 1.02, "c)", transform=ax_c.transAxes, fontsize=11, fontweight="bold", va="top")

        WEB_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / "repro_1305_fig2.pdf", bbox_inches="tight")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        Image.open(buf).convert("RGB").save(WEB_DIR / "repro_1305_fig2.webp", "WEBP", quality=92, method=6)
        plt.close(fig)
        print("Saved 1-to-1 1305.4577 Fig. 2 PDF & WebP")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-to-1 reproduction of Kraus, Lewenstein & Cirac (arXiv:1305.4577)")
    parser.add_argument("--plot-only", action="store_true", help="Re-plot Fig. 2 from cached 1305_4577_corr6.npz")
    parser.add_argument("--force", action="store_true", help="Force full Table I + Fig. 2 recomputation")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.plot_only and CORR_CACHE.exists():
            corr_6 = dict(np.load(CORR_CACHE, allow_pickle=False))
        elif not args.force and TABLE1_CSV.exists() and CORR_CACHE.exists():
            corr_6 = dict(np.load(CORR_CACHE, allow_pickle=False))
        elif not args.force and TABLE1_CSV.exists():
            verify_h4_limits()
            corr_6 = compute_corr6_only()
        else:
            verify_h4_limits()
            verify_2x2_exact()
            _, corr_6 = run_table1_10x10()
        make_figure(corr_6)


if __name__ == "__main__":
    main()
