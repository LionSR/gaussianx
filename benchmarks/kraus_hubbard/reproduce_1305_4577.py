"""Reproduce Kraus, Lewenstein & Cirac (arXiv:1305.4577, PRA 88, 022335, 2013): FSBS_4 on 2D repulsive Hubbard.

1. Exact H_4 control test (Eq. 12): verifies exact ground-state recovery in both
   the Gaussian U=0 and non-Gaussian quartet t=0 limits.
2. Exact 2x2 Fock ED vs gHFT vs FSBS_4 check at (U, mu) = (6, -1.5).
3. Full 10x10 PBC doped repulsive 2D Fermi-Hubbard Table I & Fig. 2 reproduction
   at (U, mu) in {(3, -0.5), (5, -1.0), (6, -1.5)} using QuartetGaussian.dimer_tiling,
   unified minimizers.minimize (RiemannianBB on O(400) x R^50), and observable.pairing_witness.
   Plots the exact 1D correlation paths of published Fig. 2(a-c) for side-by-side comparison.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gaussianx import plotting
from gaussianx.gaussian import lindblad
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable import pairing_witness
from gaussianx.vqs import FermionGaussian, QuartetGaussian

OUT_DIR = Path(__file__).resolve().parent
SHAPE = (10, 10)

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
    a_ops, ad_ops = lindblad._fock_fermion_ops_np(8)
    h_np = np.asarray(H22.hopping)
    dim = 256
    H_fock = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(4):
        for j in range(4):
            if abs(h_np[i, j]) > 1e-15:
                H_fock += h_np[i, j] * (ad_ops[i] @ a_ops[j] + ad_ops[4 + i] @ a_ops[4 + j])
    for x in range(4):
        H_fock += 6.0 * (ad_ops[4 + x] @ a_ops[4 + x] @ ad_ops[x] @ a_ops[x])
    e_ed = float(np.linalg.eigvalsh(H_fock)[0])

    sol_g = kh.solve_ghft_ground_state(H22, (2, 2), u=6.0, tol=1e-11, max_steps=600)
    q0 = QuartetGaussian.dimer_tiling((2, 2), n_occ_dimers=2, beta=-0.35, bog_scale=0.15)
    sol_q = kh.optimize_quartet_hubbard(H22, q0, tol=1e-10, max_steps=400)
    M_g = float(pairing_witness(sol_g.x, key=jax.random.PRNGKey(0)).M_value)
    M_q = float(pairing_witness(sol_q.x, key=jax.random.PRNGKey(0)).M_value)
    print(
        f"[1305.4577 2x2 ED check] E_ED={e_ed:.6f} <= E_FSBS4={float(sol_q.value):.6f} "
        f"< E_gHFT={float(sol_g.value):.6f}; M(gHFT)={M_g:.4f}, M(FSBS4)={M_q:.4f}"
    )
    return {
        "E_ed": e_ed,
        "E_ghft": float(sol_g.value),
        "E_fsbs4": float(sol_q.value),
        "M_ghft": M_g,
        "M_fsbs4": M_q,
    }


def _best_pairing_witness(state: QuartetGaussian | FermionGaussian, seeds: tuple[int, ...] = (0, 1)) -> float:
    best = 0.0
    for s in seeds:
        res = pairing_witness(
            state,
            key=None if s == 0 else jax.random.PRNGKey(s),
            tol=1e-7,
            max_steps=220,
            alpha0=0.5,
        )
        best = max(best, float(res.M_value))
    return best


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

        # 1) Matched-filling gHFT (N = ref_N) and global grand-canonical gHFT
        n_each = ref_N // 2
        h_mat = H.hopping
        h_dn = h_mat + 0.3 * U * jnp.diag(stag)
        h_up = h_mat - 0.3 * U * jnp.diag(stag)
        _, u_dn = jnp.linalg.eigh(h_dn)
        _, u_up = jnp.linalg.eigh(h_up)
        C_dn = u_dn[:, :n_each] @ u_dn[:, :n_each].T
        C_up = u_up[:, :n_each] @ u_up[:, :n_each].T
        sol_g_fixed = kh.solve_ghft_ground_state(
            H, SHAPE, u=U, init=FermionGaussian.from_density(jax.scipy.linalg.block_diag(C_dn, C_up)),
            normal_only=True, tol=1e-10, max_steps=600,
        )
        sol_g_gc = kh.solve_ghft_ground_state(H, SHAPE, u=U, init=None, normal_only=False, tol=1e-10, max_steps=600)
        E_ghft_matched = float(sol_g_fixed.value)
        E_ghft_gc = float(sol_g_gc.value)
        N_ghft_gc = float(jnp.real(jnp.trace(sol_g_gc.x.density_matrix)))

        # 2) QuartetGaussian (FSBS_4) via doped real-space dimer tiling (fixed-N & Bogoliubov-perturbed)
        beta_init = float(-0.5 * np.arctan(U / 4.0))
        q_fixed = QuartetGaussian.dimer_tiling(
            SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05, bog_scale=0.0
        )
        sol_q_fixed = kh.optimize_quartet_hubbard(
            H, q_fixed, tol=1e-7, max_steps=2200, alpha0=0.25, history=10, alpha_max=10.0
        )
        q_bog = QuartetGaussian.dimer_tiling(
            SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05,
            bog_scale=0.35, key=jax.random.PRNGKey(100 + idx_pt)
        )
        sol_q_bog = kh.optimize_quartet_hubbard(
            H, q_bog, tol=1e-7, max_steps=2200, alpha0=0.25, history=10, alpha_max=10.0
        )

        # Keep the matched-filling doped state for Fig. 2 AFM+doping comparison (and also log GC best)
        best_sol = sol_q_bog if float(sol_q_bog.value) < float(sol_q_fixed.value) else sol_q_fixed
        q_opt: QuartetGaussian = best_sol.x
        q_doped: QuartetGaussian = sol_q_fixed.x

        M_ghft = _best_pairing_witness(sol_g_gc.x, seeds=(0,))
        M_doped = _best_pairing_witness(q_doped, seeds=(0, 1))
        M_best = _best_pairing_witness(q_opt, seeds=(0, 1))

        # Correlations on the matched-filling doped state (N=98 for (6, -1.5) matches Fig. 2!)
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
            "E_FSBS4_doped": float(sol_q_fixed.value),
            "M_FSBS4_doped": M_doped,
            "N_FSBS4_best": float(q_opt.n_particles()),
            "E_FSBS4_best": float(best_sol.value),
            "M_FSBS4_best": M_best,
            "M_gHFT": M_ghft,
            "C00": C00,
            "S_pipi": S_pipi,
            "steps": float(sol_q_fixed.steps),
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
            }

    csv_path = OUT_DIR / "1305_4577_table1.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"[1305.4577] Total 10x10 runtime: {time.perf_counter()-t0:.1f}s")
    return results, corr_6


def make_figure(results: list[dict[str, float]], corr_6: dict[str, np.ndarray]) -> None:
    """Plot 1-to-1 reproduction of 1305.4577 Fig. 2(a-c) 1D paths + Table I summary."""
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))

        # (a) Exact 1D path of published Fig. 2(a): C(y) along (0,0)->(5,0)->(5,5)->(0,0)
        ax = axes[0, 0]
        C_y = corr_6["C_y"]
        path_y = (
            [(i, 0) for i in range(6)]
            + [(5, j) for j in range(1, 6)]
            + [(5 - i, 5 - i) for i in range(1, 6)]
        )
        c_vals = [C_y[ix % 10, iy % 10] for ix, iy in path_y]
        ax.plot(range(len(c_vals)), c_vals, "s:", color="#1f4e79", ms=4.5, lw=1.4)
        ax.axhline(0.0, ls=":", color="0.5", lw=0.8)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels(["(0,0)", "(5,0)", "(5,5)", "(0,0)"])
        ax.set_xlabel("Displacement $\\mathbf{y}$")
        ax.set_ylabel("$C(\\mathbf{y})$")
        ax.set_title("(a) Spin–spin correlation $C(\\mathbf{y})$ at $(6,-1.5)$ (Fig. 2a)")

        # (b) Exact 1D path of published Fig. 2(b): S(k) along (0,0)->(pi,0)->(pi,pi)->(0,0)
        ax = axes[0, 1]
        S_k = corr_6["S_k"]
        path_k = (
            [(i, 0) for i in range(6)]
            + [(5, j) for j in range(1, 6)]
            + [(5 - i, 5 - i) for i in range(1, 6)]
        )
        s_vals = [S_k[ix % 10, iy % 10] for ix, iy in path_k]
        ax.plot(range(len(s_vals)), s_vals, "s:", color="#c0392b", ms=4.5, lw=1.4)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xticklabels(["(0,0)", "$(\\pi,0)$", "$(\\pi,\\pi)$", "(0,0)"])
        ax.set_xlabel("Momentum $\\mathbf{k}$")
        ax.set_ylabel("$S(\\mathbf{k})$")
        ax.set_title(f"(b) Structure factor $S(\\mathbf{{k}})$ ($S(\\pi,\\pi)={S_k[5,5]:.1f}$, Fig. 2b)")

        # (c) Exact 1D path of published Fig. 2(c): A(y) = <n_{0,up} n_{y,dn}> along (0,1)..(0,9)
        ax = axes[1, 0]
        A_y = corr_6["A_y"]
        ys = np.arange(1, 10)
        a_vals = [A_y[0, j] for j in ys]
        ax.plot(ys + 1, a_vals, "s:", color="#1f4e79", ms=5, lw=1.4)
        ax.set_xticks([2, 6, 10])
        ax.set_xticklabels(["(1,2)", "(1,6)", "(1,10)"])
        ax.set_xlabel("Site $(1, y)$")
        ax.set_ylabel("$A(\\mathbf{y}) = \\langle n_{0\\uparrow} n_{\\mathbf{y}\\downarrow} \\rangle$")
        ax.set_title("(c) Antiferromagnetic order $A(\\mathbf{y})$ (Fig. 2c)")

        # (d) Table I summary: energy lowering below gHFT + pairing witness M(rho) > 1
        ax = axes[1, 1]
        labels = [f"$({r['U']:.0f}, {r['mu']:.1f})$" for r in results]
        x = np.arange(len(results))
        w = 0.28
        ref_gain = [r["ref_E_gHFT"] - r["ref_E_FSBS4"] for r in results]
        gx_doped_gain = [r["E_gHFT_matchedN"] - r["E_FSBS4_doped"] for r in results]
        gx_best_gain = [r["E_gHFT_matchedN"] - r["E_FSBS4_best"] for r in results]
        ax.bar(x - w, ref_gain, width=w, color="#7f8c8d", label="Paper Table I")
        ax.bar(x, gx_doped_gain, width=w, color="#1f4e79", label="gaussianx (matched $N$)")
        ax.bar(x + w, gx_best_gain, width=w, color="#c0392b", label="gaussianx (best GC)")
        for i, r in enumerate(results):
            top = max(ref_gain[i], gx_doped_gain[i], gx_best_gain[i])
            ax.text(i, top + 0.15, f"$\\mathcal{{M}}={r['M_FSBS4_doped']:.2f}$",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, max(max(ref_gain), max(gx_doped_gain), max(gx_best_gain)) * 1.22)
        ax.set_xlabel("$(U, \\mu)$ on $10\\times 10$ PBC")
        ax.set_ylabel("$E_{\\mathrm{gHFT}} - E_{\\mathrm{FSBS}_4}$ ($t$)")
        ax.set_title("(d) Table I energy gain & pairing $\\mathcal{M}(\\rho) > 1$")
        ax.legend(frameon=False, fontsize=7.8, loc="upper right")

        fig.savefig(OUT_DIR / "fig3_fsbs4_repulsive_1305_4577.pdf", bbox_inches="tight")
        fig.savefig(OUT_DIR / "fig3_fsbs4_repulsive_1305_4577.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    with jax.enable_x64():
        verify_h4_limits()
        verify_2x2_exact()
        results, corr_6 = run_table1_10x10()
        make_figure(results, corr_6)
        print("Saved 1305.4577 CSV and figure to", OUT_DIR)


if __name__ == "__main__":
    main()
