"""Reproduce Kraus, Lewenstein & Cirac (arXiv:1305.4577, PRA 88, 022335, 2013): FSBS_4 on 2D repulsive Hubbard.

Strict 1-to-1 reproduction of Table I and Fig. 2(a-c) (excluding schematics Figs. 1 & 3):
  1. Exact H_4 control test (Eq. 12): verifies exact ground-state recovery in both
     the Gaussian U=0 and non-Gaussian quartet t=0 limits.
  2. Exact 2x2 Fock ED vs gHFT vs FSBS_4 check at (U, mu) = (6, -1.5).
  3. Full 10x10 PBC doped repulsive 2D Fermi-Hubbard Table I (saved to `1305_4577_table1.csv`)
     and standalone 3-panel Fig. 2(a-c) (`repro_1305_fig2.pdf` / `repro_1305_fig2.webp`)
     matching `deFinetti_numerics.pdf`'s exact layout without jamming Table I into Fig. 2.

Usage:
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py                  # compute missing points & plot Fig. 2
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py --table1-point I  # one task of a job array
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py --force          # rebuild Table I and Fig. 2 from the runs
  python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py --plot-only      # instant re-plot from cache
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

from gaussianx import fock, plotting, solvers
from gaussianx.models import kraus_hubbard as kh
from gaussianx.observable import pairing_witness
from gaussianx.solvers import SolveResult
from gaussianx.vqs import FermionGaussian, QuartetGaussian
from gaussianx.experiment import Config, read_arrays, sweep, write_arrays, write_rows

OUT_DIR = Path(__file__).resolve().parent
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "kraus_hubbard"
SHAPE = (10, 10)
CORR_CACHE = OUT_DIR / "1305_4577_corr6.nc"
# Dimension names of the cached 10 x 10 maps: displacement (dx, dy) and momentum index (kx, ky).
DIMS = {"C_y": ("dx", "dy"), "A_y": ("dx", "dy"), "S_k": ("kx", "ky")}
TABLE1_CSV = OUT_DIR / "1305_4577_table1.csv"
TABLE1_DIR = OUT_DIR / "runs" / "table1_1305"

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
    return solvers.lowest(sols)


class Table1Point(Config):
    """One (U, mu) point of Table I on the 10 x 10 torus (row `index` of `TABLE1_REF`)."""

    index: int
    max_steps: int = 20000


def table1_point(cfg: Table1Point, run) -> tuple[dict, dict]:
    """gHFT at the matched N and grand canonically, FSBS_4 from a fixed-N and a Bogoliubov-mixed dimer tiling.

    Returns the Table I row and the spin correlations of the fixed-N FSBS_4 state (Fig. 2 at (6, -1.5)).
    """
    t0 = time.perf_counter()
    U, mu, ref_N, ref_Eg, ref_Eq, ref_M = TABLE1_REF[cfg.index]
    H, _ = kh.kraus_hubbard_hamiltonian(SHAPE, u=U, mu=mu, pbc=True, shifted_interaction=False)

    x_grid = jnp.arange(10)[:, None]
    y_grid = jnp.arange(10)[None, :]
    stag = ((-1.0) ** (x_grid + y_grid)).reshape(-1).astype(jnp.float64)
    n_each = ref_N // 2
    _, u_dn = jnp.linalg.eigh(H.hopping + 0.3 * U * jnp.diag(stag))
    _, u_up = jnp.linalg.eigh(H.hopping - 0.3 * U * jnp.diag(stag))
    C_dn = u_dn[:, :n_each] @ u_dn[:, :n_each].T
    C_up = u_up[:, :n_each] @ u_up[:, :n_each].T
    seed_fixed = FermionGaussian.from_density(jax.scipy.linalg.block_diag(C_dn, C_up))
    sol_g_fixed = _lowest_ghft(H, U, seed_fixed, normal_only=True)
    sol_g_gc = _lowest_ghft(H, U, kh.make_hubbard_ghft_seed(H, SHAPE, u=U), normal_only=False)

    beta_init = float(-0.5 * np.arctan(U / 4.0))
    q_fixed = QuartetGaussian.dimer_tiling(
        SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05, bog_scale=0.0
    )
    sol_q_fixed = kh.optimize_quartet_hubbard(H, q_fixed, tol=1e-7, max_steps=cfg.max_steps)
    q_bog = QuartetGaussian.dimer_tiling(
        SHAPE, n_occ_dimers=ref_N // 2, beta=beta_init, empty_beta=0.05,
        bog_scale=0.35, key=jax.random.PRNGKey(100 + cfg.index),
    )
    sol_q_bog = kh.optimize_quartet_hubbard(H, q_bog, tol=1e-7, max_steps=cfg.max_steps)
    best_sol = solvers.lowest((sol_q_fixed, sol_q_bog))
    q_doped: QuartetGaussian = sol_q_fixed.value
    C_y, A_y, S_k = q_doped.spin_correlations_from_origin(SHAPE, origin=0)

    row = {
        "U": U,
        "mu": mu,
        "ref_N": float(ref_N),
        "ref_E_gHFT": ref_Eg,
        "ref_E_FSBS4": ref_Eq,
        "ref_M": ref_M,
        "N_gHFT_gc": float(jnp.real(jnp.trace(sol_g_gc.value.density_matrix))),
        "N_gHFT_matchedN": float(jnp.real(jnp.trace(sol_g_fixed.value.density_matrix))),
        "E_gHFT_matchedN": float(sol_g_fixed.objective),
        "E_gHFT_gc": float(sol_g_gc.objective),
        "N_FSBS4_doped": float(q_doped.n_particles()),
        "E_FSBS4_doped": float(sol_q_fixed.objective),
        "M_FSBS4_doped": _best_pairing_witness(q_doped, seeds=(0, 1)),
        "N_FSBS4_best": float(best_sol.value.n_particles()),
        "E_FSBS4_best": float(best_sol.objective),
        "M_FSBS4_best": _best_pairing_witness(best_sol.value, seeds=(0, 1)),
        "M_gHFT": _best_pairing_witness(sol_g_gc.value, seeds=(0,)),
        "C00": float(C_y[0, 0]),
        "S_pipi": float(S_k[5, 5]),
        "steps_FSBS4_doped": int(sol_q_fixed.steps),
        "steps_FSBS4_best": int(best_sol.steps),
        "converged_gHFT_matchedN": bool(sol_g_fixed.converged),
        "converged_gHFT_gc": bool(sol_g_gc.converged),
        "converged_FSBS4_doped": bool(sol_q_fixed.converged),
        "converged_FSBS4_best": bool(best_sol.converged),
        "wall_s": time.perf_counter() - t0,
    }
    print(f"[Table I] (U={U:.0f}, mu={mu:.1f}): {row}", flush=True)
    return row, {"C_y": np.asarray(C_y), "A_y": np.asarray(A_y), "S_k": np.asarray(S_k)}


def run_table1_10x10() -> dict[str, np.ndarray]:
    """Run any missing Table I points, write the table and cache the (6, -1.5) correlations for Fig. 2."""
    runs = sweep([Table1Point(index=i) for i in range(len(TABLE1_REF))], table1_point, root=TABLE1_DIR)
    write_rows(TABLE1_CSV, [run.metrics for run in runs])
    fig2 = runs[2]
    corr_6 = fig2.load_arrays() | {
        "E_FSBS4_doped": np.asarray(fig2.metrics["E_FSBS4_doped"]),
        "converged": np.asarray(fig2.metrics["converged_FSBS4_doped"]),
    }
    write_arrays(CORR_CACHE, corr_6, DIMS)
    return corr_6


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
    parser.add_argument("--plot-only", action="store_true", help="Re-plot Fig. 2 from cached 1305_4577_corr6.nc")
    parser.add_argument("--force", action="store_true", help="Rebuild Table I and Fig. 2 from the point runs, running missing ones")
    parser.add_argument("--table1-point", type=int, metavar="I", help="Run only Table I point I (one task of a job array).")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.table1_point is not None:
            sweep([Table1Point(index=args.table1_point)], table1_point, root=TABLE1_DIR)
            return
        if args.plot_only or (not args.force and CORR_CACHE.exists()):
            corr_6 = read_arrays(CORR_CACHE, as_dict=True)
        else:
            verify_h4_limits()
            verify_2x2_exact()
            corr_6 = run_table1_10x10()
        make_figure(corr_6)


if __name__ == "__main__":
    main()
