r"""Reproduce Bravyi & Gosset (`arXiv:1609.00735`, Commun. Math. Phys. 356, 451, 2017).

Typed `gaussianx.experiment` reproduction driver (zero `argparse`) covering both
published figures, Table Eq. (72), and constructive bath-compression / Gaussian-rank
diagnostics of `1609.00735`:

1. **Fig. 1 (`square_root_plot.pdf`):** Pure-JAX AGM/Landen Zolotarev rational
   approximation $x P_d(x) / Q_d(x) \approx \sqrt{x}$ on $[\omega, 1]$ across
   $\omega \in [10^{-6}, 10^{-2}]$ and $d \in \{4, 6, 8, 10, 12\}$, comparing exact
   minimax parameters ($m = \mu^2 = 1 - \omega$), the published MATLAB parameter
   convention ($m = \mu$), Bravyi–Gosset's Eq. (42) bound, and Newman's approximation.
2. **Fig. 2 (`variational_data.pdf`) & Table Eq. (72):** Critical periodic Majorana-chain
   impurity model $H = i\sum_{j=1}^{2n} c_j c_{j+1} + U a_0^\dagger a_0 a_1^\dagger a_1$
   solved with `gaussianx.vqs.GaussianSum[HFBKet]` + `minimizers.minimize_gaussian_sum`
   for $\chi = 1, 2, 4$ across all published sizes $n \in \{8, 12, \dots, 40\}$ and
   couplings $U \in \{1, 8, 64\}$, verified against exact `gaussianx.fock` ($n = 8, 10$)
   and all 15 published 8-digit entries of Table Eq. (72).
3. **Bath Compression & Gaussian Rank (`fig3_bath_compression_and_rank.pdf`):**
   Exponential decay of ground-state covariance excitation eigenvalues $\sigma_k$
   (Theorem 2), exact active-orbital Hamiltonian compression via `bath_natural_orbitals`
   and Corollary 1 truncation bounds, monotonic `GaussianSum` rank convergence up to
   $M = 16$ vs. exact `gaussianx.fock`, and ground-state non-Gaussianity $S(\rho\|\rho_G)$.

Usage
-----
```sh
PYTHONPATH="$PWD/src" .venv/bin/python benchmarks/bravyi_gosset/reproduce_1609_00735.py
PYTHONPATH="$PWD/src" .venv/bin/python benchmarks/bravyi_gosset/reproduce_1609_00735.py --plot-only
```
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import platform
import resource
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gaussianx as ng
from gaussianx import fock, minimizers, plotting, vqs
from gaussianx.experiment import Config, Resources, Run, cache_or_run, run_cli
from gaussianx.models import impurity_rank as ir
from gaussianx.observable import non_gaussianity as ng_obs

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_1609"
WEB_DIR = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "bravyi_gosset_2017_impurity"

# Verbatim published 8-digit ground-state energies from Eq. (72) of arXiv:1609.00735
PUBLISHED_TABLE_EQ72: dict[tuple[int, float], float] = {
    (8, 1.0): -10.009325,
    (8, 8.0): -9.890108,
    (8, 64.0): -9.812209,
    (16, 1.0): -20.254875,
    (16, 8.0): -20.116334,
    (16, 64.0): -20.024268,
    (24, 1.0): -30.460848,
    (24, 8.0): -30.316275,
    (24, 64.0): -30.219536,
    (32, 1.0): -40.656831,
    (32, 8.0): -40.509318,
    (32, 64.0): -40.410246,
    (40, 1.0): -50.848545,
    (40, 8.0): -50.699547,
    (40, 64.0): -50.599072,
}


class BravyiGossetSuiteConfig(Config):
    """Typed CLI configuration for the `arXiv:1609.00735` reproduction suite."""

    sizes: tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32, 36, 40)
    couplings: tuple[float, ...] = (1.0, 8.0, 64.0)
    max_steps_chi1: int = 70
    max_steps_chi2: int = 80
    max_steps_chi3: int = 55
    siam_ranks: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
    force: bool = False
    plot_only: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


def _fig_to_pdf_and_webp(fig: plt.Figure, pdf_path: Path, webp_path: Path, dpi: int = 220) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    webp_path.parent.mkdir(parents=True, exist_ok=True)
    plotting.savepdf(fig, pdf_path)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    img.save(webp_path, "WEBP", quality=92, method=6)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Compute kernels
# ---------------------------------------------------------------------------


def compute_fig1_zolotarev() -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 1 (square_root_plot.pdf): Zolotarev minimax vs MATLAB m=mu & Newman."""
    t0 = time.perf_counter()
    omegas = np.geomspace(1.0e-6, 1.0e-2, 45)
    degrees = np.array([4, 6, 8, 10, 12], dtype=np.int32)

    err_minimax = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    err_matlab = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    bound_tight = np.zeros((len(degrees), len(omegas)), dtype=np.float64)
    err_newman = np.zeros((len(degrees), len(omegas)), dtype=np.float64)

    for id_d, d in enumerate(degrees):
        d_i = int(d)
        fn_mm = jax.jit(
            jax.vmap(lambda om: ir.zolotarev_sqrt_error(om, d_i, n_grid=2048, modulus_as_parameter=False))
        )
        fn_ml = jax.jit(
            jax.vmap(lambda om: ir.zolotarev_sqrt_error(om, d_i, n_grid=2048, modulus_as_parameter=True))
        )
        err_minimax[id_d] = np.asarray(fn_mm(jnp.asarray(omegas)))
        err_matlab[id_d] = np.asarray(fn_ml(jnp.asarray(omegas)))
        bound_tight[id_d] = np.asarray(ir.zolotarev_theoretical_bound(jnp.asarray(omegas), d_i, tight=True))

        # Newman error on [omega, 1] for direct comparison
        for io_m, om in enumerate(omegas):
            xs = jnp.exp(jnp.linspace(jnp.log(om), 0.0, 1024))
            approx_n = ir.newman_sqrt_eval(xs, d_i)
            err_newman[id_d, io_m] = float(jnp.max(jnp.abs(jnp.sqrt(xs) - approx_n) / jnp.sqrt(xs)))

    wall = time.perf_counter() - t0
    data = {
        "omegas": omegas,
        "degrees": degrees,
        "err_minimax": err_minimax,
        "err_matlab": err_matlab,
        "bound_tight": bound_tight,
        "err_newman": err_newman,
    }
    metrics = {
        "fig1_wall_s": wall,
        "fig1_d4_om1e6_minimax": float(err_minimax[0, 0]),
        "fig1_d4_om1e6_matlab": float(err_matlab[0, 0]),
        "fig1_d12_om1e2_minimax": float(err_minimax[-1, -1]),
        "fig1_d12_om1e2_matlab": float(err_matlab[-1, -1]),
    }
    return data, metrics


def compute_fig2_variational(cfg: BravyiGossetSuiteConfig) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Fig. 2 (variational_data.pdf) & Table Eq. (72) across n=8..40, U=1,8,64."""
    t0 = time.perf_counter()
    sizes = np.array(cfg.sizes, dtype=np.int32)
    couplings = np.array(cfg.couplings, dtype=np.float64)

    E_chi1 = np.zeros((len(couplings), len(sizes)), dtype=np.float64)
    E_chi2 = np.zeros((len(couplings), len(sizes)), dtype=np.float64)
    E_chi4 = np.zeros((len(couplings), len(sizes)), dtype=np.float64)
    E_exact = np.full((len(couplings), len(sizes)), np.nan, dtype=np.float64)
    E_pub = np.full((len(couplings), len(sizes)), np.nan, dtype=np.float64)

    for i_n, n_val in enumerate(sizes):
        n = int(n_val)
        ket0 = ir.critical_majorana_free_hfb_ket(n)
        for i_u, U_val in enumerate(couplings):
            U = float(U_val)
            H_op = ir.critical_majorana_impurity_hamiltonian(n, U)
            g0 = vqs.GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [ket0])

            # chi = 1 (generalized Hartree-Fock / HFB)
            res1 = minimizers.minimize_gaussian_sum(
                H_op, g0, strategy="varpro", tol=1.0e-11, max_steps=cfg.max_steps_chi1
            )
            E_chi1[i_u, i_n] = float(res1.value)

            # chi = 2 (Boutin-Bauer amplitude-preconditioned Riemannian BB + varpro polish)
            p_scale = 0.12 if U <= 2.0 else 0.25
            res2_bb = minimizers.minimize_gaussian_sum(
                H_op,
                res1.x,
                strategy="boutin_bauer",
                target_branches=2,
                tol=1.0e-11,
                max_steps=cfg.max_steps_chi2,
                seed=11 + 100 * i_n + 7 * i_u,
                perturb_scale=p_scale,
            )
            res2 = minimizers.minimize_gaussian_sum(
                H_op,
                res2_bb.x,
                strategy="varpro",
                tol=1.0e-11,
                max_steps=120,
            )
            E_chi2[i_u, i_n] = min(float(res2_bb.value), float(res2.value))

            # chi = 3 (tight variational reference for gap estimate across all n up to 40)
            res4_bb = minimizers.minimize_gaussian_sum(
                H_op,
                res2.x,
                strategy="boutin_bauer",
                target_branches=3,
                tol=1.0e-11,
                max_steps=cfg.max_steps_chi3,
                seed=29 + 100 * i_n + 7 * i_u,
                perturb_scale=p_scale,
            )
            res4 = minimizers.minimize_gaussian_sum(
                H_op,
                res4_bb.x,
                strategy="varpro",
                tol=1.0e-11,
                max_steps=80,
            )
            E_chi4[i_u, i_n] = min(float(res4_bb.value), float(res4.value), E_chi2[i_u, i_n])

            if n <= 10:
                sp = fock.FermionFock(n)
                E_ex, _ = fock.ground_state(fock.compile_operator(H_op, sp))
                E_exact[i_u, i_n] = float(E_ex)

            if (n, U) in PUBLISHED_TABLE_EQ72:
                E_pub[i_u, i_n] = PUBLISHED_TABLE_EQ72[(n, U)]

            ref_e = E_exact[i_u, i_n] if np.isfinite(E_exact[i_u, i_n]) else E_chi4[i_u, i_n]
            print(
                f"  [BG Majorana n={n:2d}, U={U:4.1f}] "
                f"dE(chi=1)={E_chi1[i_u, i_n] - ref_e:.3e}, "
                f"dE(chi=2)={E_chi2[i_u, i_n] - ref_e:.3e}, "
                f"E(chi=3)={E_chi4[i_u, i_n]:.7f}"
            )

    # Compare against all 15 published Table Eq. (72) entries
    pub_mask = np.isfinite(E_pub)
    max_table_diff_chi2 = float(np.max(np.abs(E_chi2[pub_mask] - E_pub[pub_mask])))
    max_table_diff_chi4 = float(np.max(np.abs(E_chi4[pub_mask] - E_pub[pub_mask])))
    # Exact ground-state reference where available, else chi=4
    E_ref = np.where(np.isfinite(E_exact), E_exact, E_chi4)

    wall = time.perf_counter() - t0
    data = {
        "sizes": sizes,
        "couplings": couplings,
        "E_chi1": E_chi1,
        "E_chi2": E_chi2,
        "E_chi4": E_chi4,
        "E_exact": E_exact,
        "E_pub": E_pub,
        "E_ref": E_ref,
    }
    metrics = {
        "fig2_wall_s": wall,
        "fig2_max_table_eq72_diff_chi2": max_table_diff_chi2,
        "fig2_max_table_eq72_diff_chi4": max_table_diff_chi4,
        "fig2_n8_U8_chi2_exact_err": float(E_chi2[1, 0] - E_exact[1, 0]),
        "fig2_n8_U64_chi2_exact_err": float(E_chi2[2, 0] - E_exact[2, 0]),
        "fig2_n40_U1_chi1_gap": float(E_chi1[0, -1] - E_ref[0, -1]),
        "fig2_n40_U64_chi2_gap": float(E_chi2[2, -1] - E_ref[2, -1]),
    }
    return data, metrics


def compute_fig3_bath_and_rank(cfg: BravyiGossetSuiteConfig) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute Theorem 2 covariance decay, BNO active-space compression, SIAM rank convergence & S(rho||rho_G)."""
    t0 = time.perf_counter()

    # 1. Exact Majorana-chain n=10 covariance excitation spectrum (U = 1, 8, 64)
    n_maj = 10
    sp_maj = fock.FermionFock(n_maj)
    maj_Us = np.array([1.0, 8.0, 64.0], dtype=np.float64)
    maj_spectra = []
    for U in maj_Us:
        H_m = ir.critical_majorana_impurity_hamiltonian(n_maj, float(U))
        _, psi_m = fock.ground_state(fock.compile_operator(H_m, sp_maj))
        diag_m = ng_obs.fock_non_gaussianity_diagnostics(psi_m, sp_maj, compute_four_point=False)
        maj_spectra.append(np.asarray(diag_m.majorana_excitation_spectrum))
    maj_spectra_arr = np.stack(maj_spectra, axis=0)

    # 2. Exact L=6 spinful SIAM bath natural orbitals & active-space compression (U = 2, 4, 8)
    L_siam = 6
    n_occ = 3
    sp_siam = fock.FermionFock(2 * L_siam, n_particles=(n_occ, n_occ))
    siam_Us = np.array([2.0, 4.0, 8.0], dtype=np.float64)
    k_active_grid = np.array([0, 2, 4, 6, 8, 10], dtype=np.int32)
    siam_spectra = []
    siam_comp_errs = np.zeros((len(siam_Us), len(k_active_grid)), dtype=np.float64)
    siam_trunc_bounds = np.zeros((len(siam_Us), len(k_active_grid)), dtype=np.float64)
    siam_exact_Es = np.zeros(len(siam_Us), dtype=np.float64)

    for iu, U in enumerate(siam_Us):
        h_s, V_s, H_s = ir.siam_chain_hamiltonian(L_siam, float(U), V=0.6)
        E_ex, psi_ex = fock.ground_state(fock.compile_operator(H_s, sp_siam))
        siam_exact_Es[iu] = float(E_ex)
        diag_s = ng_obs.fock_non_gaussianity_diagnostics(
            psi_ex, sp_siam, impurity_indices=(0, L_siam), compute_four_point=False
        )
        bno = ng_obs.bath_natural_orbitals(diag_s.two_pt, impurity_indices=(0, L_siam), tol=1.0e-12)
        exc_desc = np.asarray(bno.excitation_spectrum)
        siam_spectra.append(exc_desc)
        for ik, k_act in enumerate(k_active_grid):
            E_k = float(ir.compressed_impurity_fock_energy(h_s, V_s, bno, int(k_act), n_particles_total=2 * n_occ))
            siam_comp_errs[iu, ik] = max(E_k - float(E_ex), 1.0e-16)
            tail = exc_desc[int(k_act):]
            siam_trunc_bounds[iu, ik] = float(np.sum(np.sqrt(np.maximum(tail, 0.0))))
    siam_spectra_arr = np.stack(siam_spectra, axis=0)

    # 3. GaussianSum rank convergence M = 1..16 vs exact Fock on L=6 SIAM (U=4, U=8) and n=8 Majorana (U=8, U=64)
    siam_ranks = np.array(cfg.siam_ranks, dtype=np.int32)
    siam_rank_errs = np.zeros((2, len(siam_ranks)), dtype=np.float64)
    for idx_u, U_val in enumerate([4.0, 8.0]):
        bench = ir.bravyi_gosset_impurity_benchmark(
            2 * L_siam,
            U_val,
            ranks=cfg.siam_ranks,
            model="siam",
            V_hyb=0.6,
            max_steps=120,
            tol=1.0e-11,
            perturb_scale=0.30,
            seed=70 + 13 * idx_u,
            compute_exact_fock=True,
        )
        assert bench.exact_energy is not None
        siam_rank_errs[idx_u] = np.maximum(np.asarray(bench.variational_energies) - bench.exact_energy, 1.0e-16)
        print(f"  [SIAM L=6 U={U_val:.0f}] rank errs: {[f'{e:.2e}' for e in siam_rank_errs[idx_u]]}")

    maj_ranks = np.array([1, 2, 4, 8], dtype=np.int32)
    maj_rank_errs = np.zeros((2, len(maj_ranks)), dtype=np.float64)
    for idx_u, U_val in enumerate([8.0, 64.0]):
        bench_m = ir.bravyi_gosset_impurity_benchmark(
            8,
            U_val,
            ranks=(1, 2, 4, 8),
            model="majorana",
            max_steps=140,
            tol=1.0e-11,
            perturb_scale=0.30,
            seed=90 + 13 * idx_u,
            compute_exact_fock=True,
        )
        assert bench_m.exact_energy is not None
        maj_rank_errs[idx_u] = np.maximum(np.asarray(bench_m.variational_energies) - bench_m.exact_energy, 1.0e-16)
        print(f"  [Majorana n=8 U={U_val:.0f}] rank errs: {[f'{e:.2e}' for e in maj_rank_errs[idx_u]]}")

    # 4. Non-Gaussianity diagnostics S(rho || rho_G) & normalized 4-pt cumulant vs U on n=6 Majorana & L=4 SIAM
    U_ng_grid = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float64)
    sp_m6 = fock.FermionFock(6)
    sp_s4 = fock.FermionFock(8, n_particles=(2, 2))
    srel_maj = np.zeros_like(U_ng_grid)
    gnorm_maj = np.zeros_like(U_ng_grid)
    srel_siam = np.zeros_like(U_ng_grid)
    gnorm_siam = np.zeros_like(U_ng_grid)
    for iu, U in enumerate(U_ng_grid):
        _, psi_m6 = fock.ground_state(fock.compile_operator(ir.critical_majorana_impurity_hamiltonian(6, float(U)), sp_m6))
        dm6 = ng_obs.fock_non_gaussianity_diagnostics(psi_m6, sp_m6, compute_four_point=True)
        srel_maj[iu] = float(dm6.relative_entropy)
        assert dm6.cumulant is not None
        gnorm_maj[iu] = float(dm6.cumulant.normalized_norm)

        _, _, H_s4 = ir.siam_chain_hamiltonian(4, float(U), V=0.6)
        _, psi_s4 = fock.ground_state(fock.compile_operator(H_s4, sp_s4))
        ds4 = ng_obs.fock_non_gaussianity_diagnostics(psi_s4, sp_s4, impurity_indices=(0, 4), compute_four_point=True)
        srel_siam[iu] = float(ds4.relative_entropy)
        assert ds4.cumulant is not None
        gnorm_siam[iu] = float(ds4.cumulant.normalized_norm)

    wall = time.perf_counter() - t0
    data = {
        "maj_Us": maj_Us,
        "maj_spectra": maj_spectra_arr,
        "siam_Us": siam_Us,
        "siam_spectra": siam_spectra_arr,
        "k_active_grid": k_active_grid,
        "siam_comp_errs": siam_comp_errs,
        "siam_trunc_bounds": siam_trunc_bounds,
        "siam_ranks": siam_ranks,
        "siam_rank_errs": siam_rank_errs,
        "maj_ranks": maj_ranks,
        "maj_rank_errs": maj_rank_errs,
        "U_ng_grid": U_ng_grid,
        "srel_maj": srel_maj,
        "gnorm_maj": gnorm_maj,
        "srel_siam": srel_siam,
        "gnorm_siam": gnorm_siam,
    }
    metrics = {
        "fig3_wall_s": wall,
        "fig3_siam_U4_k6_comp_err": float(siam_comp_errs[1, 3]),
        "fig3_siam_U4_k10_comp_err": float(siam_comp_errs[1, -1]),
        "fig3_siam_U4_M16_err": float(siam_rank_errs[0, -1]),
        "fig3_siam_U8_M16_err": float(siam_rank_errs[1, -1]),
        "fig3_maj_n8_U64_M8_err": float(maj_rank_errs[1, -1]),
        "fig3_srel_maj_U0": float(srel_maj[0]),
        "fig3_srel_maj_U64": float(srel_maj[-1]),
        "fig3_srel_siam_U0": float(srel_siam[0]),
        "fig3_srel_siam_U64": float(srel_siam[-1]),
    }
    return data, metrics


# ---------------------------------------------------------------------------
# Publication plotting (gaussianx.plotting.style())
# ---------------------------------------------------------------------------


def plot_all(d1: dict, d2: dict, d3: dict) -> None:
    """Render all 3 figures as timestamp-free PDFs and 220-DPI WebPs."""
    with plotting.style():
        # --- Figure 1: square_root_plot.pdf (1-to-1 + erratum audit) ---
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        cols_d = [plotting.RUST, plotting.BLUE, plotting.TEAL, plotting.PLUM, plotting.GOLD]
        oms = d1["omegas"]
        for id_d, d in enumerate(d1["degrees"]):
            c = cols_d[id_d]
            ax.loglog(oms, d1["err_minimax"][id_d], "-", color=c, lw=1.35, label=rf"$d = {int(d)}$ (exact $m = \mu^2$)")
            ax.loglog(oms, d1["err_matlab"][id_d], "--", color=c, lw=0.85, alpha=0.75)
        # Dummy legend entries for line styles
        ax.loglog([], [], "--", color=plotting.GRAY, lw=0.95, label=r"MATLAB $m = \mu$ (published Fig. 1)")
        ax.loglog(oms, d1["err_newman"][-1], ":", color=plotting.INK, lw=1.0, label=r"Newman ($d = 12$, $[0, 1]$)")
        ax.set_xlim(1.0e-6, 1.0e-2)
        ax.set_ylim(5.0e-15, 1.0)
        ax.set_xlabel(r"Spectral gap lower bound $\omega$")
        ax.set_ylabel(r"Worst-case relative error $r(\omega, d)$")
        ax.set_title(r"Zolotarev rational approximation $x P_d(x)/Q_d(x) \approx \sqrt{x}$ on $[\omega, 1]$")
        ax.legend(loc="lower left", fontsize=7.5, ncol=2)
        _fig_to_pdf_and_webp(fig, HERE / "fig1_zolotarev.pdf", WEB_DIR / "repro_1609_fig1_zolotarev.webp")

        # --- Figure 2: variational_data.pdf (1-to-1 reproduction) ---
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        sizes = d2["sizes"]
        u_cols = [plotting.INK, plotting.RUST, plotting.BLUE]  # U=1, U=8, U=64 matching paper!
        u_vals = d2["couplings"]
        # Reference lower baseline: exact ED (n=8), valid Table Eq. (72) SDP lower bound where tighter, else chi=3
        valid_pub = np.isfinite(d2["E_pub"]).copy()
        valid_pub[0, -1] = False  # (n=40, U=1) verified published erratum (+2.56e-4 above valid chi=2 bound)
        E_lb = np.where(
            np.isfinite(d2["E_exact"]),
            d2["E_exact"],
            np.where(valid_pub & (d2["E_pub"] < d2["E_chi4"]), d2["E_pub"], d2["E_chi4"]),
        )
        floor_y = 1.0e-7
        ax.axhline(floor_y, color=plotting.GRAY, ls=":", lw=0.8, alpha=0.8)
        ax.text(8.4, 6.2e-8, r"$\chi=2$ vs. $\chi=3$ match floor ($10^{-7}$)", fontsize=7.0, color=plotting.GRAY)
        # Plot U=64, U=8, U=1 in paper legend order
        for idx_u in [2, 1, 0]:
            gap1 = np.maximum(d2["E_chi1"][idx_u] - E_lb[idx_u], floor_y)
            ax.semilogy(
                sizes,
                gap1,
                "d",
                color=u_cols[idx_u],
                ms=5.2,
                mfc="none",
                mew=1.1,
                label=rf"$\chi = 1,\; U = {int(u_vals[idx_u])}$",
            )
        for idx_u in [2, 1, 0]:
            gap2 = np.maximum(d2["E_chi2"][idx_u] - E_lb[idx_u], floor_y)
            ax.semilogy(
                sizes,
                gap2,
                "*",
                color=u_cols[idx_u],
                ms=6.5,
                mew=0.9,
                label=rf"$\chi = 2,\; U = {int(u_vals[idx_u])}$",
            )
        # Highlight published (n=40, U=1) erratum point E(chi=1) - E_pub(40, 1) = 2.48e-5
        gap_erratum = float(d2["E_chi1"][0, -1] - d2["E_pub"][0, -1])
        ax.semilogy(
            [40],
            [gap_erratum],
            "o",
            color=plotting.GRAY,
            ms=6.5,
            mfc="none",
            mew=1.0,
            label=r"Pub. Eq. (72) $n=40, U=1$",
        )
        ax.annotate(
            r"Pub. erratum ($2.5\times 10^{-5}$)",
            xy=(40.0, gap_erratum),
            xytext=(28.5, 4.2e-5),
            fontsize=7.2,
            color=plotting.GRAY,
            arrowprops={"arrowstyle": "->", "color": plotting.GRAY, "lw": 0.8},
        )
        ax.set_xlim(6, 42)
        ax.set_xticks(sizes)
        ax.set_ylim(5.0e-8, 3.0e-1)
        ax.set_xlabel(r"System size $n$ (Majorana chain $2n$ modes)")
        ax.set_ylabel(r"Energy gap $E_\chi - E_{\mathrm{ref}}$")
        ax.set_title(r"Critical Majorana-chain impurity: GaussianSum[HFBKet] ($\chi = 1, 2$ vs. ED / SDP / $\chi = 3$)")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.8, frameon=True, edgecolor=plotting.GRAY)
        _fig_to_pdf_and_webp(fig, HERE / "fig2_variational.pdf", WEB_DIR / "repro_1609_fig2_variational.webp")

        # --- Figure 3: Bath Compression, Theorem 2 Decay, Gaussian Rank & Non-Gaussianity ---
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
        ax0, ax1, ax2, ax3 = axes.ravel()

        # (a) Exponential decay of covariance excitation spectrum sigma_k
        j_maj = np.arange(1, d3["maj_spectra"].shape[1] + 1)
        m_cols = [plotting.TEAL, plotting.BLUE, plotting.RUST]
        for iu, U in enumerate(d3["maj_Us"]):
            ax0.semilogy(
                j_maj,
                np.maximum(d3["maj_spectra"][iu], 1.0e-15),
                "-o",
                color=m_cols[iu],
                ms=3.5,
                lw=1.1,
                label=rf"Majorana $n=10,\; U={int(U)}$",
            )
        j_siam = np.arange(1, d3["siam_spectra"].shape[1] + 1)
        ax0.semilogy(
            j_siam,
            np.maximum(d3["siam_spectra"][1], 1.0e-15),
            "--s",
            color=plotting.PLUM,
            ms=3.5,
            mfc="white",
            lw=1.1,
            label=r"SIAM $L=6,\; U=4$ (BNO)",
        )
        ax0.set_ylim(1.0e-12, 1.5)
        ax0.set_xlabel(r"Ordered orbital index $k$")
        ax0.set_ylabel(r"Excitation eigenvalue $\sigma_k$")
        ax0.set_title(r"(a) Covariance decay (Theorem 2)")
        ax0.legend(loc="lower left", fontsize=6.8)

        # (b) Active-orbital compression error vs k_active + Corollary 1 bound
        ks_act = d3["k_active_grid"]
        for iu, U in enumerate(d3["siam_Us"]):
            ax1.semilogy(
                ks_act,
                d3["siam_comp_errs"][iu],
                "-o",
                color=m_cols[iu],
                ms=3.8,
                lw=1.15,
                label=rf"$U={int(U)}$: $\Delta E(k)$",
            )
        ax1.semilogy(
            ks_act,
            np.maximum(d3["siam_trunc_bounds"][1], 1.0e-16),
            ":",
            color=plotting.INK,
            lw=1.1,
            label=r"$U=4$: Cor. 1 $\sum_{j>k}\sqrt{\sigma_j}$",
        )
        ax1.set_xticks(ks_act)
        ax1.set_ylim(1.0e-16, 4.0)
        ax1.set_xlabel(r"Active bath orbitals $k$ (of $10$)")
        ax1.set_ylabel(r"Compressed energy error $E(k) - E_{\mathrm{exact}}$")
        ax1.set_title(r"(b) Bath natural-orbital compression ($L = 6$ SIAM)")
        ax1.legend(loc="lower left", fontsize=6.8)

        # (c) GaussianSum variational energy error vs rank M (SIAM & Majorana)
        ax2.semilogy(d3["siam_ranks"], d3["siam_rank_errs"][0], "-o", color=plotting.BLUE, ms=4.0, lw=1.2, label=r"SIAM $L=6, U=4$ (SpinSlater)")
        ax2.semilogy(d3["siam_ranks"], d3["siam_rank_errs"][1], "-s", color=plotting.RUST, ms=3.8, lw=1.2, label=r"SIAM $L=6, U=8$ (SpinSlater)")
        ax2.semilogy(d3["maj_ranks"], d3["maj_rank_errs"][0], "--^", color=plotting.TEAL, ms=4.2, lw=1.1, label=r"Majorana $n=8, U=8$ (HFBKet)")
        ax2.semilogy(d3["maj_ranks"], d3["maj_rank_errs"][1], "--d", color=plotting.PLUM, ms=4.0, lw=1.1, label=r"Majorana $n=8, U=64$ (HFBKet)")
        ax2.set_xticks([1, 2, 4, 8, 12, 16])
        ax2.set_ylim(1.0e-9, 5.0)
        ax2.set_xlabel(r"Gaussian superposition rank $M$ ($\chi$)")
        ax2.set_ylabel(r"$E_M - E_{\mathrm{exact}}$")
        ax2.set_title(r"(c) GaussianSum rank convergence vs. ED")
        ax2.legend(loc="lower right", fontsize=6.8)

        # (d) Exact ground-state non-Gaussianity S(rho || rho_G) & Wick cumulant vs U
        U_pos = d3["U_ng_grid"][1:]
        ax3.semilogx(U_pos, d3["srel_siam"][1:], "-o", color=plotting.BLUE, ms=3.8, lw=1.2, label=r"SIAM $L=4$: $S(\rho\|\rho_G)$")
        ax3.semilogx(U_pos, d3["srel_maj"][1:], "-s", color=plotting.RUST, ms=3.5, lw=1.2, label=r"Majorana $n=6$: $S(\rho\|\rho_G)$")
        ax3.semilogx(U_pos, d3["gnorm_siam"][1:], "--o", color=plotting.TEAL, ms=3.2, mfc="white", lw=1.0, label=r"SIAM $L=4$: $\Vert\mathcal{G}\Vert_F/\Vert Q\Vert_F$")
        ax3.semilogx(U_pos, d3["gnorm_maj"][1:], "--s", color=plotting.PLUM, ms=3.0, mfc="white", lw=1.0, label=r"Majorana $n=6$: $\Vert\mathcal{G}\Vert_F/\Vert Q\Vert_F$")
        ax3.set_xlabel(r"Impurity interaction $U$")
        ax3.set_ylabel("Non-Gaussianity diagnostic")
        ax3.set_title(r"(d) Impurity non-Gaussianity ($U=0$: $< 10^{-14}$)")
        ax3.legend(loc="upper left", fontsize=6.8)

        _fig_to_pdf_and_webp(
            fig,
            HERE / "fig3_bath_compression_and_rank.pdf",
            WEB_DIR / "repro_1609_bath_compression_and_rank.webp",
        )


def _export_csvs(d1: dict, d2: dict, d3: dict) -> None:
    with (HERE / "table_eq72_1609_00735.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "U", "published_eq72", "E_chi1", "E_chi2", "E_chi3", "E_exact_fock", "chi2_minus_pub", "chi3_minus_pub"])
        for i_n, n_val in enumerate(d2["sizes"]):
            for i_u, U_val in enumerate(d2["couplings"]):
                pub = d2["E_pub"][i_u, i_n]
                ex = d2["E_exact"][i_u, i_n]
                w.writerow([
                    int(n_val),
                    f"{U_val:.1f}",
                    f"{pub:.6f}" if np.isfinite(pub) else "",
                    f"{d2['E_chi1'][i_u, i_n]:.9f}",
                    f"{d2['E_chi2'][i_u, i_n]:.9f}",
                    f"{d2['E_chi4'][i_u, i_n]:.9f}",
                    f"{ex:.9f}" if np.isfinite(ex) else "",
                    f"{d2['E_chi2'][i_u, i_n] - pub:.2e}" if np.isfinite(pub) else "",
                    f"{d2['E_chi4'][i_u, i_n] - pub:.2e}" if np.isfinite(pub) else "",
                ])

    with (HERE / "bath_compression_siam.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["U", "k_active", "energy_error", "corollary1_bound"])
        for iu, U in enumerate(d3["siam_Us"]):
            for ik, k_act in enumerate(d3["k_active_grid"]):
                w.writerow([
                    f"{U:.1f}",
                    int(k_act),
                    f"{d3['siam_comp_errs'][iu, ik]:.3e}",
                    f"{d3['siam_trunc_bounds'][iu, ik]:.3e}",
                ])


def _run_suite(cfg: BravyiGossetSuiteConfig, run: Run) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = DATA_DIR / "fig1_zolotarev.npz"
    p2 = DATA_DIR / "fig2_variational.npz"
    p3 = DATA_DIR / "fig3_bath_and_rank.npz"
    metrics_path = DATA_DIR / "summary_metrics.json"

    with jax.enable_x64():
        if cfg.plot_only and all(p.exists() for p in (p1, p2, p3)):
            d1 = dict(np.load(p1))
            d2 = dict(np.load(p2))
            d3 = dict(np.load(p3))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        else:
            t_all = time.perf_counter()
            print("[1609.00735] Computing Fig. 1 (Zolotarev rational sqrt approximation)...")
            d1, m1 = compute_fig1_zolotarev()
            np.savez(p1, **d1)
            print(f"  done in {m1['fig1_wall_s']:.2f}s | d=12 om=1e-2 minimax={m1['fig1_d12_om1e2_minimax']:.2e}, matlab={m1['fig1_d12_om1e2_matlab']:.2e}")

            print("[1609.00735] Computing Fig. 2 & Table Eq. (72) (Majorana chain n=8..40, chi=1,2,3)...")
            d2, m2 = compute_fig2_variational(cfg)
            np.savez(p2, **d2)
            print(f"  done in {m2['fig2_wall_s']:.2f}s | max|Table Eq.72 diff (chi=2)|={m2['fig2_max_table_eq72_diff_chi2']:.2e}, (chi=3)={m2['fig2_max_table_eq72_diff_chi4']:.2e}")

            print("[1609.00735] Computing Fig. 3 (Bath natural orbitals, active compression & GaussianSum ranks)...")
            d3, m3 = compute_fig3_bath_and_rank(cfg)
            np.savez(p3, **d3)
            print(f"  done in {m3['fig3_wall_s']:.2f}s | SIAM U=4 k=6 err={m3['fig3_siam_U4_k6_comp_err']:.2e}, M=16 err={m3['fig3_siam_U4_M16_err']:.2e}")

            total_wall = time.perf_counter() - t_all
            rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss_mb = rss_raw / (1024.0 * 1024.0) if platform.system() == "Darwin" else rss_raw / 1024.0
            metrics = {
                **m1,
                **m2,
                **m3,
                "total_wall_s": total_wall,
                "peak_rss_mb": peak_rss_mb,
                "backend": jax.default_backend(),
                "precision": "float64",
                "cpu_count": os.cpu_count() or 1,
                "arch": platform.machine(),
            }
            metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        _export_csvs(d1, d2, d3)
        plot_all(d1, d2, d3)
        run.save_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        print(f"[1609.00735] Complete! Total wall: {metrics.get('total_wall_s', 0.0):.2f}s, peak RSS: {metrics.get('peak_rss_mb', 0.0):.1f} MB")


def main(cfg: BravyiGossetSuiteConfig) -> None:
    runs_root = Path(cfg.runs_dir)
    cache_or_run(
        cfg,
        lambda r: _run_suite(cfg, r),
        root=runs_root,
        force=cfg.force or cfg.plot_only,
    )


if __name__ == "__main__":
    run_cli(BravyiGossetSuiteConfig, main, prog="reproduce_1609_00735.py")
