"""Reproduce all 12 numerical figures (Figs. 5, 7–17) and Table I of Bourassa et al. (arXiv:2103.05530).

Paper:
    J. E. Bourassa, N. Quesada, I. Tzitrin, A. Szava, T. Isacsson, J. Izaac,
    K. K. Sabapathy, G. Dauphinais, and I. Dhand,
    "Fast simulation of bosonic qubits via Gaussian functions in phase space,"
    PRX Quantum 2, 040315 (2021), arXiv:2103.05530.

Builds linear combinations of Gaussians (LCG) bosonic states, Gaussian CPTP channels,
homodyne conditional dynamics, Algorithm 1 rejection sampling, and exact Fourier-convolved
GKP Pauli readout on top of `gaussianx.gaussian.wigner` and `gaussianx.models.bosonic_codes`,
plus `qutip.wigner` for Fock-cutoff reference comparisons.

Run locally (M1 Ultra CPU, cached under data_2103/):
    OMP_NUM_THREADS=2 PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2103_05530.py

Run higher-statistics / finer-grid sweep (--cluster):
    PYTHONPATH=src python benchmarks/lcgs_boson/reproduce_2103_05530.py --cluster
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import qutip
from scipy.linalg import expm

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.gaussian import wigner as gx_wigner
from gaussianx.models import bosonic_codes as bc
from gaussianx.plotting import savefig

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_2103"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dimension names of the cached arrays. A Wigner function is stored as W[p, q]; where one
# grid serves both axes it is stored along "q". Arrays left out are scalars.
_PAULI_STATS = tuple(f"{pauli}_{stat}" for pauli in ("X", "Z", "Ym", "Yp") for stat in ("mean", "std"))
DIMS = {
    "fig5_fock_infidelity": {"rs": ("rs",), **{f"n{n}": ("rs",) for n in (1, 2, 3)}},
    "fig7_cat_bs_fock50": {
        "p_grid": ("p_grid",),
        **{f"q_{i}": (f"q_{i}",) for i in range(3)},
        **{f"W_{kind}_{i}": ("p_grid", f"q_{i}") for kind in ("lcg", "fock") for i in range(3)},
    },
    "fig8_gkp_teleport_fock50": {"grid_u": ("q",), "W_lcg": ("p", "q"), "W_fock": ("p", "q")},
    "fig9_wigner_states": {"grid": ("q",), **{f"W_{state}": ("p", "q") for state in ("gkp", "cat", "fock")}},
    "fig10_homodyne_sampling": {
        "xs": ("xs",),
        **{f"{state}_{quad}_samp": ("sample",) for state in ("cat", "gkp") for quad in "qp"},
        **{f"{state}_{quad}_pdf": ("xs",) for state in ("cat", "gkp") for quad in "qp"},
    },
    "fig11_mb_squeezing": {
        "r_targets": ("r_targets",),
        **{f"S_{kind}_{i}": ("quadrature", "quadrature_2") for kind in ("id", "avg", "ss") for i in range(3)},
        **{f"mu_ss_{i}": ("quadrature",) for i in range(3)},
    },
    "fig12_fig13_table1_pgate": {
        "grid_u": ("q",),
        "u_marg": ("u_marg",),
        **{f"W_{panel}": ("p", "q") for panel in "abcd"},
        **{f"pdf_{quad}_{panel}": ("u_marg",) for quad in ("qm", "qp") for panel in "abd"},
    },
    "fig14_gkp_teleport_contours": {
        "losses": ("losses",),
        "sq_dbs": ("sq_dbs",),
        **{f"{stat}_{pauli}": ("sq_dbs", "losses") for stat in ("mean", "std") for pauli in "xz"},
    },
    "fig15_tgate_wigner": {"grid_u": ("q",), **{f"W_{panel}": ("p", "q") for panel in "abc"}},
    "fig16_tgate_magic_sweep": {"dbs": ("dbs",), **{name: ("dbs",) for name in _PAULI_STATS}},
    "fig17_tgate_loss": {"losses": ("losses",), **{name: ("losses",) for name in _PAULI_STATS}},
}


# ---------------------------------------------------------------------------
# Symplectic & Gaussian CPTP primitives (hbar = 1 unless specified)
# ---------------------------------------------------------------------------


def db_to_r(db: float) -> float:
    """Convert Gaussian squeezing in dB to squeezing amplitude r: 10 log10(e^{2r}) = dB."""
    return float(db) * math.log(10.0) / 20.0


# ---------------------------------------------------------------------------
# Exact Fock-basis utilities (for Figs. 7 and 8 cutoff=50 comparison)
# ---------------------------------------------------------------------------


def _ho_psi_all(D: int, qs: np.ndarray) -> np.ndarray:
    """Normalized 1D harmonic oscillator eigenstates psi_n(q) (n=0..D-1, hbar=1)."""
    qs = np.asarray(qs, dtype=np.float64)
    out = np.zeros((D, len(qs)), dtype=np.float64)
    out[0] = (math.pi ** -0.25) * np.exp(-0.5 * qs**2)
    if D > 1:
        out[1] = math.sqrt(2.0) * qs * out[0]
    for n in range(1, D - 1):
        out[n + 1] = (math.sqrt(2.0) * qs * out[n] - math.sqrt(n) * out[n - 1]) / math.sqrt(n + 1)
    return out


def _loss_kraus_fock(D: int, eta: float, k_max: int = 12) -> list[np.ndarray]:
    Ks = []
    for k in range(min(D, k_max)):
        K = np.zeros((D, D), dtype=np.complex128)
        for n in range(k, D):
            K[n - k, n] = math.exp(
                0.5
                * (
                    math.lgamma(n + 1)
                    - math.lgamma(k + 1)
                    - math.lgamma(n - k + 1)
                    + (n - k) * math.log(eta)
                    + k * math.log(max(1.0 - eta, 1e-300))
                )
            )
        Ks.append(K)
    return Ks


def _apply_bs_fock(psi_2d: np.ndarray, theta: float, phi: float = 0.0) -> np.ndarray:
    D = psi_2d.shape[0]
    out = np.zeros_like(psi_2d)
    for N in range(2 * D - 1):
        kv = np.arange(N, dtype=np.float64)
        off = np.sqrt((kv + 1.0) * (N - kv))
        H_N = np.zeros((N + 1, N + 1), dtype=np.complex128)
        H_N[np.arange(1, N + 1), np.arange(N)] = theta * np.exp(1j * phi) * off
        H_N[np.arange(N), np.arange(1, N + 1)] = -theta * np.exp(-1j * phi) * off
        U_N = expm(H_N)
        lo = max(0, N - (D - 1))
        hi = min(N, D - 1) + 1
        n1 = np.arange(lo, hi)
        out[n1, N - n1] = U_N[lo:hi, lo:hi] @ psi_2d[n1, N - n1]
    return out


# ---------------------------------------------------------------------------
# Figure 5: Fock-state Gaussian approximation infidelity
# ---------------------------------------------------------------------------


def run_fig5(force: bool = False):
    cache = DATA_DIR / "fig5_fock_infidelity.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 5 (Fock-state LCG approximation infidelity)...")
        rs = np.geomspace(1e-2, 0.5, 25)
        infid = {}
        for n in (1, 2, 3):
            vals = []
            for r in rs:
                c, _, Sigmas = gx_wigner.fock_lcg_params(n, r=float(r))
                # Thermal state with Sigma = 0.5*(1+x)/(1-x) I has <n|rho_th|n> = (1-x) x^n
                # where x = (2*Sigma_00 - 1) / (2*Sigma_00 + 1)
                s_diag = np.asarray(Sigmas)[:, 0, 0]
                x = (2.0 * s_diag - 1.0) / (2.0 * s_diag + 1.0)
                F = float(np.sum(np.asarray(c) * (1.0 - x) * (x**n)))
                vals.append(1.0 - F)
            infid[f"n{n}"] = np.asarray(vals, dtype=np.float64)
        # Cross-check n=1 fidelity at r=0.1 via gaussianx.gaussian.wigner.pair_overlap_dense
        c1, mu1, S1 = gx_wigner.fock_lcg_params(1, r=0.1)
        # Exact Fock |1><1| is limit r->0 of fock_lcg_params(1, r=1e-5)
        c_ref, mu_ref, S_ref = gx_wigner.fock_lcg_params(1, r=1e-5)
        F_overlap = 0.0
        for i in range(2):
            for j in range(2):
                ov = gx_wigner.pair_overlap_dense(mu1[i], S1[i], mu_ref[j], S_ref[j], hilbert_schmidt=True)
                F_overlap += float(c1[i] * c_ref[j] * np.real(ov))
        data = {"rs": rs, **infid, "F_n1_r01_overlap_check": np.array(F_overlap)}
        write_arrays(cache, data, DIMS["fig5_fock_infidelity"])

    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        plotting.box_spines(ax)
        ax.loglog(data["rs"], data["n1"], "+", color="#1f77b4", ms=8.5, mew=1.4, label=r"$n=1$")
        ax.loglog(data["rs"], data["n2"], "x", color="#ff7f0e", ms=7.0, mew=1.4, label=r"$n=2$")
        ax.loglog(data["rs"], data["n3"], ".", color="#2ca02c", ms=7.0, label=r"$n=3$")
        ax.set_xlabel(r"Squeezing parameter $r$", fontsize=11.5)
        ax.set_ylabel(r"Infidelity $1 - F$", fontsize=11.5)
        ax.set_xlim(8.2e-3, 0.62)
        ax.set_ylim(6.0e-5, 1.5)
        ax.tick_params(which="both", direction="out", top=True, right=True, length=4.5)
        ax.tick_params(which="minor", length=2.8)
        ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=10.5)
        savefig(fig, HERE / "fig5_2103_fock_infidelity.pdf")
        plt.close(fig)
    print(
        f"  Fig. 5: 1-F(r=0.01) = ({data['n1'][0]:.2e}, {data['n2'][0]:.2e}, {data['n3'][0]:.2e}), "
        f"pair_overlap check F(n=1,r=0.1)={float(data['F_n1_r01_overlap_check']):.6f}"
    )


# ---------------------------------------------------------------------------
# Figure 7: Two cat states through a lossy 50:50 beam-splitter (Fock-50 vs LCG)
# ---------------------------------------------------------------------------


def run_fig7(force: bool = False):
    cache = DATA_DIR / "fig7_cat_bs_fock50.nc"
    alphas = [2.0, 4.0, 6.0]
    eta = 0.99
    D = 50
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 7 (Two cat states through lossy 50:50 BS, Fock-50 vs LCG)...")
        p_grid = np.linspace(-2.0, 2.0, 121)
        BS = gx_wigner.beamsplitter_symplectic(0.25 * math.pi, 0.0)
        X_l, Y_l = gx_wigner.loss_channel(eta)
        Ks = _loss_kraus_fock(D, eta, k_max=15)
        out = {"p_grid": p_grid}
        for idx, alpha in enumerate(alphas):
            q_max = 3.0 * alpha
            q_grid = np.linspace(-q_max, q_max, 141)
            out[f"q_{idx}"] = q_grid

            # LCG simulation via gaussianx.gaussian.wigner
            c1, mu1, S1 = gx_wigner.cat_lcg_params(alpha, parity=1)
            c12, mu12, S12 = gx_wigner.lcg_kron(c1, mu1, S1, c1, mu1, S1)
            mu_bs, S_bs = gx_wigner.gaussian_cptp_channel(mu12, S12, BS, jnp.zeros((4, 4)))
            # Partial trace over mode 2 -> drop indices (2, 3), then apply 1% pure loss on mode 1
            mu_m1, S_m1 = gx_wigner.gaussian_cptp_channel(mu_bs[:, :2], S_bs[:2, :2], X_l, Y_l)
            W_lcg = np.asarray(gx_wigner.wigner_grid_eval(q_grid, p_grid, c12, mu_m1, S_m1, chunk_size=2048))
            out[f"W_lcg_{idx}"] = W_lcg

            # Exact Fock simulation with cutoff D=50
            ns = np.arange(D, dtype=np.float64)
            coh = np.exp(-0.5 * alpha**2 + ns * math.log(alpha) - 0.5 * np.array([math.lgamma(n + 1) for n in ns]))
            cat_f = (coh + ((-1.0) ** ns) * coh) / math.sqrt(2.0 * (1.0 + math.exp(-2.0 * alpha**2)))
            psi_bs = _apply_bs_fock(np.outer(cat_f, cat_f).astype(np.complex128), 0.25 * math.pi, 0.0)
            rho1 = psi_bs @ psi_bs.conj().T
            rho1_l = sum(K @ rho1 @ K.conj().T for K in Ks)
            W_fock = qutip.wigner(qutip.Qobj(rho1_l), q_grid, p_grid, g=math.sqrt(2.0))
            out[f"W_fock_{idx}"] = W_fock
            out[f"tr_fock_{idx}"] = np.array(float(np.real(np.trace(rho1_l))))
        data = out
        write_arrays(cache, data, DIMS["fig7_cat_bs_fock50"])

    with plotting.style():
        fig, axes = plt.subplots(
            2, 3, figsize=(11.2, 6.8), constrained_layout=False, gridspec_kw={"wspace": 0.24, "hspace": 0.22}
        )
        for ax in np.ravel(axes):
            plotting.box_spines(ax)
        p_grid = data["p_grid"]
        for col, alpha in enumerate(alphas):
            q_grid = data[f"q_{col}"]
            im_top = axes[0, col].imshow(
                np.clip(data[f"W_fock_{col}"], 0.0, 0.30),
                origin="lower",
                extent=[q_grid[0], q_grid[-1], p_grid[0], p_grid[-1]],
                aspect="auto",
                cmap="Blues",
                vmin=0.0,
                vmax=0.30,
                interpolation="bilinear",
            )
            im_bot = axes[1, col].imshow(
                np.clip(data[f"W_lcg_{col}"], 0.0, 0.30),
                origin="lower",
                extent=[q_grid[0], q_grid[-1], p_grid[0], p_grid[-1]],
                aspect="auto",
                cmap="Blues",
                vmin=0.0,
                vmax=0.30,
                interpolation="bilinear",
            )
            axes[0, col].set_title(rf"$\alpha = {int(alpha)}$", fontsize=12.5, pad=6)
            axes[1, col].set_xlabel(r"q (units of $\sqrt{\hbar}$)", fontsize=11)
        axes[0, 0].set_ylabel(r"p (units of $\sqrt{\hbar}$)", fontsize=11)
        axes[1, 0].set_ylabel(r"p (units of $\sqrt{\hbar}$)", fontsize=11)

        cax_top = fig.add_axes([0.925, 0.535, 0.014, 0.345])
        cb_top = fig.colorbar(im_top, cax=cax_top)
        cb_top.set_label("Wigner, Fock with cutoff\nof 50 photons", fontsize=11.5, labelpad=8)
        cax_bot = fig.add_axes([0.925, 0.11, 0.014, 0.345])
        cb_bot = fig.colorbar(im_bot, cax=cax_bot)
        cb_bot.set_label("Wigner, Linear combination\nof Gaussians", fontsize=11.5, labelpad=8)
        savefig(fig, HERE / "fig7_2103_cat_bs_fock50.pdf")
        plt.close(fig)
    print(
        "  Fig. 7: Fock-50 Tr = "
        + ", ".join(f"{float(data[f'tr_fock_{i}']):.4f}" for i in range(3))
        + " | LCG W(0,0) = "
        + ", ".join(f"{float(data[f'W_lcg_{i}'][60, 70]):.4f}" for i in range(3))
    )


# ---------------------------------------------------------------------------
# Figure 8: 20 dB GKP |+^eps> teleported onto 15 dB squeezed state (Fock-50 vs LCG)
# ---------------------------------------------------------------------------


def run_fig8(force: bool = False):
    cache = DATA_DIR / "fig8_gkp_teleport_fock50.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 8 (20 dB GKP teleportation onto 15 dB squeezed state, Fock-50 vs LCG)...")
        grid_u = np.linspace(-5.0, 5.0, 201)
        grid_q = grid_u * math.sqrt(math.pi)

        # LCG backend
        c_g, mu_g, S_g = gx_wigner.gkp_lcg_params(
            math.sqrt(0.01), n_peaks=30, theta=0.5 * math.pi, phi=0.0, weight_tol=1e-10
        )
        r15 = db_to_r(15.0)
        S_sq = gx_wigner.squeezed_vacuum_cov(r15, math.pi)  # p-squeezed
        c2, mu2, S2 = gx_wigner.lcg_kron(c_g, mu_g, S_g, jnp.array([1.0]), jnp.zeros((1, 2)), S_sq)
        mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, gx_wigner.cz_symplectic(1.0), jnp.zeros((4, 4)))
        X_l, Y_l = gx_wigner.loss_channel([0.99, 0.99])
        mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, X_l, Y_l)
        c_out, mu_out, S_out, _ = gx_wigner.homodyne_conditional(0.0, c2, mu2, S2, 1, keep_indices=[2, 3])
        # Rescaled Wigner pi * W(sqrt(pi)*u, sqrt(pi)*v) matching published colorbar (~0.52)
        W_lcg = math.pi * np.asarray(gx_wigner.wigner_grid_eval(grid_q, grid_q, c_out, mu_out, S_out, chunk_size=2048))

        # Fock-50 backend (using SF BS-S-BS CZ decomposition)
        D = 50
        a = np.diag(np.sqrt(np.arange(1, D, dtype=np.float64)), k=1).astype(np.complex128)
        ad = a.conj().T
        sq_fock = np.zeros(D, dtype=np.complex128)
        for k in range(D // 2):
            n = 2 * k
            sq_fock[n] = math.exp(
                -0.5 * math.log(math.cosh(r15))
                + k * math.log(math.tanh(r15))
                + 0.5 * math.lgamma(2 * k + 1)
                - k * math.log(2.0)
                - math.lgamma(k + 1)
            )
        ts = np.arange(-15, 16) * math.sqrt(math.pi)
        gkp_fock = np.exp(-0.01 * np.arange(D)) * np.sum(_ho_psi_all(D, ts), axis=1)
        gkp_fock /= np.linalg.norm(gkp_fock)
        r_cz = math.asinh(-0.5)
        th_cz = 0.5 * math.atan2(1.0 / math.cosh(r_cz), math.tanh(r_cz))
        S_op = expm(0.5 * r_cz * (a @ a - ad @ ad))
        psi_b1 = _apply_bs_fock(np.outer(gkp_fock, sq_fock), th_cz - 0.5 * math.pi, 0.5 * math.pi)
        psi_cz = _apply_bs_fock(S_op @ psi_b1 @ S_op.T, th_cz, 0.5 * math.pi)
        bra_p0 = ((-1j) ** np.arange(D)) * _ho_psi_all(D, np.array([0.0]))[:, 0]
        Ks = _loss_kraus_fock(D, 0.99, k_max=10)
        rho_out = np.zeros((D, D), dtype=np.complex128)
        for K0 in Ks:
            phi1 = (bra_p0 @ K0) @ psi_cz
            for K1 in Ks:
                u1 = K1 @ phi1
                rho_out += np.outer(u1, u1.conj())
        rho_out /= np.real(np.trace(rho_out))
        W_fock = math.pi * qutip.wigner(qutip.Qobj(rho_out), grid_q, grid_q, g=math.sqrt(2.0))
        data = {"grid_u": grid_u, "W_lcg": W_lcg, "W_fock": W_fock}
        write_arrays(cache, data, DIMS["fig8_gkp_teleport_fock50"])

    vmax = float(np.max(np.abs(data["W_lcg"])))
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(5.4, 8.8), constrained_layout=False, gridspec_kw={"hspace": 0.14})
        for ax in axes:
            plotting.box_spines(ax)
        u = data["grid_u"]
        im_top = axes[0].imshow(
            data["W_fock"],
            origin="lower",
            extent=[u[0], u[-1], u[0], u[-1]],
            aspect="equal",
            cmap="RdBu",
            vmin=-vmax,
            vmax=vmax,
            interpolation="bilinear",
        )
        axes[0].set_title(r"$\epsilon = 0.01$ (20 dB)", fontsize=13, pad=6)
        axes[0].set_ylabel(r"p (units of $\sqrt{\hbar\pi}$)", fontsize=11.5)
        cb0 = fig.colorbar(im_top, ax=axes[0], fraction=0.046, pad=0.04)
        cb0.set_label("Wigner, Fock with cutoff\nof 50 photons", fontsize=11.5, labelpad=8)

        im_bot = axes[1].imshow(
            data["W_lcg"],
            origin="lower",
            extent=[u[0], u[-1], u[0], u[-1]],
            aspect="equal",
            cmap="RdBu",
            vmin=-vmax,
            vmax=vmax,
            interpolation="bilinear",
        )
        axes[1].set_xlabel(r"q (units of $\sqrt{\hbar\pi}$)", fontsize=11.5)
        axes[1].set_ylabel(r"p (units of $\sqrt{\hbar\pi}$)", fontsize=11.5)
        cb1 = fig.colorbar(im_bot, ax=axes[1], fraction=0.046, pad=0.04)
        cb1.set_label("Wigner, Linear combination\nof Gaussians", fontsize=11.5, labelpad=8)
        savefig(fig, HERE / "fig8_2103_gkp_teleport_fock50.pdf")
        plt.close(fig)
    print(f"  Fig. 8: pi*W_lcg(0,0) = {float(data['W_lcg'][100, 100]):.4f}, pi*W_fock(0,0) = {float(data['W_fock'][100, 100]):.4f}")


# ---------------------------------------------------------------------------
# Figure 9: Wigner functions for GKP, cat, and single-photon Fock states
# ---------------------------------------------------------------------------


def run_fig9(force: bool = False):
    cache = DATA_DIR / "fig9_wigner_states.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 9 (Wigner functions: GKP, cat, single-photon Fock)...")
        grid = np.linspace(-5.0, 5.0, 201)
        c_g, mu_g, S_g = gx_wigner.gkp_lcg_params(math.sqrt(0.1), n_peaks=12, theta=0.0, phi=0.0)
        c_c, mu_c, S_c = gx_wigner.cat_lcg_params(2.0, parity=1)
        c_f, mu_f, S_f = gx_wigner.fock_lcg_params(1, r=0.05)
        W_gkp = np.asarray(gx_wigner.wigner_grid_eval(grid, grid, c_g, mu_g, S_g, chunk_size=2048))
        W_cat = np.asarray(gx_wigner.wigner_grid_eval(grid, grid, c_c, mu_c, S_c, chunk_size=2048))
        W_fock = np.asarray(gx_wigner.wigner_grid_eval(grid, grid, c_f, mu_f, S_f, chunk_size=2048))
        data = {"grid": grid, "W_gkp": W_gkp, "W_cat": W_cat, "W_fock": W_fock}
        write_arrays(cache, data, DIMS["fig9_wigner_states"])

    vmax = 1.0 / math.pi
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), constrained_layout=False, gridspec_kw={"wspace": 0.15})
        for ax in axes:
            plotting.box_spines(ax)
        g = data["grid"]
        panels = [
            (data["W_gkp"], r"(a) $|0^\epsilon\rangle_{GKP}$, $\epsilon = 0.1$ (10 dB)"),
            (data["W_cat"], r"(b) $|0^\alpha\rangle_{cat}$, $\alpha = 2$"),
            (data["W_fock"], r"(c) Single photon"),
        ]
        for ax, (W, title) in zip(axes, panels):
            im = ax.imshow(
                W,
                origin="lower",
                extent=[g[0], g[-1], g[0], g[-1]],
                aspect="equal",
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            ax.set_title(title, fontsize=11.5, pad=6)
            ax.set_xlabel(r"q (units of $\sqrt{\hbar}$)", fontsize=10.5)
        axes[0].set_ylabel(r"p (units of $\sqrt{\hbar}$)", fontsize=10.5)
        cax = fig.add_axes([0.92, 0.145, 0.014, 0.715])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Wigner function", fontsize=11, labelpad=8)
        savefig(fig, HERE / "fig9_2103_wigner_states.pdf")
        plt.close(fig)
    print(
        f"  Fig. 9: W_gkp(0,0)={float(data['W_gkp'][100,100]):.4f}, "
        f"W_cat(0,0)={float(data['W_cat'][100,100]):.4f}, W_1ph(0,0)={float(data['W_fock'][100,100]):.4f}"
    )


# ---------------------------------------------------------------------------
# Figure 10: 2000 homodyne samples via Algorithm 1 (Cat & GKP)
# ---------------------------------------------------------------------------


def run_fig10(force: bool = False):
    cache = DATA_DIR / "fig10_homodyne_sampling.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 10 (2000 homodyne samples via Algorithm 1 for Cat & GKP)...")
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(202103), 4)
        n_samp = 2000
        xs = np.linspace(-6.0, 6.0, 601)

        # Cat |0^alpha>, alpha=2 (q, p in units of sqrt(hbar))
        c_c, mu_c, S_c = gx_wigner.cat_lcg_params(2.0, parity=1)
        cat_q_samp = np.asarray(gx_wigner.sample_homodyne_1d(k1, c_c, mu_c, S_c, quadrature="q", n_samples=n_samp))
        cat_p_samp = np.asarray(gx_wigner.sample_homodyne_1d(k2, c_c, mu_c, S_c, quadrature="p", n_samples=n_samp))
        cat_q_pdf = np.asarray(gx_wigner.homodyne_marginal(xs, c_c, mu_c, S_c, 0))
        cat_p_pdf = np.asarray(gx_wigner.homodyne_marginal(xs, c_c, mu_c, S_c, 1))

        # GKP |0^eps>, eps=0.1 (q, p in units of sqrt(hbar*pi) -> normalize density wrt tilde_q = q/sqrt(pi))
        c_g, mu_g, S_g = gx_wigner.gkp_lcg_params(math.sqrt(0.1), n_peaks=12, theta=0.0, phi=0.0)
        gkp_q_samp = (
            np.asarray(gx_wigner.sample_homodyne_1d(k3, c_g, mu_g, S_g, quadrature="q", n_samples=n_samp))
            / math.sqrt(math.pi)
        )
        gkp_p_samp = (
            np.asarray(gx_wigner.sample_homodyne_1d(k4, c_g, mu_g, S_g, quadrature="p", n_samples=n_samp))
            / math.sqrt(math.pi)
        )
        gkp_q_pdf = math.sqrt(math.pi) * np.asarray(gx_wigner.homodyne_marginal(xs * math.sqrt(math.pi), c_g, mu_g, S_g, 0))
        gkp_p_pdf = math.sqrt(math.pi) * np.asarray(gx_wigner.homodyne_marginal(xs * math.sqrt(math.pi), c_g, mu_g, S_g, 1))

        data = {
            "xs": xs,
            "cat_q_samp": cat_q_samp,
            "cat_p_samp": cat_p_samp,
            "cat_q_pdf": cat_q_pdf,
            "cat_p_pdf": cat_p_pdf,
            "gkp_q_samp": gkp_q_samp,
            "gkp_p_samp": gkp_p_samp,
            "gkp_q_pdf": gkp_q_pdf,
            "gkp_p_pdf": gkp_p_pdf,
        }
        write_arrays(cache, data, DIMS["fig10_homodyne_sampling"])

    with plotting.style():
        fig, axes = plt.subplots(
            2, 2, figsize=(9.6, 8.0), constrained_layout=False, gridspec_kw={"wspace": 0.22, "hspace": 0.52}
        )
        for ax in np.ravel(axes):
            plotting.box_spines(ax)
        xs = data["xs"]
        # Top row: Cat
        axes[0, 0].hist(data["cat_q_samp"], bins=100, range=(-6, 6), density=True, color="#6495ED", label="Samples")
        axes[0, 0].plot(xs, data["cat_q_pdf"], "--", color="#d62728", lw=1.6, label="Ideal")
        axes[0, 0].set_xlabel(r"q (units of $\sqrt{\hbar}$)")
        axes[0, 0].set_ylabel("pdf(q)")

        axes[0, 1].hist(data["cat_p_samp"], bins=100, range=(-6, 6), density=True, color="#6495ED", label="Samples")
        axes[0, 1].plot(xs, data["cat_p_pdf"], "--", color="#d62728", lw=1.6, label="Ideal")
        axes[0, 1].set_xlabel(r"p (units of $\sqrt{\hbar}$)")
        axes[0, 1].set_ylabel("pdf(p)")
        axes[0, 1].legend(loc="upper right", frameon=True, edgecolor="#cccccc")

        # Bottom row: GKP
        axes[1, 0].hist(data["gkp_q_samp"], bins=120, range=(-6, 6), density=True, color="#6495ED", label="Samples")
        axes[1, 0].plot(xs, data["gkp_q_pdf"], "--", color="#d62728", lw=1.6, label="Ideal")
        axes[1, 0].set_xlabel(r"q (units of $\sqrt{\hbar\pi}$)")
        axes[1, 0].set_ylabel("pdf(q)")

        axes[1, 1].hist(data["gkp_p_samp"], bins=120, range=(-6, 6), density=True, color="#6495ED", label="Samples")
        axes[1, 1].plot(xs, data["gkp_p_pdf"], "--", color="#d62728", lw=1.6, label="Ideal")
        axes[1, 1].set_xlabel(r"p (units of $\sqrt{\hbar\pi}$)")
        axes[1, 1].set_ylabel("pdf(p)")
        axes[1, 1].legend(loc="upper right", frameon=True, edgecolor="#cccccc")

        fig.text(0.50, 0.945, r"$|0^\alpha\rangle_{cat}$, $\alpha = 2$", ha="center", va="center", fontsize=13.5)
        fig.text(0.50, 0.468, r"$|0^\epsilon\rangle_{GKP}$, $\epsilon = 0.1$ (10 dB)", ha="center", va="center", fontsize=13.5)
        savefig(fig, HERE / "fig10_2103_homodyne_sampling.pdf")
        plt.close(fig)
    print(
        f"  Fig. 10: cat peak pdf(q)={float(data['cat_q_pdf'].max()):.3f}, pdf(p)={float(data['cat_p_pdf'].max()):.3f} | "
        f"GKP peak pdf(q)={float(data['gkp_q_pdf'].max()):.3f}, pdf(p)={float(data['gkp_p_pdf'].max()):.3f}"
    )


# ---------------------------------------------------------------------------
# Figure 11: Measurement-based squeezing on vacuum (Ideal vs Avg vs Single-shot)
# ---------------------------------------------------------------------------


def run_fig11(force: bool = False):
    cache = DATA_DIR / "fig11_mb_squeezing.nc"
    r_targets = [0.3, 1.0, 2.0]
    r_anc = 1.2
    eta_det = 0.99
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 11 (Measurement-based squeezing on vacuum: ideal vs avg vs single-shot)...")
        rng = np.random.default_rng(16)
        out = {"r_targets": np.array(r_targets)}
        for idx, r_t in enumerate(r_targets):
            # Ideal squeezed vacuum
            S_id = np.asarray(gx_wigner.squeezed_vacuum_cov(r_t, 0.0))
            # Average MB squeezing CPTP map
            X_avg, Y_avg = bc.mbsq_avg_cptp(r_t, r_anc, eta_det=eta_det, quadrature="q")
            _, S_avg = gx_wigner.gaussian_cptp_channel(jnp.zeros((1, 2)), 0.5 * jnp.eye(2), X_avg, Y_avg)
            S_avg = np.asarray(S_avg)
            # Single-shot exact 2-mode circuit (vacuum + q-squeezed ancilla -> BS -> loss -> p-homodyne -> feedforward)
            c_th = math.exp(-r_t)
            th = math.acos(c_th)
            t_th = math.tan(th)
            BS = gx_wigner.beamsplitter_symplectic(th, 0.0)
            S_anc = np.asarray(gx_wigner.squeezed_vacuum_cov(r_anc, 0.0))
            S_in = np.block([[0.5 * np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), S_anc]])
            _, S_bs = gx_wigner.gaussian_cptp_channel(jnp.zeros((1, 4)), S_in, BS, jnp.zeros((4, 4)))
            X_d, Y_d = gx_wigner.loss_channel([1.0, eta_det])
            _, S_l = gx_wigner.gaussian_cptp_channel(jnp.zeros((1, 4)), S_bs, X_d, Y_d)
            S_l = np.asarray(S_l)
            # Sample p_M on mode 1 (index 3) from N(0, S_l[3, 3])
            p_M = float(rng.normal(0.0, math.sqrt(S_l[3, 3])))
            _, mu_ss, S_ss, _ = gx_wigner.homodyne_conditional(
                p_M, jnp.array([1.0]), jnp.zeros((1, 4)), S_l, 3, keep_indices=[0, 1]
            )
            mu_ss = np.asarray(mu_ss).copy()
            S_ss = np.asarray(S_ss)
            mu_ss[0, 1] += p_M * t_th / math.sqrt(eta_det)
            # Verify law of total variance analytically: S_ss[1,1] + (gain_p + tan(th)/sqrt(eta))^2 * S_pp == S_avg[1,1]
            ff_coeff = S_l[1, 3] / S_l[3, 3] + t_th / math.sqrt(eta_det)
            tot_var_err = abs(S_ss[1, 1] + (ff_coeff**2) * S_l[3, 3] - S_avg[1, 1])
            out[f"S_id_{idx}"] = S_id
            out[f"S_avg_{idx}"] = S_avg
            out[f"S_ss_{idx}"] = S_ss
            out[f"mu_ss_{idx}"] = mu_ss[0]
            out[f"tot_var_err_{idx}"] = np.array(tot_var_err)
        data = out
        write_arrays(cache, data, DIMS["fig11_mb_squeezing"])

    lims = [1.7, 5.5, 11.3]
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.15), constrained_layout=False, gridspec_kw={"wspace": 0.28})
        for ax in axes:
            plotting.box_spines(ax)
        for idx, (ax, r_t, lim) in enumerate(zip(axes, r_targets, lims)):
            S_id = data[f"S_id_{idx}"]
            S_avg = data[f"S_avg_{idx}"]
            S_ss = data[f"S_ss_{idx}"]
            mu_ss = data[f"mu_ss_{idx}"]
            # Semi-axes sqrt(2 * Sigma / hbar) match 1/e Wigner contour (= e^{+-r} for ideal)
            e_id = mpatches.Ellipse(
                (0.0, 0.0),
                2.0 * math.sqrt(2.0 * S_id[0, 0]),
                2.0 * math.sqrt(2.0 * S_id[1, 1]),
                facecolor="none",
                edgecolor="#d62728",
                ls=":",
                lw=1.6,
                label="Ideal",
            )
            e_avg = mpatches.Ellipse(
                (0.0, 0.0),
                2.0 * math.sqrt(2.0 * S_avg[0, 0]),
                2.0 * math.sqrt(2.0 * S_avg[1, 1]),
                facecolor="none",
                edgecolor="#2e8b57",
                ls="--",
                lw=1.6,
                label="Average map",
            )
            e_ss = mpatches.Ellipse(
                (mu_ss[0], mu_ss[1]),
                2.0 * math.sqrt(2.0 * S_ss[0, 0]),
                2.0 * math.sqrt(2.0 * S_ss[1, 1]),
                facecolor="none",
                edgecolor="#6495ED",
                ls="-",
                lw=1.6,
                label="Single shot",
            )
            ax.add_patch(e_ss)
            ax.add_patch(e_avg)
            ax.add_patch(e_id)
            ax.plot(0.0, 0.0, "*", color="#2e8b57", ms=7.0, zorder=5)
            ax.plot(0.0, 0.0, ".", color="#d62728", ms=5.0, zorder=6)
            ax.plot(mu_ss[0], mu_ss[1], "^", color="#6495ED", ms=7.5, zorder=7)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal", "box")
            title_r = f"{r_t:.1f}" if r_t < 1.0 else f"{int(r_t)}"
            ax.set_title(rf"$r_{{target}} = {title_r}$", fontsize=12, pad=6)
            ax.set_xlabel(r"q (units of $\sqrt{\hbar}$)", fontsize=10.5)
        axes[0].set_ylabel(r"p (units of $\sqrt{\hbar}$)", fontsize=10.5)
        handles = [
            mpatches.Patch(facecolor="none", edgecolor="#d62728", ls=":", lw=1.6, label="Ideal"),
            mpatches.Patch(facecolor="none", edgecolor="#2e8b57", ls="--", lw=1.6, label="Average map"),
            mpatches.Patch(facecolor="none", edgecolor="#6495ED", ls="-", lw=1.6, label="Single shot"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), frameon=True, edgecolor="#cccccc")
        savefig(fig, HERE / "fig11_2103_mb_squeezing.pdf")
        plt.close(fig)
    print(
        "  Fig. 11: total-variance identity max err = "
        f"{max(float(data[f'tot_var_err_{i}']) for i in range(3)):.2e}"
    )


# ---------------------------------------------------------------------------
# Figures 12, 13 & Table I: Realistic GKP Phase gate (Wigner, marginals, readout)
# ---------------------------------------------------------------------------


def run_fig12_fig13_table1(force: bool = False):
    cache = DATA_DIR / "fig12_fig13_table1_pgate.nc"
    tab_json = DATA_DIR / "table1_pgate_readout.json"
    if not force and cache.exists() and tab_json.exists():
        data = read_arrays(cache, as_dict=True)
        table1 = json.loads(tab_json.read_text())
    else:
        print("[2103] Computing Figs. 12, 13 & Table I (GKP phase gate Wigner, marginals & Pauli-Y readout)...")
        grid_u = np.linspace(-4.0, 4.0, 181)
        grid_q = grid_u * math.sqrt(math.pi)
        u_marg = np.linspace(-7.0, 7.0, 701)
        x_marg = u_marg * math.sqrt(math.pi)

        # (a) Direct |+i^eps>_gkp (eps=0.1 -> theta=pi/2, phi=-pi/2)
        c_a, mu_a, S_a = gx_wigner.gkp_lcg_params(
            math.sqrt(0.1), n_peaks=14, theta=0.5 * math.pi, phi=-0.5 * math.pi
        )
        # Input |+^eps>_gkp (eps=0.1 -> theta=pi/2, phi=0)
        c_p, mu_p, S_p = gx_wigner.gkp_lcg_params(math.sqrt(0.1), n_peaks=14, theta=0.5 * math.pi, phi=0.0)

        configs = [
            ("b", 14.0, 1.00),
            ("c", 10.0, 0.98),
            ("d", 6.0, 0.95),
        ]
        states = {"a": (c_a, mu_a, S_a)}
        for key, r_db, eta_val in configs:
            X_P, Y_P = bc.realistic_pgate_cptp(1.0, db_to_r(r_db), eta_det=eta_val)
            mu_k, S_k = gx_wigner.gaussian_cptp_channel(mu_p, S_p, X_P, Y_P)
            states[key] = (c_p, mu_k, S_k)

        out = {"grid_u": grid_u, "u_marg": u_marg}
        for key in ("a", "b", "c", "d"):
            ck, muk, Sk = states[key]
            out[f"W_{key}"] = np.asarray(gx_wigner.wigner_grid_eval(grid_q, grid_q, ck, muk, Sk, chunk_size=2048))

        # Marginals along q-p and q+p (Note: rescaling (q +- p)/sqrt(2) by sqrt(2) gives u = q +- p)
        V_rot = jnp.array([[1.0, -1.0], [1.0, 1.0]], dtype=jnp.float64)
        zero2 = jnp.zeros((2, 2), dtype=jnp.float64)
        table_rows = []
        row_meta = [
            ("a", "|+i^eps>_gkp, eps=0.1", 0.995, 0.995),
            ("b", "r_anc=14 dB, eta=1.00", 0.999, 0.922),
            ("d", "r_anc=6 dB, eta=0.95", 0.952, 0.872),
        ]
        for key, label, pub_qm, pub_qp in row_meta:
            ck, muk, Sk = states[key]
            mu_rot, S_rot = gx_wigner.gaussian_cptp_channel(muk, Sk, V_rot, zero2)
            out[f"pdf_qm_{key}"] = np.asarray(gx_wigner.homodyne_marginal(x_marg, ck, mu_rot, S_rot, 0))
            out[f"pdf_qp_{key}"] = np.asarray(gx_wigner.homodyne_marginal(x_marg, ck, mu_rot, S_rot, 1))
            p_qm = float(gx_wigner.gkp_bin_probability(ck, mu_rot[:, 0], S_rot[0, 0]))
            p_qp = 1.0 - float(gx_wigner.gkp_bin_probability(ck, mu_rot[:, 1], S_rot[1, 1]))
            table_rows.append(
                {
                    "key": key,
                    "label": label,
                    "gx_qm": p_qm,
                    "gx_qp": p_qp,
                    "pub_qm": pub_qm,
                    "pub_qp": pub_qp,
                }
            )

        # Also evaluate literal sqrt(eta) = 0.95 -> eta = 0.9025 for Reproducibility Protocol documentation
        X_lit, Y_lit = bc.realistic_pgate_cptp(1.0, db_to_r(6.0), eta_det=0.95**2)
        mu_lit, S_lit = gx_wigner.gaussian_cptp_channel(mu_p, S_p, X_lit, Y_lit)
        mu_lit_rot, S_lit_rot = gx_wigner.gaussian_cptp_channel(mu_lit, S_lit, V_rot, zero2)
        p_qm_lit = float(gx_wigner.gkp_bin_probability(c_p, mu_lit_rot[:, 0], S_lit_rot[0, 0]))
        p_qp_lit = 1.0 - float(gx_wigner.gkp_bin_probability(c_p, mu_lit_rot[:, 1], S_lit_rot[1, 1]))
        table1 = {
            "rows": table_rows,
            "literal_sqrt_eta_095": {"eta": 0.95**2, "gx_qm": p_qm_lit, "gx_qp": p_qp_lit},
        }
        data = out
        write_arrays(cache, data, DIMS["fig12_fig13_table1_pgate"])
        tab_json.write_text(json.dumps(table1, indent=2))

    # Plot Fig. 12 (1x4 Wigner grid)
    vmax = 1.0 / math.pi
    with plotting.style():
        fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.35), constrained_layout=False, gridspec_kw={"wspace": 0.16})
        for ax in axes:
            plotting.box_spines(ax)
        u = data["grid_u"]
        titles = [
            r"(a) $|+i^\epsilon\rangle_{gkp}$, $\epsilon=0.1$ (10 dB)",
            r"(b) $r_{anc} = 14\mathrm{dB}$, $\eta = 1.0$",
            r"(c) $r_{anc} = 10\mathrm{dB}$, $\eta = 0.98$",
            r"(d) $r_{anc} = 6\mathrm{dB}$, $\eta = 0.95$",
        ]
        for ax, key, title in zip(axes, ("a", "b", "c", "d"), titles):
            im = ax.imshow(
                data[f"W_{key}"],
                origin="lower",
                extent=[u[0], u[-1], u[0], u[-1]],
                aspect="equal",
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            ax.set_title(title, fontsize=10.5, pad=6)
            ax.set_xlabel(r"q (units of $\sqrt{\hbar\pi}$)", fontsize=10)
        axes[0].set_ylabel(r"p (units of $\sqrt{\hbar\pi}$)", fontsize=10)
        cax = fig.add_axes([0.92, 0.155, 0.012, 0.69])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Wigner function", fontsize=10.5, labelpad=6)
        savefig(fig, HERE / "fig12_2103_pgate_wigner.pdf")
        plt.close(fig)

    # Plot Fig. 13 (2x1 stacked marginals along q-p and q+p)
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 8.2), constrained_layout=False, gridspec_kw={"hspace": 0.25})
        for ax in axes:
            plotting.box_spines(ax)
        um = data["u_marg"]
        styles = [
            ("a", "#6495ED", "-", r"$|+i^\epsilon\rangle_{gkp}$, $\epsilon=0.1$"),
            ("b", "#d62728", "-", r"$r_{anc} = 14\mathrm{dB}$, $\eta = 1.0$"),
            ("d", "#2e8b57", "--", r"$r_{anc} = 6\mathrm{dB}$, $\eta = 0.95$"),
        ]
        for key, col, ls, lbl in styles:
            axes[0].plot(um, data[f"pdf_qm_{key}"], color=col, ls=ls, lw=1.8, label=lbl)
            axes[1].plot(um, data[f"pdf_qp_{key}"], color=col, ls=ls, lw=1.8, label=lbl)
        axes[0].set_xlabel(r"q-p (units of $\sqrt{\hbar\pi}$)", fontsize=11.5)
        axes[0].set_ylabel("pdf(q-p)", fontsize=11.5)
        axes[0].set_xlim(-7.4, 7.4)
        axes[0].set_ylim(-0.04, 0.98)
        axes[0].legend(loc="upper right", frameon=True, edgecolor="#cccccc", fontsize=9.5)

        axes[1].set_xlabel(r"q+p (units of $\sqrt{\hbar\pi}$)", fontsize=11.5)
        axes[1].set_ylabel("pdf(q+p)", fontsize=11.5)
        axes[1].set_xlim(-7.4, 7.4)
        axes[1].set_ylim(-0.025, 0.51)
        axes[1].legend(loc="upper right", frameon=True, edgecolor="#cccccc", fontsize=9.5)
        savefig(fig, HERE / "fig13_2103_pgate_marginals.pdf")
        plt.close(fig)

    print("  Table I (Pauli Y readout):")
    for r in table1["rows"]:
        print(
            f"    {r['label']:24s}: q-p = {100*r['gx_qm']:.2f}% (pub {100*r['pub_qm']:.1f}%), "
            f"q+p = {100*r['gx_qp']:.2f}% (pub {100*r['pub_qp']:.1f}%)"
        )
    lit = table1["literal_sqrt_eta_095"]
    print(f"    [literal sqrt(eta)=0.95 -> eta={lit['eta']:.4f}]: q-p = {100*lit['gx_qm']:.2f}%, q+p = {100*lit['gx_qp']:.2f}%")


# ---------------------------------------------------------------------------
# Figure 14: GKP |0^eps> teleportation onto p-squeezed state (contours)
# ---------------------------------------------------------------------------


def run_fig14(force: bool = False, cluster: bool = False):
    cache = DATA_DIR / "fig14_gkp_teleport_contours.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        n_shots = 1500 if cluster else 500
        n_loss = 21 if cluster else 15
        n_sq = 21 if cluster else 15
        print(f"[2103] Computing Fig. 14 (GKP-to-cluster teleportation {n_sq}x{n_loss} grid, {n_shots} shots/pt)...")
        t0 = time.perf_counter()
        losses = np.linspace(0.001, 0.10, n_loss)
        sq_dbs = np.linspace(6.0, 15.0, n_sq)
        eta_det = 0.99
        # n_peaks=18 avoids any high-p0 lattice cutoff floor down to std ~ 1e-10!
        c0, mu0, S0 = gx_wigner.gkp_lcg_params(math.sqrt(0.1), n_peaks=18, theta=0.0, phi=0.0, weight_tol=0.0)
        c0_np = np.asarray(c0)
        key = jax.random.PRNGKey(202114)

        mean_x = np.zeros((n_sq, n_loss), dtype=np.float64)
        std_x = np.zeros((n_sq, n_loss), dtype=np.float64)
        mean_z = np.zeros((n_sq, n_loss), dtype=np.float64)
        std_z = np.zeros((n_sq, n_loss), dtype=np.float64)

        for i_s, r_db in enumerate(sq_dbs):
            r_anc = db_to_r(float(r_db))
            S1 = gx_wigner.squeezed_vacuum_cov(r_anc, math.pi)  # p-squeezed
            for i_l, loss in enumerate(losses):
                eta = 1.0 - float(loss)
                # Initialization loss on both modes
                X_i, Y_i = gx_wigner.loss_channel(eta)
                mu0_l, S0_l = gx_wigner.gaussian_cptp_channel(mu0, S0, X_i, Y_i)
                _, S1_l = gx_wigner.gaussian_cptp_channel(jnp.zeros((1, 2)), S1, X_i, Y_i)
                mu_2 = jnp.concatenate([mu0_l, jnp.zeros_like(mu0_l)], axis=1)
                S_2 = jax.scipy.linalg.block_diag(S0_l, S1_l)

                # Realistic optical CZ(1) with average MB squeezing + BS losses
                X_cz, Y_cz = bc.realistic_cz_cptp(r_anc, eta_loss=eta, eta_det=eta_det, s=1.0)
                mu_2, S_2 = gx_wigner.gaussian_cptp_channel(mu_2, S_2, X_cz, Y_cz)

                # Detector inefficiency on mode 0 before p-homodyne
                X_d, Y_d = gx_wigner.loss_channel([eta_det, 1.0])
                mu_2, S_2 = gx_wigner.gaussian_cptp_channel(mu_2, S_2, X_d, Y_d)

                # Sample n_shots outcomes p0 on mode 0 (index 1)
                key, subkey = jax.random.split(key)
                p0s = np.asarray(gx_wigner.sample_homodyne_1d(subkey, c0, mu_2, S_2, quad_idx=1, n_samples=n_shots))

                # Vectorized conditional update & exact Fourier GKP readout across all shots
                mu_2_np = np.asarray(mu_2)
                S_2_np = np.asarray(S_2)
                S_AA = S_2_np[2:, 2:]
                S_Ap = S_2_np[2:, 1]
                S_pp = float(S_2_np[1, 1])
                S_cond = S_AA - np.outer(S_Ap, S_Ap) / S_pp
                gain = S_Ap / S_pp

                dp = p0s[:, None] - mu_2_np[None, :, 1]
                lw = -0.5 * (dp**2) / S_pp
                lw -= np.max(lw, axis=1, keepdims=True)
                W = c0_np[None, :] * np.exp(lw)
                W /= np.sum(W, axis=1, keepdims=True)

                # Mode 1 after conditional update + feedforward q1 -> q1 - p0:
                # q1(s, i) = (mu_2[i, 2] - gain[0]*mu_2[i, 1]) + (gain[0] - 1.0)*p0s[s]
                # p1(s, i) = (mu_2[i, 3] - gain[1]*mu_2[i, 1]) + gain[1]*p0s[s]
                mu_q_base = mu_2_np[:, 2] - gain[0] * mu_2_np[:, 1]
                mu_p_base = mu_2_np[:, 3] - gain[1] * mu_2_np[:, 1]
                px = np.asarray(
                    gx_wigner.batch_gkp_bin_probability(W, mu_p_base, float(S_cond[1, 1]), p0s, alpha=float(gain[1]))
                )
                pz = np.asarray(
                    gx_wigner.batch_gkp_bin_probability(
                        W, mu_q_base, float(S_cond[0, 0]), p0s, alpha=float(gain[0] - 1.0)
                    )
                )

                mean_x[i_s, i_l] = float(np.mean(px))
                std_x[i_s, i_l] = float(np.std(px))
                mean_z[i_s, i_l] = float(np.mean(pz))
                std_z[i_s, i_l] = float(np.std(pz))

        data = {
            "losses": losses,
            "sq_dbs": sq_dbs,
            "mean_x": mean_x,
            "std_x": std_x,
            "mean_z": mean_z,
            "std_z": std_z,
            "n_shots": np.array(n_shots),
        }
        write_arrays(cache, data, DIMS["fig14_gkp_teleport_contours"])
        print(f"  Fig. 14 computed in {time.perf_counter() - t0:.2f}s")

    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(6.2, 12.6), constrained_layout=False, gridspec_kw={"hspace": 0.28})
        for ax in axes:
            plotting.box_spines(ax)
        L, S = np.meshgrid(data["losses"], data["sq_dbs"])

        # Panel (a): Mean P(X=0)
        lv_a = np.linspace(0.72, 1.00, 8)
        cf0 = axes[0].contourf(L, S, np.clip(data["mean_x"], 0.72, 1.00), levels=lv_a, cmap="YlGn")
        cb0 = fig.colorbar(cf0, ax=axes[0], ticks=lv_a, pad=0.04)
        cb0.set_label("Mean probability of a Pauli X\nmeasurement yielding a qubit 0", fontsize=11, labelpad=8)

        # Panel (b): log10(std P(X=0))
        lv_b = np.linspace(-10.4, -3.2, 10)
        log_sx = np.log10(np.maximum(data["std_x"], 1e-12))
        cf1 = axes[1].contourf(L, S, np.clip(log_sx, -10.4, -3.2), levels=lv_b, cmap="YlGn")
        cb1 = fig.colorbar(cf1, ax=axes[1], ticks=lv_b, pad=0.04)
        cb1.set_label(r"$\log_{10}$(Standard deviation of the" "\nprobability of a Pauli X\nmeasurement yielding a qubit 0)", fontsize=11, labelpad=8)

        # Panel (c): log10(std P(Z=0))
        lv_c = np.linspace(-2.85, -1.05, 7)
        log_sz = np.log10(np.maximum(data["std_z"], 1e-12))
        cf2 = axes[2].contourf(L, S, np.clip(log_sz, -2.85, -1.05), levels=lv_c, cmap="YlGn")
        cb2 = fig.colorbar(cf2, ax=axes[2], ticks=lv_c, pad=0.04)
        cb2.set_label(r"$\log_{10}$(Standard deviation of the" "\nprobability of a Pauli Z\nmeasurement yielding a qubit 0)", fontsize=11, labelpad=8)

        for ax in axes:
            ax.set_xlabel(r"Loss per circuit element $(1 - \eta)$", fontsize=11)
            ax.set_ylabel("Ancilla squeezing value (dB)", fontsize=11)
            ax.set_xticks([0.02, 0.04, 0.06, 0.08, 0.10])
            ax.set_yticks(np.arange(6, 16, 1))
        savefig(fig, HERE / "fig14_2103_gkp_teleport_contours.pdf")
        plt.close(fig)
    print(
        f"  Fig. 14: mean_X range [{data['mean_x'].min():.3f}, {data['mean_x'].max():.4f}], "
        f"log10(stdX) [{np.log10(data['std_x'].min()):.2f}, {np.log10(data['std_x'].max()):.2f}], "
        f"log10(stdZ) [{np.log10(data['std_z'].min()):.2f}, {np.log10(data['std_z'].max()):.2f}]"
    )


# ---------------------------------------------------------------------------
# Figure 15: GKP Magic state and T-gate teleportation Wigner functions
# ---------------------------------------------------------------------------


def run_fig15(force: bool = False):
    cache = DATA_DIR / "fig15_tgate_wigner.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        print("[2103] Computing Fig. 15 (GKP magic state & T-gate teleportation Wigner functions)...")
        grid_u = np.linspace(-4.0, 4.0, 161)
        grid_q = grid_u * math.sqrt(math.pi)
        # |M^eps> = E(eps) [ (e^{-i pi/8}|0> + e^{i pi/8}|1>)/sqrt(2) ] -> theta=pi/2, phi=-pi/4
        c_M, mu_M, S_M = gx_wigner.gkp_lcg_params(
            math.sqrt(0.1), n_peaks=10, theta=0.5 * math.pi, phi=-0.25 * math.pi
        )
        c_p, mu_p, S_p = gx_wigner.gkp_lcg_params(math.sqrt(0.1), n_peaks=10, theta=0.5 * math.pi, phi=0.0)

        # (a) Direct |M^eps>
        W_a = math.pi * np.asarray(gx_wigner.wigner_grid_eval(grid_q, grid_q, c_M, mu_M, S_M, chunk_size=2048))

        # Ideal T-gate circuit: H on mode 1 (magic), CZ(1), p-homodyne on mode 1
        H = gx_wigner.rotation_symplectic(0.5 * math.pi)
        mu_MH, S_MH = gx_wigner.gaussian_cptp_channel(mu_M, S_M, H, jnp.zeros((2, 2)))
        c2, mu2, S2 = gx_wigner.lcg_kron(c_p, mu_p, S_p, c_M, mu_MH, S_MH)
        mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, gx_wigner.cz_symplectic(1.0), jnp.zeros((4, 4)))

        # (b) Postselect p1 = 0 (n=0, even -> no feedforward P)
        c_b, mu_b, S_b, _ = gx_wigner.homodyne_conditional(0.0, c2, mu2, S2, 3, keep_indices=[0, 1])
        c_b, mu_b, S_b = gx_wigner.lcg_compress(c_b, mu_b, S_b, tol=1e-12, merge_tol=1e-6, relative=False)
        W_b = math.pi * np.asarray(gx_wigner.wigner_grid_eval(grid_q, grid_q, c_b, mu_b, S_b, chunk_size=2048))

        # (c) Postselect p1 = sqrt(pi) (n=1, odd -> apply feedforward P(1))
        c_c, mu_c, S_c, _ = gx_wigner.homodyne_conditional(math.sqrt(math.pi), c2, mu2, S2, 3, keep_indices=[0, 1])
        c_c, mu_c, S_c = gx_wigner.lcg_compress(c_c, mu_c, S_c, tol=1e-12, merge_tol=1e-6, relative=False)
        mu_c, S_c = gx_wigner.gaussian_cptp_channel(mu_c, S_c, gx_wigner.phase_gate_symplectic(1.0), jnp.zeros((2, 2)))
        W_c = math.pi * np.asarray(gx_wigner.wigner_grid_eval(grid_q, grid_q, c_c, mu_c, S_c, chunk_size=2048))

        data = {"grid_u": grid_u, "W_a": W_a, "W_b": W_b, "W_c": W_c}
        write_arrays(cache, data, DIMS["fig15_tgate_wigner"])

    vmax = float(np.max(np.abs(data["W_a"])))
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), constrained_layout=False, gridspec_kw={"wspace": 0.16})
        for ax in axes:
            plotting.box_spines(ax)
        u = data["grid_u"]
        panels = [
            (data["W_a"], r"(a) $|M^\epsilon\rangle_{gkp}$, $\epsilon = 0.1$ (10 dB)"),
            (data["W_b"], "(b) T-gate on $|+^\\epsilon\\rangle_{gkp}$\nno feedforward phase"),
            (data["W_c"], "(c) T-gate on $|+^\\epsilon\\rangle_{gkp}$\nwith feedforward phase"),
        ]
        for ax, (W, title) in zip(axes, panels):
            im = ax.imshow(
                W,
                origin="lower",
                extent=[u[0], u[-1], u[0], u[-1]],
                aspect="equal",
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
            )
            ax.set_title(title, fontsize=11, pad=6)
            ax.set_xlabel(r"q (units of $\sqrt{\hbar\pi}$)", fontsize=10.5)
        axes[0].set_ylabel(r"p (units of $\sqrt{\hbar\pi}$)", fontsize=10.5)
        cax = fig.add_axes([0.92, 0.145, 0.014, 0.71])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Wigner function", fontsize=11, labelpad=8)
        savefig(fig, HERE / "fig15_2103_tgate_wigner.pdf")
        plt.close(fig)
    print(
        f"  Fig. 15: pi*W(0,0) = (a) {float(data['W_a'][80,80]):.3f}, "
        f"(b) {float(data['W_b'][80,80]):.3f}, (c) {float(data['W_c'][80,80]):.3f}"
    )


# ---------------------------------------------------------------------------
# Figure 16: Ideal-circuit T-gate Pauli readout vs magic state squeezing (4–13 dB)
# ---------------------------------------------------------------------------


def _plot_tgate_pauli(x_vals, data, xlabel, xlim, out_pdf, *, xticks=None):
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.4, 4.35))
        plotting.box_spines(ax)
        ax.axhline(math.cos(math.pi / 8.0) ** 2, color="#d62728", ls="--", lw=1.7, label=r"$\cos^2\frac{\pi}{8}$")
        ax.axhline(0.5, color="#2e8b57", ls="--", lw=1.7, label=r"$\frac{1}{2}$")
        ax.axhline(math.sin(math.pi / 8.0) ** 2, color="#6495ED", ls="--", lw=1.7, label=r"$\sin^2\frac{\pi}{8}$")

        ax.errorbar(x_vals, data["X_mean"], yerr=data["X_std"], fmt="o", color="#d62728", ms=4.5, lw=1.6, label=r"$X$")
        ax.errorbar(x_vals, data["Z_mean"], yerr=data["Z_std"], fmt="*", color="#2e8b57", ms=8.5, lw=1.6, label=r"$Z$")
        ax.errorbar(x_vals, data["Yp_mean"], yerr=data["Yp_std"], fmt="o", color="#6495ED", ms=7.2, lw=1.6, label=r"$Y(q+p)$")
        ax.errorbar(x_vals, data["Ym_mean"], yerr=data["Ym_std"], fmt="^", color="#ffd700", ms=7.2, lw=1.6, label=r"$Y(q-p)$")

        ax.set_xlabel(xlabel, fontsize=11)
        # The two Y curves are the complementary parity 1 - P(Y=+1) of the Table I / Fig. 13 rule
        # (see the pym/pyp lines in run_fig16/run_fig17), chosen so that they approach sin^2(pi/8)
        # as in the published panels; the X and Z curves are the qubit-0 probabilities.
        ax.set_ylabel("Mean probability of reading out a qubit 0\noutcome ($Y$: complementary parity)", fontsize=10.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.085, 0.91)
        if xticks is not None:
            ax.set_xticks(xticks)

        # Build 2-row bottom legend matching Figs. 16 & 17
        handles, labels = ax.get_legend_handles_labels()
        # Reorder to columns: [X, cos^2], [Z, 1/2], [Y(q+p), sin^2], [Y(q-p)]
        order = [3, 0, 4, 1, 5, 2, 6]
        ax.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            title="Pauli operator",
            title_fontsize=10.5,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.175),
            ncol=4,
            frameon=True,
            edgecolor="#cccccc",
            fontsize=10,
            columnspacing=1.2,
        )
        savefig(fig, out_pdf)
        plt.close(fig)


def run_fig16(force: bool = False, cluster: bool = False):
    cache = DATA_DIR / "fig16_tgate_magic_sweep.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        n_shots = 1500 if cluster else 500
        print(f"[2103] Computing Fig. 16 (Ideal T-gate Pauli readout vs magic squeezing 4–13 dB, {n_shots} shots)...")
        t0 = time.perf_counter()
        dbs = np.arange(4.0, 14.0, 1.0)
        key = jax.random.PRNGKey(202116)
        c_p, mu_p, S_p = gx_wigner.gkp_lcg_params(
            math.sqrt(0.1), n_peaks=8, theta=0.5 * math.pi, phi=0.0, weight_tol=1e-6
        )
        H = gx_wigner.rotation_symplectic(0.5 * math.pi)
        CZ = gx_wigner.cz_symplectic(1.0)
        odd_cptp = (gx_wigner.phase_gate_symplectic(1.0), jnp.zeros((2, 2)))
        keep_idx = jnp.array([0, 1, 3])

        res = {k: np.zeros(len(dbs)) for k in ("X_mean", "X_std", "Z_mean", "Z_std", "Ym_mean", "Ym_std", "Yp_mean", "Yp_std")}
        for idx, db in enumerate(dbs):
            eps_M = 10.0 ** (-float(db) / 10.0)
            n_max_M = 10 if db >= 11 else 8
            c_M, mu_M, S_M = gx_wigner.gkp_lcg_params(
                math.sqrt(eps_M), n_peaks=n_max_M, theta=0.5 * math.pi, phi=-0.25 * math.pi, weight_tol=1e-6
            )
            mu_MH, S_MH = gx_wigner.gaussian_cptp_channel(mu_M, S_M, H, jnp.zeros((2, 2)))
            c2, mu2, S2 = gx_wigner.lcg_kron(c_p, mu_p, S_p, c_M, mu_MH, S_MH)
            mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, CZ, jnp.zeros((4, 4)))

            # Lossless 3D peak compression on (q0, p0, p1)
            c_comp, mu_comp, _ = gx_wigner.lcg_compress(
                c2, mu2[:, keep_idx], S2[jnp.ix_(keep_idx, keep_idx)], tol=1e-12, merge_tol=1e-6, relative=False
            )
            key, subkey = jax.random.split(key)
            stats = bc.gkp_tgate_pauli_readout(
                c_comp, mu_comp, S2, key=subkey, n_shots=n_shots, even_cptp=None, odd_cptp=odd_cptp
            )
            for k in res:
                res[k][idx] = stats[k]

        data = {"dbs": dbs, "n_shots": np.array(n_shots), **res}
        write_arrays(cache, data, DIMS["fig16_tgate_magic_sweep"])
        print(f"  Fig. 16 computed in {time.perf_counter() - t0:.2f}s")

    _plot_tgate_pauli(
        data["dbs"],
        data,
        "GKP magic per-peak squeezing (dB)",
        (3.5, 13.5),
        HERE / "fig16_2103_tgate_magic_sweep.pdf",
        xticks=[4, 6, 8, 10, 12],
    )
    print(
        f"  Fig. 16: at 4 dB X={data['X_mean'][0]:.3f}±{data['X_std'][0]:.3f}, Ym={data['Ym_mean'][0]:.3f}, Yp={data['Yp_mean'][0]:.3f} | "
        f"at 13 dB X={data['X_mean'][-1]:.3f}±{data['X_std'][-1]:.3f}, Ym={data['Ym_mean'][-1]:.3f}, Yp={data['Yp_mean'][-1]:.3f}"
    )


# ---------------------------------------------------------------------------
# Figure 17: Noisy optical T-gate Pauli readout vs loss per element (1 - eta)
# ---------------------------------------------------------------------------


def run_fig17(force: bool = False, cluster: bool = False):
    cache = DATA_DIR / "fig17_tgate_loss.nc"
    if not force and cache.exists():
        data = read_arrays(cache, as_dict=True)
    else:
        n_shots = 1500 if cluster else 500
        print(f"[2103] Computing Fig. 17 (Noisy optical T-gate Pauli readout vs loss, {n_shots} shots)...")
        t0 = time.perf_counter()
        losses = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10], dtype=np.float64)
        key = jax.random.PRNGKey(202117)
        c_p, mu_p, S_p = gx_wigner.gkp_lcg_params(
            math.sqrt(0.1), n_peaks=8, theta=0.5 * math.pi, phi=0.0, weight_tol=1e-6
        )
        c_M, mu_M, S_M = gx_wigner.gkp_lcg_params(
            math.sqrt(0.1), n_peaks=8, theta=0.5 * math.pi, phi=-0.25 * math.pi, weight_tol=1e-6
        )
        H = gx_wigner.rotation_symplectic(0.5 * math.pi)
        r_anc = db_to_r(12.0)
        eta_det = 0.99
        keep_idx = jnp.array([0, 1, 3])

        res = {k: np.zeros(len(losses)) for k in ("X_mean", "X_std", "Z_mean", "Z_std", "Ym_mean", "Ym_std", "Yp_mean", "Yp_std")}
        for idx, loss in enumerate(losses):
            eta = 1.0 - float(loss)
            # Initialization loss on both GKP modes (after H on magic mode)
            X_i, Y_i = gx_wigner.loss_channel(eta)
            mu0_l, S0_l = gx_wigner.gaussian_cptp_channel(mu_p, S_p, X_i, Y_i)
            mu_MH, S_MH = gx_wigner.gaussian_cptp_channel(mu_M, S_M, H, jnp.zeros((2, 2)))
            mu1_l, S1_l = gx_wigner.gaussian_cptp_channel(mu_MH, S_MH, X_i, Y_i)
            c2, mu2, S2 = gx_wigner.lcg_kron(c_p, mu0_l, S0_l, c_M, mu1_l, S1_l)

            # Realistic optical CZ(1) (2 CZ BS + 2 MB-squeezing BS, each with loss eta)
            X_cz, Y_cz = bc.realistic_cz_cptp(r_anc, eta_loss=eta, eta_det=eta_det, s=1.0)
            mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, X_cz, Y_cz)

            # Detector inefficiency on mode 1 before p-homodyne
            X_d, Y_d = gx_wigner.loss_channel([1.0, eta_det])
            mu2, S2 = gx_wigner.gaussian_cptp_channel(mu2, S2, X_d, Y_d)

            c_comp, mu_comp, _ = gx_wigner.lcg_compress(
                c2, mu2[:, keep_idx], S2[jnp.ix_(keep_idx, keep_idx)], tol=1e-12, merge_tol=1e-6, relative=False
            )
            # Balanced 4-BS path loss on data mode even when feedforward P is bypassed (line 982)
            even_cptp = gx_wigner.loss_channel(eta)
            # Realistic feedforward phase gate (5th BS + 3rd squeezed ancilla)
            odd_cptp = bc.realistic_pgate_cptp(1.0, r_anc, eta_init=eta, eta_bs=eta, eta_det=eta_det)
            key, subkey = jax.random.split(key)
            stats = bc.gkp_tgate_pauli_readout(
                c_comp, mu_comp, S2, key=subkey, n_shots=n_shots, even_cptp=even_cptp, odd_cptp=odd_cptp
            )
            for k in res:
                res[k][idx] = stats[k]

        data = {"losses": losses, "n_shots": np.array(n_shots), **res}
        write_arrays(cache, data, DIMS["fig17_tgate_loss"])
        print(f"  Fig. 17 computed in {time.perf_counter() - t0:.2f}s")

    _plot_tgate_pauli(
        data["losses"],
        data,
        r"Loss per optical element $(1-\eta)$",
        (-0.005, 0.105),
        HERE / "fig17_2103_tgate_loss.pdf",
        xticks=[0.00, 0.02, 0.04, 0.06, 0.08, 0.10],
    )
    print(
        f"  Fig. 17: loss=0 X={data['X_mean'][0]:.3f}, Ym={data['Ym_mean'][0]:.3f}, Yp={data['Yp_mean'][0]:.3f} | "
        f"loss=0.05 X={data['X_mean'][4]:.3f}, Ym={data['Ym_mean'][4]:.3f}, Yp={data['Yp_mean'][4]:.3f} | "
        f"loss=0.10 X={data['X_mean'][5]:.3f}, Ym={data['Ym_mean'][5]:.3f}, Yp={data['Yp_mean'][5]:.3f}"
    )


@jax.enable_x64()
def main():
    parser = argparse.ArgumentParser(description="Reproduce all numerical figures & Table I of arXiv:2103.05530.")
    parser.add_argument("--force", action="store_true", help="Recompute cached data files.")
    parser.add_argument("--cluster", action="store_true", help="Use higher shot counts and finer contour grids.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    run_fig5(force=args.force)
    run_fig7(force=args.force)
    run_fig8(force=args.force)
    run_fig9(force=args.force)
    run_fig10(force=args.force)
    run_fig11(force=args.force)
    run_fig12_fig13_table1(force=args.force)
    run_fig14(force=args.force, cluster=args.cluster)
    run_fig15(force=args.force)
    run_fig16(force=args.force, cluster=args.cluster)
    run_fig17(force=args.force, cluster=args.cluster)
    print(f"[2103] All 12 numerical figures + Table I finished in {time.perf_counter() - t_all:.2f}s.")


if __name__ == "__main__":
    main()
