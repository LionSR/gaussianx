"""Reproduce FlowNGS theoretical foundations (2010.15518, 2409.11628, 1707.05902 U_3)
and the cross-paper Two-Impurity Kondo joint experiment (paper_coverage.md §4).

Generates two publication-grade figures + CSV datasets:
  1. `fig1_kahler_metaplectic_u3.pdf`:
     - (a) 2010.15518 (Hackl & Bianchi): Driven bosonic & paired fermionic Gaussian
           unequal bipartitions (|A|=3, |B|=5) verifying exact (< 1e-13) A/B equality
           of Schmidt spectra, von Neumann entropy S_1, and Rényi-2 entropy S_2.
     - (b) 2409.11628 (Guaita, Hackl & Quella): Continuous 0..4pi rotation of a
           squeezed/displaced bosonic oscillator (H = n + 1/2) & paired fermionic state
           (H = n_0 - 1/2) showing identical covariance at theta = 2pi while <psi(0)|psi(2pi)> = -1
           vs dense Fock ED (< 1e-12), plus two-path Gaussian interference fringe.
     - (c) 1707.05902 (Shi, Demler & Cirac): U_3 = cosh(alpha) + sinh(alpha) P parity-filter
           superposition norm ratio & observable interference (<n>, <x^2>, <x>) via
           `transformations.ParityFilter` + `boson_twist` + `metaplectic_overlap` vs Fock ED.
  2. `fig2_two_impurity_kondo_joint.pdf`:
     - paper_coverage.md §4 Cross-Paper Joint Experiment: Two spin-1/2 Kondo impurities
       at separation R in BOTH a normal 1D bath (U=0) and an attractive superconducting
       bath (U=2.0, below & above the single-impurity YSR critical coupling J_c ~ 1.91),
       using `TwoSpinParityDecoupling` + SU(2) pi-rotations (R_x, R_y, R_z) + `fermion_cayley_bb`.
       Plots <S_1 . S_2>(R), sum_j <S_1 . s_j>(R), their exact total-singlet sum -3/4,
       and site-resolved screening clouds & pairing profiles Delta_j.

Usage:
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py --L-kondo 60
    JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax import Array
import matplotlib.pyplot as plt
import numpy as np

from flowngs import minimizers, plotting
from flowngs.gaussian import boson_twist, bosons, fermion_twist, fermions, metaplectic as mp
from flowngs.transformations import ParityFilter, TwoSpinParityDecoupling
from flowngs.vqs import FermionGaussian

DEFAULT_OUTDIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Dense Fock-space ED helpers (for Fig. 1 exact verification)
# ---------------------------------------------------------------------------


def _dense_boson_1mode(dim: int):
    a = np.diag(np.sqrt(np.arange(1, dim)), 1).astype(np.complex128)
    ad = a.conj().T
    x = a + ad
    p = 1j * (ad - a)
    return a, ad, x, p


def _dense_boson_U(R_ops: list[np.ndarray], h_q: np.ndarray, d_l: np.ndarray, t: float) -> np.ndarray:
    dim = R_ops[0].shape[0]
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(len(R_ops)):
        for j in range(len(R_ops)):
            if h_q[i, j] != 0.0:
                H += 0.25 * h_q[i, j] * (R_ops[i] @ R_ops[j])
        if d_l[i] != 0.0:
            H += d_l[i] * R_ops[i]
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * w)) @ V.conj().T


def _dense_fermion_ops(n_modes: int):
    dim = 1 << n_modes
    c_ops, cd_ops = [], []
    for m in range(n_modes):
        c = np.zeros((dim, dim), dtype=np.complex128)
        bit = 1 << m
        mask = bit - 1
        for s in range(dim):
            if s & bit:
                sign = -1.0 if ((s & mask).bit_count() & 1) else 1.0
                c[s ^ bit, s] = sign
        c_ops.append(c)
        cd_ops.append(c.conj().T)
    return c_ops, cd_ops


def _dense_fermion_U(H_bdg: np.ndarray, t: float, c_ops, cd_ops) -> np.ndarray:
    C_vec = c_ops + cd_ops
    dim = c_ops[0].shape[0]
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(len(C_vec)):
        for j in range(len(C_vec)):
            if H_bdg[i, j] != 0.0:
                H += 0.5 * H_bdg[i, j] * (C_vec[i].conj().T @ C_vec[j])
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * w)) @ V.conj().T


# ---------------------------------------------------------------------------
# Fig. 1 computations: (a) 2010.15518, (b) 2409.11628, (c) 1707.05902 U_3
# ---------------------------------------------------------------------------


def compute_fig1_kahler() -> tuple[list[dict[str, object]], dict[str, float]]:
    """Panel (a): Driven 8-mode bosonic & paired fermionic unequal bipartitions (|A|=3, |B|=5)."""
    n_modes = 8
    sites_A = (0, 2, 5)
    sites_B = mp.complement_sites(n_modes, sites_A)
    k = len(sites_A)

    # Coupled bosonic harmonic chain with two-mode squeezing + linear drive
    K_x = np.diag(np.full(n_modes, 1.35))
    K_p = np.diag(np.full(n_modes, 1.05))
    for i in range(n_modes - 1):
        K_x[i, i + 1] = K_x[i + 1, i] = -0.32
        K_p[i, i + 1] = K_p[i + 1, i] = 0.14
    K_xp = np.zeros((n_modes, n_modes))
    for i in range(n_modes - 1):
        K_xp[i, i + 1] = K_xp[i + 1, i] = 0.22
    h_quad = np.block([[K_x, K_xp], [K_xp.T, K_p]])
    d_lin = np.linspace(-0.25, 0.25, 2 * n_modes)

    # Coupled paired BdG fermionic chain (Kitaev-like p-wave + next-nearest hopping)
    h_hop = np.diag(np.full(n_modes, 0.25))
    Delta = np.zeros((n_modes, n_modes))
    for i in range(n_modes - 1):
        h_hop[i, i + 1] = h_hop[i + 1, i] = -0.85
        Delta[i, i + 1] = 0.55
        Delta[i + 1, i] = -0.55
    for i in range(n_modes - 2):
        h_hop[i, i + 2] = h_hop[i + 2, i] = -0.2
    H_bdg = np.block([[h_hop, Delta], [Delta.T, -h_hop.T]])

    t_grid = np.linspace(0.0, 5.0, 41)
    rows: list[dict[str, object]] = []
    max_S_err_b = 0.0
    max_spec_err_b = 0.0
    max_S_err_f = 0.0
    max_spec_err_f = 0.0

    for t in t_grid:
        # Bosonic bipartition
        gb = mp.metaplectic_from_generator(jnp.asarray(h_quad), jnp.asarray(d_lin), t=float(t))
        Delta_R, Gamma_b = gb.ket_moments()
        _, GA_b = mp.restrict_boson_covariance(Delta_R, Gamma_b, sites_A)
        _, GB_b = mp.restrict_boson_covariance(Delta_R, Gamma_b, sites_B)
        spA_b = mp.boson_schmidt_spectrum(GA_b)
        spB_b = mp.boson_schmidt_spectrum(GB_b)
        s1_err_b = abs(float(spA_b.von_neumann_entropy - spB_b.von_neumann_entropy))
        s2_err_b = abs(float(spA_b.renyi2_entropy - spB_b.renyi2_entropy))
        q_err_b = float(jnp.max(jnp.abs(spA_b.entanglement_weights - spB_b.entanglement_weights[:k])))
        max_S_err_b = max(max_S_err_b, s1_err_b, s2_err_b)
        max_spec_err_b = max(max_spec_err_b, q_err_b)

        # Fermionic bipartition
        gf = mp.spin_from_generator(jnp.asarray(H_bdg), t=float(t))
        Gamma_f = gf.nambu_covariance()
        GA_f = mp.restrict_fermion_covariance(Gamma_f, sites_A)
        GB_f = mp.restrict_fermion_covariance(Gamma_f, sites_B)
        spA_f = mp.fermion_schmidt_spectrum(GA_f)
        spB_f = mp.fermion_schmidt_spectrum(GB_f)
        s1_err_f = abs(float(spA_f.von_neumann_entropy - spB_f.von_neumann_entropy))
        s2_err_f = abs(float(spA_f.renyi2_entropy - spB_f.renyi2_entropy))
        p_err_f = float(jnp.max(jnp.abs(spA_f.mode_entanglement - spB_f.mode_entanglement[:k])))
        max_S_err_f = max(max_S_err_f, s1_err_f, s2_err_f)
        max_spec_err_f = max(max_spec_err_f, p_err_f)

        rows.append(
            {
                "t": f"{t:.6f}",
                "S1_A_boson": f"{float(spA_b.von_neumann_entropy):.14f}",
                "S1_B_boson": f"{float(spB_b.von_neumann_entropy):.14f}",
                "S2_A_boson": f"{float(spA_b.renyi2_entropy):.14f}",
                "S2_B_boson": f"{float(spB_b.renyi2_entropy):.14f}",
                "q0_A_boson": f"{float(spA_b.entanglement_weights[0]):.14f}",
                "q0_B_boson": f"{float(spB_b.entanglement_weights[0]):.14f}",
                "q1_A_boson": f"{float(spA_b.entanglement_weights[1]):.14f}",
                "q1_B_boson": f"{float(spB_b.entanglement_weights[1]):.14f}",
                "q2_A_boson": f"{float(spA_b.entanglement_weights[2]):.14f}",
                "q2_B_boson": f"{float(spB_b.entanglement_weights[2]):.14f}",
                "S1_A_fermion": f"{float(spA_f.von_neumann_entropy):.14f}",
                "S1_B_fermion": f"{float(spB_f.von_neumann_entropy):.14f}",
                "S2_A_fermion": f"{float(spA_f.renyi2_entropy):.14f}",
                "S2_B_fermion": f"{float(spB_f.renyi2_entropy):.14f}",
                "p0_A_fermion": f"{float(spA_f.mode_entanglement[0]):.14f}",
                "p0_B_fermion": f"{float(spB_f.mode_entanglement[0]):.14f}",
                "p1_A_fermion": f"{float(spA_f.mode_entanglement[1]):.14f}",
                "p1_B_fermion": f"{float(spB_f.mode_entanglement[1]):.14f}",
                "p2_A_fermion": f"{float(spA_f.mode_entanglement[2]):.14f}",
                "p2_B_fermion": f"{float(spB_f.mode_entanglement[2]):.14f}",
                "max_ab_err_boson": f"{max(s1_err_b, s2_err_b, q_err_b):.3e}",
                "max_ab_err_fermion": f"{max(s1_err_f, s2_err_f, p_err_f):.3e}",
            }
        )

    summary = {
        "max_S_err_b": max_S_err_b,
        "max_spec_err_b": max_spec_err_b,
        "max_S_err_f": max_S_err_f,
        "max_spec_err_f": max_spec_err_f,
    }
    return rows, summary


def compute_fig1_metaplectic() -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float]]:
    """Panel (b): Continuous 0..4pi Mp(2)/Spin(4) double-cover rotation + two-path interference vs ED."""
    # 1. Bosonic 1-mode squeezed+displaced initial state rotated by H = n + 1/2
    dim_b = 70
    _, _, x_op, p_op = _dense_boson_1mode(dim_b)
    vac_b = np.zeros(dim_b, dtype=np.complex128)
    vac_b[0] = 1.0

    h_sq = np.array([[0.0, 0.55], [0.55, 0.0]])
    d_prep = np.array([0.55, -0.30])
    g0_b = mp.metaplectic_from_generator(jnp.asarray(h_sq), jnp.asarray(d_prep), t=0.65)
    U0_b = _dense_boson_U([x_op, p_op], h_sq, d_prep, 0.65)
    psi0_b = U0_b @ vac_b
    d0_b, G0_b = g0_b.ket_moments()

    # 2. Fermionic 2-mode paired BdG initial state rotated by H = n_0 - 1/2
    c_ops, cd_ops = _dense_fermion_ops(2)
    vac_f = np.zeros(4, dtype=np.complex128)
    vac_f[0] = 1.0
    H_pair = np.array(
        [[0.2, 0.0, 0.0, 0.7], [0.0, -0.1, -0.7, 0.0], [0.0, -0.7, -0.2, 0.0], [0.7, 0.0, 0.0, 0.1]],
        dtype=np.complex128,
    )
    g0_f = mp.spin_from_generator(jnp.asarray(H_pair), t=0.85)
    U0_f = _dense_fermion_U(H_pair, 0.85, c_ops, cd_ops)
    psi0_f = U0_f @ vac_f
    Gm0_f = g0_f.majorana_covariance()

    H_rot_f = np.diag([1.0, 0.0, -1.0, 0.0]).astype(np.complex128)

    thetas = np.linspace(0.0, 4.0 * np.pi, 81)
    rot_rows: list[dict[str, object]] = []
    max_err_b = 0.0
    max_err_f = 0.0

    for th in thetas:
        # Boson rotation by H = n + 1/2
        g_rot_b = mp.metaplectic_from_generator(jnp.eye(2), t=float(th))
        g_tot_b = mp.metaplectic_compose(g_rot_b, g0_b)
        amp_b = complex(mp.metaplectic_overlap(g0_b, g_tot_b))
        d_th, G_th = g_tot_b.ket_moments()
        cov_dist_b = float(jnp.linalg.norm(G_th - G0_b) + jnp.linalg.norm(d_th - d0_b))

        U_rot_b = _dense_boson_U([x_op, p_op], np.eye(2), np.zeros(2), float(th))
        amp_b_ed = complex(np.vdot(psi0_b, U_rot_b @ psi0_b))
        err_b = abs(amp_b - amp_b_ed)
        max_err_b = max(max_err_b, err_b)

        # Fermion rotation by H = n_0 - 1/2
        g_rot_f = mp.spin_from_generator(jnp.asarray(H_rot_f), t=float(th))
        g_tot_f = mp.spin_compose(g_rot_f, g0_f)
        amp_f = complex(mp.spin_overlap(g0_f, g_tot_f))
        Gm_th = g_tot_f.majorana_covariance()
        cov_dist_f = float(jnp.linalg.norm(Gm_th - Gm0_f))

        U_rot_f = _dense_fermion_U(H_rot_f, float(th), c_ops, cd_ops)
        amp_f_ed = complex(np.vdot(psi0_f, U_rot_f @ psi0_f))
        err_f = abs(amp_f - amp_f_ed)
        max_err_f = max(max_err_f, err_f)

        rot_rows.append(
            {
                "theta_over_pi": f"{th / np.pi:.6f}",
                "re_ov_boson": f"{amp_b.real:.14f}",
                "im_ov_boson": f"{amp_b.imag:.14f}",
                "re_ov_boson_ed": f"{amp_b_ed.real:.14f}",
                "cov_dist_boson": f"{cov_dist_b:.14e}",
                "err_boson": f"{err_b:.3e}",
                "re_ov_fermion": f"{amp_f.real:.14f}",
                "im_ov_fermion": f"{amp_f.imag:.14f}",
                "re_ov_fermion_ed": f"{amp_f_ed.real:.14f}",
                "cov_dist_fermion": f"{cov_dist_f:.14e}",
                "err_fermion": f"{err_f:.3e}",
            }
        )

    # 3. Two-path Gaussian interference fringe:
    #    Path 1: U_1 = U_disp(d_1) U_sq(h_1, t_1)
    #    Path 2a (same canonical map, 2pi metaplectic sheet flip!): U_2a = U(2pi) U_1
    #    Path 2b (distinct preparation with non-trivial cocycle): U_2b = U_rot(0.7) U_sq(h_2, 0.5)
    g_2pi = mp.metaplectic_from_generator(jnp.eye(2), t=2.0 * np.pi)
    U_2pi = _dense_boson_U([x_op, p_op], np.eye(2), np.zeros(2), 2.0 * np.pi)
    g_p1 = g0_b
    U_p1 = U0_b
    g_p2_same = mp.metaplectic_compose(g_2pi, g_p1)
    U_p2_same = U_2pi @ U_p1

    h_p2 = np.array([[1.25, -0.35], [-0.35, 0.95]])
    d_p2 = np.array([0.25, 0.30])
    g_p2_diff = mp.metaplectic_from_generator(jnp.asarray(h_p2), jnp.asarray(d_p2), t=0.8)
    U_p2_diff = _dense_boson_U([x_op, p_op], h_p2, d_p2, 0.8)

    ov_same = complex(mp.metaplectic_overlap(g_p1, g_p2_same))
    ov_same_ed = complex(np.vdot(U_p1 @ vac_b, U_p2_same @ vac_b))
    ov_diff = complex(mp.metaplectic_overlap(g_p1, g_p2_diff))
    ov_diff_ed = complex(np.vdot(U_p1 @ vac_b, U_p2_diff @ vac_b))

    phis = np.linspace(0.0, 2.0 * np.pi, 65)
    fringe_rows: list[dict[str, object]] = []
    max_fringe_err = 0.0
    for phi in phis:
        norm_same = 1.0 + np.real(np.exp(1j * phi) * ov_same)
        norm_same_ed = 1.0 + np.real(np.exp(1j * phi) * ov_same_ed)
        norm_diff = 1.0 + np.real(np.exp(1j * phi) * ov_diff)
        norm_diff_ed = 1.0 + np.real(np.exp(1j * phi) * ov_diff_ed)
        max_fringe_err = max(max_fringe_err, abs(norm_same - norm_same_ed), abs(norm_diff - norm_diff_ed))
        fringe_rows.append(
            {
                "phi_over_pi": f"{phi / np.pi:.6f}",
                "norm_2pi_pair": f"{norm_same:.14f}",
                "norm_2pi_pair_ed": f"{norm_same_ed:.14f}",
                "norm_distinct": f"{norm_diff:.14f}",
                "norm_distinct_ed": f"{norm_diff_ed:.14f}",
            }
        )

    summary = {
        "max_err_b": max_err_b,
        "max_err_f": max_err_f,
        "max_fringe_err": max_fringe_err,
        "ov_2pi_boson": float(rot_rows[40]["re_ov_boson"]),
        "ov_2pi_fermion": float(rot_rows[40]["re_ov_fermion"]),
        "cov_dist_2pi_boson": float(rot_rows[40]["cov_dist_boson"]),
    }
    return rot_rows, fringe_rows, summary


def compute_fig1_u3() -> tuple[list[dict[str, object]], dict[str, float]]:
    """Panel (c): 1707.05902 U_3 = cosh(alpha) + sinh(alpha) P superposition interference vs Fock ED."""
    dim = 70
    a_op, ad_op, x_op, p_op = _dense_boson_1mode(dim)
    n_op = ad_op @ a_op
    x2_op = x_op @ x_op
    P_op = np.diag([(-1.0) ** k for k in range(dim)]).astype(np.complex128)
    vac = np.zeros(dim, dtype=np.complex128)
    vac[0] = 1.0

    # Prepare a displaced, squeezed bosonic Gaussian state (gives strong <P> ~ 0.35 interference)
    h_q = np.array([[1.35, 0.32], [0.32, 0.85]])
    d_l = np.array([0.48, -0.22])
    t_prep = 0.95
    g_plus = mp.metaplectic_from_generator(jnp.asarray(h_q), jnp.asarray(d_l), t=t_prep)
    U_prep = _dense_boson_U([x_op, p_op], h_q, d_l, t_prep)
    psi_G = U_prep @ vac

    Delta_R, Gamma_b = g_plus.ket_moments()
    g_minus = mp.MetaplecticElement(M=g_plus.M, d=-g_plus.d, phase=g_plus.phase)
    p_mp = complex(mp.metaplectic_overlap(g_plus, g_minus))
    p_tw, P_bdb = boson_twist.boson_parity_2pt(Delta_R, Gamma_b, (0,))
    # Also compute <P x^2> via boson_twisted_expect with two x-rows [1, 0]
    row_x = jnp.array([[1.0, 0.0], [1.0, 0.0]], dtype=jnp.complex128)
    Px2_G = float(jnp.real(boson_twist.boson_twisted_expect(Delta_R, Gamma_b, jnp.array([jnp.pi]), row_x)))

    n_G = 0.25 * (float(Gamma_b[0, 0] + Gamma_b[1, 1] + Delta_R[0] ** 2 + Delta_R[1] ** 2) - 2.0)
    Pn_G = float(jnp.real(P_bdb[0, 0]))
    x2_G = float(Gamma_b[0, 0] + Delta_R[0] ** 2)
    x_G = float(Delta_R[0])

    alphas = np.linspace(-2.5, 2.5, 51)
    rows: list[dict[str, object]] = []
    max_err = abs(p_mp - complex(p_tw))

    for alpha in alphas:
        filt = ParityFilter(weight=jnp.tanh(2.0 * alpha), sign=1)
        norm_ratio = float(jnp.real(filt.expectation(1.0, p_tw)))
        norm_sq = float(np.cosh(2.0 * alpha)) * norm_ratio
        n_u3 = float(jnp.real(filt.expectation(n_G, Pn_G))) / norm_ratio
        x2_u3 = float(jnp.real(filt.expectation(x2_G, Px2_G))) / norm_ratio
        x_u3 = x_G / norm_sq

        psi_u3 = (np.cosh(alpha) * np.eye(dim) + np.sinh(alpha) * P_op) @ psi_G
        norm_sq_ed = float(np.vdot(psi_u3, psi_u3).real)
        norm_ratio_ed = norm_sq_ed / float(np.cosh(2.0 * alpha))
        n_ed = float(np.vdot(psi_u3, n_op @ psi_u3).real) / norm_sq_ed
        x2_ed = float(np.vdot(psi_u3, x2_op @ psi_u3).real) / norm_sq_ed
        x_ed = float(np.vdot(psi_u3, x_op @ psi_u3).real) / norm_sq_ed

        err = max(abs(norm_ratio - norm_ratio_ed), abs(n_u3 - n_ed), abs(x2_u3 - x2_ed), abs(x_u3 - x_ed))
        max_err = max(max_err, err)
        rows.append(
            {
                "alpha": f"{alpha:.6f}",
                "norm_ratio": f"{norm_ratio:.14f}",
                "norm_ratio_ed": f"{norm_ratio_ed:.14f}",
                "n_u3": f"{n_u3:.14f}",
                "n_ed": f"{n_ed:.14f}",
                "x2_u3": f"{x2_u3:.14f}",
                "x2_ed": f"{x2_ed:.14f}",
                "x_u3": f"{x_u3:.14f}",
                "x_ed": f"{x_ed:.14f}",
                "max_err": f"{err:.3e}",
            }
        )

    summary = {"p_expect": float(jnp.real(p_tw)), "max_u3_err": max_err}
    return rows, summary


# ---------------------------------------------------------------------------
# Fig. 2 computations: paper_coverage.md §4 Two-Impurity Kondo Joint Experiment
# ---------------------------------------------------------------------------


def _majorana_rows_c(n_modes: int, indices: Array, *, dagger: bool, dtype) -> Array:
    m = indices.shape[0]
    rows = jnp.zeros((m, 2 * n_modes), dtype=dtype)
    ar = jnp.arange(m, dtype=jnp.int32)
    rows = rows.at[ar, indices].set(0.5)
    rows = rows.at[ar, n_modes + indices].set(-0.5j if dagger else 0.5j)
    return rows


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TwoImpurityKondoHamiltonian:
    """Two spin-1/2 Kondo impurities decoupled via `TwoSpinParityDecoupling` + SU(2) pi-rotations.

    Uses the globally SU(2)-invariant bath pi-rotations R_a = exp(i pi S_bath^a) (a in {x, y, z}),
    which form commuting Hermitian involutions on the entire even-fermion-number subspace and
    commute with BOTH normal 1D hopping AND s-wave attractive-Hubbard / BCS pairing!
    The singlet parity sector `(s1_x, s2_z) = (-1, -1)` projects out the entire S_tot = 1 triplet.
    """

    L: int = field(metadata={"static": True})
    j1: int = field(metadata={"static": True})
    j2: int = field(metadata={"static": True})
    J_k: float
    U_attr: float = 0.0
    decoupling: TwoSpinParityDecoupling = field(
        default_factory=lambda: TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0)
    )
    sector = "fermion"
    complex_frame = False

    def energy(self, state: FermionGaussian) -> Array:
        Gamma_f = state.Gamma_f
        L = self.L
        n_modes = 2 * L
        s1 = self.decoupling.s1_x
        s2 = self.decoupling.s2_z
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = jnp.finfo(cdtype).dtype

        rho = Gamma_f[n_modes:, n_modes:]
        rho_dn, rho_up = rho[:L, :L], rho[L:, L:]
        rho_up_dn, rho_dn_up = rho[L:, :L], rho[:L, L:]

        # Half-filled 1D chain: -t sum(c_j^dag c_{j+1} + h.c.) + (U/2) N - U sum n_up n_dn
        E_kin = -(
            jnp.sum(jnp.diagonal(rho_dn, 1) + jnp.diagonal(rho_dn, -1))
            + jnp.sum(jnp.diagonal(rho_up, 1) + jnp.diagonal(rho_up, -1))
        )
        n_dn, n_up = jnp.diagonal(rho_dn), jnp.diagonal(rho_up)
        E_mu = 0.5 * self.U_attr * jnp.sum(n_dn + n_up)
        cross_ex = jnp.diagonal(rho_up_dn)
        pair_up_dn = jnp.diagonal(Gamma_f[n_modes + L :, :L])
        E_hubb = -self.U_attr * jnp.sum(
            n_up * n_dn
            - (cross_ex.real**2 + cross_ex.imag**2)
            + (pair_up_dn.real**2 + pair_up_dn.imag**2)
        )

        # Untwisted impurity terms
        s1_x = 0.5 * (rho_up_dn[self.j1, self.j1] + rho_dn_up[self.j1, self.j1])
        s2_z = 0.5 * (rho_up[self.j2, self.j2] - rho_dn[self.j2, self.j2])
        E_untw = 0.5 * self.J_k * (s1 * s1_x + s2 * s2_z)

        # Twisted R_z at site j1 (2-row root-free Pfaffian/SVD evaluation)
        Gm = fermions.majorana_covariance(Gamma_f)
        theta_z = jnp.concatenate(
            [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
        )
        idx1 = jnp.array([self.j1, L + self.j1], dtype=jnp.int32)
        G_z1 = fermion_twist.fermion_twisted_2pt(
            Gm,
            theta_z,
            _majorana_rows_c(n_modes, idx1, dagger=True, dtype=cdtype),
            _majorana_rows_c(n_modes, idx1, dagger=False, dtype=cdtype),
            is_majorana=True,
        )
        Rz_sy1 = 0.5 * (-1j * G_z1[1, 0] + 1j * G_z1[0, 1])
        Rz_sz1 = 0.5 * (G_z1[1, 1] - G_z1[0, 0])
        E_tw1 = 0.5 * self.J_k * (-1j * s2 * Rz_sy1 + s1 * s2 * Rz_sz1)

        # Twisted R_x at site j2 via spin-x rotation U_x
        inv_s2 = 1.0 / jnp.sqrt(2.0)
        eye_L = jnp.eye(L, dtype=rdtype)
        Ux = inv_s2 * jnp.block([[eye_L, eye_L], [-eye_L, eye_L]])
        Z_n = jnp.zeros((n_modes, n_modes), dtype=rdtype)
        Ox = jnp.block([[Ux.T, Z_n], [Z_n, Ux.T]])
        Gm_x = Ox @ Gm @ Ox.T
        idx2 = jnp.array([self.j2, L + self.j2], dtype=jnp.int32)
        G_x2 = fermion_twist.fermion_twisted_2pt(
            Gm_x,
            theta_z,
            _majorana_rows_c(n_modes, idx2, dagger=True, dtype=cdtype) @ Ox.T,
            _majorana_rows_c(n_modes, idx2, dagger=False, dtype=cdtype) @ Ox.T,
            is_majorana=True,
        )
        Rx_sx2 = 0.5 * (G_x2[1, 0] + G_x2[0, 1])
        Rx_sy2 = 0.5 * (-1j * G_x2[1, 0] + 1j * G_x2[0, 1])
        E_tw2 = 0.5 * self.J_k * (-s2 * Rx_sx2 - 1j * Rx_sy2)

        return jnp.real(E_kin + E_mu + E_hubb + E_untw + E_tw1 + E_tw2)

    def measure(self, state: FermionGaussian) -> dict[str, object]:
        """Measure <S_1 . S_2>, site-resolved <S_1 . s_j>, pairing Delta_j, and sum rule."""
        Gamma_f = state.Gamma_f
        L = self.L
        n_modes = 2 * L
        s1 = self.decoupling.s1_x
        s2 = self.decoupling.s2_z
        cdtype = jnp.result_type(Gamma_f, 1j)
        rdtype = jnp.finfo(cdtype).dtype
        Gm = fermions.majorana_covariance(Gamma_f)
        theta_z = jnp.concatenate(
            [jnp.full(L, -0.5 * jnp.pi, dtype=rdtype), jnp.full(L, 0.5 * jnp.pi, dtype=rdtype)]
        )

        all_idx = jnp.arange(n_modes, dtype=jnp.int32)
        rows_cd = _majorana_rows_c(n_modes, all_idx, dagger=True, dtype=cdtype)
        rows_c = _majorana_rows_c(n_modes, all_idx, dagger=False, dtype=cdtype)
        rz = fermion_twist.fermion_twisted_expect(Gm, theta_z, is_majorana=True)
        G_z = fermion_twist.fermion_twisted_2pt(Gm, theta_z, rows_cd, rows_c, is_majorana=True)

        inv_s2 = 1.0 / jnp.sqrt(2.0)
        eye_L = jnp.eye(L, dtype=rdtype)
        Ux = inv_s2 * jnp.block([[eye_L, eye_L], [-eye_L, eye_L]])
        Z_n = jnp.zeros((n_modes, n_modes), dtype=rdtype)
        Ox = jnp.block([[Ux.T, Z_n], [Z_n, Ux.T]])
        rx = fermion_twist.fermion_twisted_expect(Ox @ Gm @ Ox.T, theta_z, is_majorana=True)

        Uy = inv_s2 * jnp.block(
            [[eye_L.astype(cdtype), eye_L.astype(cdtype)], [1j * eye_L, -1j * eye_L]]
        )
        Z_c = jnp.zeros((n_modes, n_modes), dtype=cdtype)
        Wy = jnp.block([[Uy.conj().T, Z_c], [Z_c, Uy.T]])
        Gm_y = fermions.majorana_covariance(Wy @ Gamma_f.astype(cdtype) @ Wy.conj().T)
        ry = fermion_twist.fermion_twisted_expect(Gm_y, theta_z, is_majorana=True)

        S1S2 = float(jnp.real(0.25 * (-s1 * s2 * rx + s2 * ry + s1 * rz)))

        rho = Gamma_f[n_modes:, n_modes:]
        sx = 0.5 * (jnp.diagonal(rho[L:, :L]) + jnp.diagonal(rho[:L, L:]))
        Rz_sy = 0.5 * (-1j * jnp.diagonal(G_z[L:, :L]) + 1j * jnp.diagonal(G_z[:L, L:]))
        Rz_sz = 0.5 * (jnp.diagonal(G_z[L:, L:]) - jnp.diagonal(G_z[:L, :L]))
        chi1 = np.asarray(jnp.real(0.5 * (s1 * sx - 1j * s2 * Rz_sy + s1 * s2 * Rz_sz)))
        sum_chi1 = float(np.sum(chi1))

        # Local pairing Delta_j = U <c_{j,dn} c_{j,up}> = U Gamma_f[j, n_modes + L + j]
        Delta_j = np.asarray(jnp.real(self.U_attr * jnp.diagonal(Gamma_f[:L, n_modes + L :])))
        if self.U_attr > 0.0 and Delta_j[0] < 0.0:
            Delta_j = -Delta_j

        return {
            "S1S2": S1S2,
            "sum_chi1": sum_chi1,
            "total_sum": S1S2 + sum_chi1,
            "sum_err": abs((S1S2 + sum_chi1) + 0.75),
            "chi1": chi1,
            "Delta_j": Delta_j,
        }


@jax.jit
def _solve_kondo_cayley(H: TwoImpurityKondoHamiltonian, seed: FermionGaussian) -> minimizers.Minimum:
    return minimizers.fermion_cayley_bb(
        H, seed, normal_only=False, tol=1.0e-7, max_steps=300, alpha0=0.25, history=6
    )


def _kondo_bcs_seed(L: int, j1: int, j2: int, *, delta0: float, zeeman: float) -> FermionGaussian:
    """Even-fermion-parity BdG seed with tunable pairing `delta0` and local Kondo pinning `zeeman`."""
    h0 = -np.eye(L, k=1) - np.eye(L, k=-1)
    h_full = np.block([[h0, np.zeros((L, L))], [np.zeros((L, L)), h0]])
    h_full[j1, L + j1] = -zeeman
    h_full[L + j1, j1] = -zeeman
    h_full[L + j2, L + j2] = -zeeman
    h_full[j2, j2] = +zeeman

    D_mat = np.zeros((2 * L, 2 * L))
    for j in range(L):
        D_mat[L + j, j] = delta0
        D_mat[j, L + j] = -delta0
    H_bdg = np.block([[h_full, D_mat], [D_mat.T, -h_full.T]])
    _, evecs = np.linalg.eigh(H_bdg)
    # Filled negative-energy quasiparticles -> Gamma_f = <C C^dagger> = V_+ V_+^T
    G_f = evecs[:, 2 * L :] @ evecs[:, 2 * L :].T
    return FermionGaussian(jnp.asarray(G_f, dtype=jnp.float64))


def compute_fig2_two_impurity_kondo(
    L: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float]]:
    """Run paper_coverage.md §4 Two-Impurity Kondo across separation R in normal & SC baths."""
    if L % 2 != 0 or L < 12:
        raise ValueError(f"--L-kondo must be an even integer >= 12, got {L}.")

    R_max = min(10 if L <= 24 else 16, L - 6)
    R_grid = list(range(1, R_max + 1))
    R_prof = 5 if R_max >= 5 else 3

    # Regimes:
    #   normal_weak  : Normal 1D metal (U=0, J=1.4)
    #   normal_strong: Normal 1D metal (U=0, J=2.0)
    #   sc_below_ysr : Attractive SC bath below single-impurity YSR transition (U=2.0, J=1.4 < J_c)
    #   sc_above_ysr : Attractive SC bath above single-impurity YSR transition (U=2.0, J=2.6 > J_c)
    regimes = [
        ("normal_J1.4", 0.0, 1.4),
        ("normal_J2.0", 0.0, 2.0),
        ("sc_J1.4", 2.0, 1.4),
        ("sc_J2.6", 2.0, 2.6),
    ]

    scan_rows: list[dict[str, object]] = []
    prof_rows: list[dict[str, object]] = []
    max_sum_err_normal = 0.0
    max_sum_err_sc = 0.0

    dec = TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0)
    for tag, U_val, J_val in regimes:
        t_reg = time.perf_counter()
        print(f"\n=== Two-Impurity Kondo {tag} (L={L}, U={U_val}, J={J_val}) ===", flush=True)
        prev_by_parity: dict[int, FermionGaussian] = {}
        for R in R_grid:
            j1 = (L - 1 - R) // 2
            j2 = j1 + R
            H = TwoImpurityKondoHamiltonian(L, j1, j2, J_val, U_val, decoupling=dec)
            seeds = [
                _kondo_bcs_seed(L, j1, j2, delta0=0.40 if U_val > 0 else 0.05, zeeman=0.04),
                _kondo_bcs_seed(L, j1, j2, delta0=0.40 if U_val > 0 else 0.05, zeeman=2.0),
            ]
            if (R % 2) in prev_by_parity:
                seeds.append(prev_by_parity[R % 2])

            best_res = None
            for sd in seeds:
                res = _solve_kondo_cayley(H, sd)
                if best_res is None or float(res.value) < float(best_res.value):
                    best_res = res
            assert best_res is not None
            prev_by_parity[R % 2] = best_res.x

            obs = H.measure(best_res.x)
            if U_val == 0.0:
                max_sum_err_normal = max(max_sum_err_normal, float(obs["sum_err"]))
            else:
                max_sum_err_sc = max(max_sum_err_sc, float(obs["sum_err"]))

            print(
                f"  R={R:2d} (j1={j1:2d}, j2={j2:2d}) | E={float(best_res.value):+.5f} "
                f"| <S1.S2>={obs['S1S2']:+.5f} | sum<S1.sj>={obs['sum_chi1']:+.5f} "
                f"| sum={obs['total_sum']:+.6f} (err={obs['sum_err']:.2e})",
                flush=True,
            )
            scan_rows.append(
                {
                    "regime": tag,
                    "L": L,
                    "U": U_val,
                    "J": J_val,
                    "R": R,
                    "j1": j1,
                    "j2": j2,
                    "energy": f"{float(best_res.value):.10f}",
                    "S1S2": f"{obs['S1S2']:.10f}",
                    "sum_chi1": f"{obs['sum_chi1']:.10f}",
                    "total_sum": f"{obs['total_sum']:.10f}",
                    "sum_err": f"{obs['sum_err']:.3e}",
                    "steps": int(best_res.steps),
                    "residual": f"{float(best_res.gradient):.3e}",
                }
            )

            if R == R_prof and tag in ("normal_J2.0", "sc_J1.4", "sc_J2.6"):
                chi1 = obs["chi1"]
                Delta_j = obs["Delta_j"]
                for site in range(L):
                    prof_rows.append(
                        {
                            "regime": tag,
                            "L": L,
                            "R": R,
                            "j1": j1,
                            "j2": j2,
                            "site": site,
                            "rel_site": site - j1,
                            "chi1": f"{float(chi1[site]):.10f}",
                            "Delta_j": f"{float(Delta_j[site]):.10f}",
                        }
                    )
        print(f"  Regime {tag} done in {time.perf_counter() - t_reg:.1f}s.", flush=True)

    summary = {
        "L": float(L),
        "R_max": float(R_max),
        "max_sum_err_normal": max_sum_err_normal,
        "max_sum_err_sc": max_sum_err_sc,
    }
    return scan_rows, prof_rows, summary


# ---------------------------------------------------------------------------
# CSV I/O and publication-grade plotting
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig1(outdir: Path) -> None:
    k_rows = _read_csv(outdir / "fig1_kahler_bipartition.csv")
    r_rows = _read_csv(outdir / "fig1_metaplectic_rotation.csv")
    f_rows = _read_csv(outdir / "fig1_metaplectic_fringe.csv")
    u_rows = _read_csv(outdir / "fig1_u3_parity_filter.csv")

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))

        # --- Panel (a): 2010.15518 Kähler bipartition ---
        ax = axes[0]
        t = np.array([float(r["t"]) for r in k_rows])
        s1a_b = np.array([float(r["S1_A_boson"]) for r in k_rows])
        s1b_b = np.array([float(r["S1_B_boson"]) for r in k_rows])
        s2a_b = np.array([float(r["S2_A_boson"]) for r in k_rows])
        s2b_b = np.array([float(r["S2_B_boson"]) for r in k_rows])
        s1a_f = np.array([float(r["S1_A_fermion"]) for r in k_rows])
        s1b_f = np.array([float(r["S1_B_fermion"]) for r in k_rows])
        s2a_f = np.array([float(r["S2_A_fermion"]) for r in k_rows])
        s2b_f = np.array([float(r["S2_B_fermion"]) for r in k_rows])

        stride = 4
        ax.plot(t, s1a_b, "-", color=plotting.BLUE, lw=1.35, label=r"Boson $S_1(A)$")
        ax.plot(t[::stride], s1b_b[::stride], "o", mfc="none", mec=plotting.BLUE, ms=4.2, label=r"Boson $S_1(B)$")
        ax.plot(t, s2a_b, "--", color=plotting.BLUE, lw=1.0, alpha=0.8, label=r"Boson $S_2(A/B)$")
        ax.plot(t[::stride], s2b_b[::stride], "s", mfc="none", mec=plotting.BLUE, ms=3.2, alpha=0.8)

        ax.plot(t, s1a_f, "-", color=plotting.RUST, lw=1.35, label=r"Fermion $S_1(A)$")
        ax.plot(t[::stride], s1b_f[::stride], "o", mfc="none", mec=plotting.RUST, ms=4.2, label=r"Fermion $S_1(B)$")
        ax.plot(t, s2a_f, "--", color=plotting.RUST, lw=1.0, alpha=0.8, label=r"Fermion $S_2(A/B)$")
        ax.plot(t[::stride], s2b_f[::stride], "s", mfc="none", mec=plotting.RUST, ms=3.2, alpha=0.8)

        ax.set_xlabel(r"time $t$")
        ax.set_ylabel(r"Entanglement entropy (nats)")
        ax.set_title(r"(a) Kähler bipartition ($|A|=3, |B|=5$)")
        ax.set_xlim(0.0, 5.05)
        ax.set_ylim(-0.05, 2.28)
        ax.legend(loc="upper left", ncol=1, fontsize=6.4, handlelength=1.4, borderpad=0.2)

        # Inset: exact A vs B Schmidt weights at final time, cleanly in upper-right whitespace
        ax_in = ax.inset_axes([0.55, 0.60, 0.42, 0.36])
        ax_in.set_facecolor("white")
        last = k_rows[-1]
        k_idx = np.array([1, 2, 3])
        qA = np.array([float(last[f"q{i}_A_boson"]) for i in range(3)])
        qB = np.array([float(last[f"q{i}_B_boson"]) for i in range(3)])
        pA = np.array([float(last[f"p{i}_A_fermion"]) for i in range(3)])
        pB = np.array([float(last[f"p{i}_B_fermion"]) for i in range(3)])
        ax_in.plot(k_idx, qA, "s-", color=plotting.BLUE, ms=3.5, lw=0.9, label=r"Boson $q_k$")
        ax_in.plot(k_idx, qB, "o", mfc="none", mec=plotting.INK, ms=5.2, mew=0.8)
        ax_in.plot(k_idx, pA, "^-", color=plotting.RUST, ms=3.5, lw=0.9, label=r"Ferm. $p_k$")
        ax_in.plot(k_idx, pB, "o", mfc="none", mec=plotting.INK, ms=5.2, mew=0.8)
        max_ab = max(
            max(float(r["max_ab_err_boson"]) for r in k_rows),
            max(float(r["max_ab_err_fermion"]) for r in k_rows),
        )
        ax_in.text(
            0.05,
            0.08,
            rf"$\max|A-B| = {max_ab:.1e}$",
            transform=ax_in.transAxes,
            fontsize=5.7,
            color=plotting.INK,
        )
        ax_in.set_xticks([1, 2, 3])
        ax_in.set_ylim(-0.02, 0.25)
        ax_in.set_xlabel(r"mode $k$", fontsize=6.6, labelpad=1)
        ax_in.set_ylabel(r"$q_k,\; p_k$", fontsize=6.6, labelpad=1)
        ax_in.tick_params(labelsize=6.1)

        # --- Panel (b): 2409.11628 Mp(2) / Spin(4) 2pi sign flip + interference ---
        ax = axes[1]
        th = np.array([float(r["theta_over_pi"]) for r in r_rows])
        re_b = np.array([float(r["re_ov_boson"]) for r in r_rows])
        re_b_ed = np.array([float(r["re_ov_boson_ed"]) for r in r_rows])
        re_f = np.array([float(r["re_ov_fermion"]) for r in r_rows])
        re_f_ed = np.array([float(r["re_ov_fermion_ed"]) for r in r_rows])
        cov_b = np.array([float(r["cov_dist_boson"]) for r in r_rows])
        cov_b_norm = cov_b / max(float(np.max(cov_b)), 1.0)

        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7, zorder=0)
        ax.axvline(2.0, color=plotting.GRAY, ls="--", lw=0.8, zorder=0)
        ax.plot(th, re_b, "-", color=plotting.BLUE, lw=1.35, label=r"Boson $\mathrm{Re}\langle\psi_0|\psi_\theta\rangle$")
        ax.plot(th[::5], re_b_ed[::5], "o", mfc="none", mec=plotting.BLUE, ms=3.8, label="Boson ED")
        ax.plot(th, re_f, "-", color=plotting.RUST, lw=1.25, label=r"Ferm. $\mathrm{Re}\langle\psi_0|\psi_\theta\rangle$")
        ax.plot(th[::5], re_f_ed[::5], "x", color=plotting.RUST, ms=3.8, label="Ferm. ED")
        ax.plot(th, cov_b_norm, ":", color=plotting.INK, lw=1.15, label=r"$\|\Delta\Gamma_b\|/\max$")
        ax.annotate(
            r"$\theta=2\pi$: $\Delta\Gamma=0$, ket $=-1$",
            xy=(2.02, -1.0),
            xytext=(2.30, -1.11),
            fontsize=6.4,
            color=plotting.INK,
            arrowprops={"arrowstyle": "->", "color": plotting.INK, "lw": 0.75},
        )
        ax.set_xlabel(r"rotation angle $\theta / \pi$")
        ax.set_ylabel(r"Overlap / normalized $\Delta\Gamma$")
        ax.set_title(r"(b) $\mathrm{Mp}(2)$ & $\mathrm{Spin}(4)$ $2\pi$ sign flip")
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-1.22, 1.56)
        leg_b = ax.legend(
            loc="upper center",
            ncol=2,
            fontsize=6.1,
            columnspacing=0.7,
            handlelength=1.3,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
        )
        leg_b.set_zorder(5)

        # Inset: two-path Gaussian interference fringe in clean lower-left whitespace
        ax_f = ax.inset_axes([0.07, 0.08, 0.31, 0.29])
        ax_f.set_facecolor("white")
        ax_f.set_zorder(6)
        phi = np.array([float(r["phi_over_pi"]) for r in f_rows])
        n_2pi = np.array([float(r["norm_2pi_pair"]) for r in f_rows])
        n_2pi_ed = np.array([float(r["norm_2pi_pair_ed"]) for r in f_rows])
        n_dst = np.array([float(r["norm_distinct"]) for r in f_rows])
        n_dst_ed = np.array([float(r["norm_distinct_ed"]) for r in f_rows])
        ax_f.plot(phi, n_2pi, "-", color=plotting.BLUE, lw=1.0, label=r"$2\pi$ pair")
        ax_f.plot(phi[::8], n_2pi_ed[::8], "o", mfc="none", mec=plotting.BLUE, ms=2.4)
        ax_f.plot(phi, n_dst, "-", color=plotting.RUST, lw=1.0, label=r"$U_1+e^{i\phi}U_2$")
        ax_f.plot(phi[::8], n_dst_ed[::8], "x", color=plotting.RUST, ms=2.6)
        ax_f.set_xlabel(r"$\phi/\pi$", fontsize=6.2, labelpad=1)
        ax_f.set_ylabel(r"$\|\Psi\|^2$", fontsize=6.2, labelpad=1)
        ax_f.set_ylim(-0.15, 2.95)
        ax_f.tick_params(labelsize=5.7)
        ax_f.legend(loc="upper center", ncol=2, fontsize=4.9, columnspacing=0.4, handlelength=0.8, borderpad=0.15)

        # --- Panel (c): 1707.05902 U_3 parity-filter superposition interference ---
        ax = axes[2]
        al = np.array([float(r["alpha"]) for r in u_rows])
        nr = np.array([float(r["norm_ratio"]) for r in u_rows])
        nr_ed = np.array([float(r["norm_ratio_ed"]) for r in u_rows])
        nu3 = np.array([float(r["n_u3"]) for r in u_rows])
        ned = np.array([float(r["n_ed"]) for r in u_rows])
        x2u = np.array([float(r["x2_u3"]) for r in u_rows])
        x2e = np.array([float(r["x2_ed"]) for r in u_rows])
        xu3 = np.array([float(r["x_u3"]) for r in u_rows])
        xed = np.array([float(r["x_ed"]) for r in u_rows])

        ax.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax.plot(al, nr, "-", color=plotting.INK, lw=1.25, label=r"$\mathcal{N}^2/\cosh(2\alpha)$")
        ax.plot(al[::5], nr_ed[::5], "o", mfc="none", mec=plotting.INK, ms=3.5)
        ax.plot(al, nu3, "-", color=plotting.BLUE, lw=1.35, label=r"$\langle \hat{n}\rangle_{U_3}$")
        ax.plot(al[::5], ned[::5], "o", mfc="none", mec=plotting.BLUE, ms=3.8)
        ax.plot(al, x2u, "-", color=plotting.RUST, lw=1.3, label=r"$\langle x^2\rangle_{U_3}$")
        ax.plot(al[::5], x2e[::5], "s", mfc="none", mec=plotting.RUST, ms=3.5)
        ax.plot(al, xu3, "--", color="#2E7D32", lw=1.25, label=r"$\langle x\rangle_{U_3}$ (odd)")
        ax.plot(al[::5], xed[::5], "^", mfc="none", mec="#2E7D32", ms=3.5)

        ax.text(0.03, 0.05, r"odd cat ($\alpha\to -\infty$)", transform=ax.transAxes, fontsize=6.5, color=plotting.GRAY)
        ax.text(0.60, 0.05, r"even cat ($\alpha\to +\infty$)", transform=ax.transAxes, fontsize=6.5, color=plotting.GRAY)
        ax.set_xlabel(r"filter parameter $\alpha$")
        ax.set_ylabel(r"Normalized expectation / norm")
        ax.set_title(r"(c) $U_3 = \cosh\alpha + \sinh\alpha\,P$ vs ED")
        ax.set_xlim(-2.55, 2.55)
        ax.legend(loc="upper right", fontsize=6.7, handlelength=1.4)

        plotting.savepdf(fig, outdir / "fig1_kahler_metaplectic_u3.pdf")
        plt.close(fig)


def plot_fig2(outdir: Path) -> None:
    s_rows = _read_csv(outdir / "fig2_two_impurity_kondo_R.csv")
    p_rows = _read_csv(outdir / "fig2_two_impurity_kondo_profiles.csv")
    L_val = int(s_rows[0]["L"])

    def _get(tag: str):
        sub = sorted([r for r in s_rows if r["regime"] == tag], key=lambda r: int(r["R"]))
        R = np.array([int(r["R"]) for r in sub])
        s12 = np.array([float(r["S1S2"]) for r in sub])
        chi = np.array([float(r["sum_chi1"]) for r in sub])
        tot = np.array([float(r["total_sum"]) for r in sub])
        err = np.array([float(r["sum_err"]) for r in sub])
        return R, s12, chi, tot, err

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))

        # --- Panel (a): Normal 1D Metal Bath (U = 0) ---
        ax = axes[0]
        ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)

        R_n1, s12_n1, chi_n1, tot_n1, err_n1 = _get("normal_J1.4")
        R_n2, s12_n2, chi_n2, tot_n2, err_n2 = _get("normal_J2.0")

        ax.plot(R_n1, s12_n1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.0, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4$)")
        ax.plot(R_n1, chi_n1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.0, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
        ax.plot(R_n2, s12_n2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.0$)")
        ax.plot(R_n2, chi_n2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.0$)")
        ax.plot(R_n2, tot_n2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.0$)")

        ax.set_xlabel(r"impurity separation $R$")
        ax.set_ylabel(r"Spin correlation")
        ax.set_title(rf"(a) Normal 1D bath ($U=0,\; L={L_val}$)")
        ax.set_xlim(0.6, float(np.max(R_n2)) + 0.4)
        ax.set_ylim(-0.84, 0.34)
        ax.legend(
            loc="upper center",
            ncol=2,
            fontsize=6.0,
            columnspacing=0.65,
            handlelength=1.35,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
        )

        # --- Panel (b): Attractive SC Bath (U = 2.0, YSR competition) ---
        ax = axes[1]
        ax.axhline(-0.75, color=plotting.GRAY, ls="--", lw=0.85, label=r"Singlet sum $-3/4$")
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)

        R_s1, s12_s1, chi_s1, tot_s1, err_s1 = _get("sc_J1.4")
        R_s2, s12_s2, chi_s2, tot_s2, err_s2 = _get("sc_J2.6")

        ax.plot(R_s1, s12_s1, "--o", color=plotting.BLUE, mfc="none", ms=3.8, lw=1.05, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=1.4 < J_c$)")
        ax.plot(R_s1, chi_s1, "--s", color=plotting.RUST, mfc="none", ms=3.5, lw=1.05, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=1.4$)")
        ax.plot(R_s2, s12_s2, "-o", color=plotting.BLUE, ms=4.0, lw=1.35, label=r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{S}_2\rangle$ ($J=2.6 > J_c$)")
        ax.plot(R_s2, chi_s2, "-s", color=plotting.RUST, ms=3.8, lw=1.35, label=r"$\sum_j\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle$ ($J=2.6$)")
        ax.plot(R_s2, tot_s2, "-", color=plotting.INK, lw=1.25, label=r"Sum ($J=2.6$)")

        ax.set_xlabel(r"impurity separation $R$")
        ax.set_ylabel(r"Spin correlation")
        ax.set_title(rf"(b) Attractive SC bath ($U=2.0,\; L={L_val}$)")
        ax.set_xlim(0.6, float(np.max(R_s2)) + 0.4)
        ax.set_ylim(-0.84, 0.08)
        ax.legend(loc="center right", fontsize=6.4, handlelength=1.4)

        # --- Panel (c): Site-resolved screening cloud + SC pairing texture + sum-rule residual inset ---
        ax = axes[2]
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6, zorder=0)
        R_prof = int(p_rows[0]["R"])
        ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)
        ax.axvline(R_prof, color=plotting.GRAY, ls="--", lw=0.75, zorder=0)

        for tag, col, mk, lbl in [
            ("normal_J2.0", plotting.BLUE, "o", r"Normal $\chi_{1,j}$ ($J=2.0$)"),
            ("sc_J1.4", "#2E7D32", "^", r"SC $\chi_{1,j}$ ($J=1.4 < J_c$)"),
            ("sc_J2.6", plotting.RUST, "s", r"SC $\chi_{1,j}$ ($J=2.6 > J_c$)"),
        ]:
            sub = sorted([r for r in p_rows if r["regime"] == tag], key=lambda r: int(r["rel_site"]))
            x_rel = np.array([int(r["rel_site"]) for r in sub])
            chi1 = np.array([float(r["chi1"]) for r in sub])
            ax.plot(x_rel, chi1, f"-{mk}", color=col, mfc="none" if mk == "^" else col, ms=3.3, lw=1.15, label=lbl)

        sub_sc2 = sorted([r for r in p_rows if r["regime"] == "sc_J2.6"], key=lambda r: int(r["rel_site"]))
        x_sc2 = np.array([int(r["rel_site"]) for r in sub_sc2])
        d_sc2 = np.array([float(r["Delta_j"]) for r in sub_sc2])
        ax.plot(x_sc2, d_sc2, ":", color=plotting.INK, lw=1.25, label=r"SC $\Delta_j$ ($J=2.6$, $\pi$-domain)")

        ax.set_xlabel(r"relative site $j - j_1$ ($j_2 - j_1 = " + str(R_prof) + r"$)")
        ax.set_ylabel(r"$\langle\mathbf{S}_1\!\cdot\!\mathbf{s}_j\rangle,\;\Delta_j$")
        ax.set_title(rf"(c) Screening cloud & pairing ($R={R_prof}$)")
        ax.set_xlim(-6.5, R_prof + 6.5)
        ax.set_ylim(-0.52, 0.72)
        ax.legend(loc="lower right", fontsize=6.1, handlelength=1.35)

        # Inset: Singlet sum-rule residual |<S1.S2> + sum <S1.sj> + 3/4| across R
        ax_e = ax.inset_axes([0.55, 0.59, 0.42, 0.37])
        ax_e.set_facecolor("white")
        ax_e.set_zorder(6)
        ax_e.semilogy(R_n2, err_n2, "-o", color=plotting.BLUE, ms=2.6, lw=0.9, label="Norm.")
        ax_e.semilogy(R_s1, err_s1, "--^", color="#2E7D32", ms=2.6, lw=0.9, label="SC<")
        ax_e.semilogy(R_s2, err_s2, "-s", color=plotting.RUST, ms=2.6, lw=0.9, label="SC>")
        ax_e.set_xlabel(r"$R$", fontsize=6.4, labelpad=1)
        ax_e.set_ylabel(r"$|\Sigma_1 + \frac{3}{4}|$", fontsize=6.4, labelpad=1)
        ax_e.tick_params(labelsize=5.9)
        ax_e.set_ylim(3.0e-5, 3.0e-2)
        ax_e.legend(loc="lower left", fontsize=5.3, handlelength=0.95, borderpad=0.15)

        plotting.savepdf(fig, outdir / "fig2_two_impurity_kondo_joint.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce FlowNGS foundations (2010.15518, 2409.11628, 1707.05902 U_3) & §4 Two-Impurity Kondo."
    )
    parser.add_argument("--L-kondo", type=int, default=20, help="Even bath length L for two-impurity Kondo (default: 20; 60 on tqog01).")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output directory for CSVs and PDFs.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PDFs from saved CSVs without recomputing.")
    args = parser.parse_args()

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    if not args.plot_only:
        with jax.enable_x64():
            t0 = time.perf_counter()
            k_rows, k_sum = compute_fig1_kahler()
            _write_csv(outdir / "fig1_kahler_bipartition.csv", k_rows)
            print(
                f"[Fig 1a · 2010.15518] ({time.perf_counter()-t0:.1f}s) "
                f"max|S_A-S_B| boson={k_sum['max_S_err_b']:.2e}, fermion={k_sum['max_S_err_f']:.2e}; "
                f"max|spec_A-spec_B| boson={k_sum['max_spec_err_b']:.2e}, fermion={k_sum['max_spec_err_f']:.2e}",
                flush=True,
            )

            t1 = time.perf_counter()
            r_rows, f_rows, m_sum = compute_fig1_metaplectic()
            _write_csv(outdir / "fig1_metaplectic_rotation.csv", r_rows)
            _write_csv(outdir / "fig1_metaplectic_fringe.csv", f_rows)
            print(
                f"[Fig 1b · 2409.11628] ({time.perf_counter()-t1:.1f}s) "
                f"theta=2pi: boson={m_sum['ov_2pi_boson']:+.12f} (dGamma={m_sum['cov_dist_2pi_boson']:.1e}), "
                f"fermion={m_sum['ov_2pi_fermion']:+.12f}; "
                f"max ED err boson={m_sum['max_err_b']:.2e}, fermion={m_sum['max_err_f']:.2e}, "
                f"fringe={m_sum['max_fringe_err']:.2e}",
                flush=True,
            )

            t2 = time.perf_counter()
            u_rows, u_sum = compute_fig1_u3()
            _write_csv(outdir / "fig1_u3_parity_filter.csv", u_rows)
            print(
                f"[Fig 1c · 1707.05902 U_3] ({time.perf_counter()-t2:.1f}s) "
                f"<P>_G={u_sum['p_expect']:+.6f}, max ED err={u_sum['max_u3_err']:.2e}",
                flush=True,
            )

            t3 = time.perf_counter()
            s_rows, p_rows, j_sum = compute_fig2_two_impurity_kondo(args.L_kondo)
            _write_csv(outdir / "fig2_two_impurity_kondo_R.csv", s_rows)
            _write_csv(outdir / "fig2_two_impurity_kondo_profiles.csv", p_rows)
            print(
                f"[Fig 2 · §4 Two-Impurity Kondo] ({time.perf_counter()-t3:.1f}s) "
                f"L={int(j_sum['L'])}, R=1..{int(j_sum['R_max'])}, "
                f"max|Sigma_1 + 3/4| normal={j_sum['max_sum_err_normal']:.2e}, sc={j_sum['max_sum_err_sc']:.2e}",
                flush=True,
            )

    plot_fig1(outdir)
    plot_fig2(outdir)
    print(f"Saved PDFs & CSVs in {outdir} ({time.perf_counter() - t_all:.1f}s total).")


if __name__ == "__main__":
    main()
