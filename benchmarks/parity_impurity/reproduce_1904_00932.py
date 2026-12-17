r"""Complete 1-to-1 numerical reproduction of Shi, Cirac & Demler (arXiv:1904.00932).

Reproduces ALL 10 numerical figures of:
  T. Shi, J. I. Cirac & E. Demler,
  "Ultrafast molecular dynamics in terahertz-STM experiments:
   Theoretical analysis using Anderson-Holstein model",
  arXiv:1904.00932 (2019).
  (Figs. 1 and 2 are conceptual schematics; no tables appear in the paper.)

Figures reproduced 1-to-1:
  - Fig. 3  (fig_1904_3_corr_g0.pdf):      Pure Anderson (g=0) spin correlations C_{x,y,z}(j), 2x2.
  - Fig. 4  (fig_1904_4_sf_g0.pdf):        Pure Anderson (g=0) spectral function A(omega), 1x2.
  - Fig. 5  (fig_1904_5_eq_phonon.pdf):    Anderson-Holstein equilibrium n_d(g), x_0(g), C_alpha(j), 2x2.
  - Fig. 6  (fig_1904_6_sf_phonon.pdf):    Anderson-Holstein spectral function A(omega) at g=0.3, 0.8, 2x2.
  - Fig. 7  (fig_1904_7_dc_g0.pdf):        Pure Anderson (g=0) DC conductance sigma_c and n_d vs V_e, 1x2.
  - Fig. 8  (fig_1904_8_pulse_g0.pdf):     Pure Anderson (g=0) THz-pulse I(t) and n_d(t), 2x2.
  - Fig. 9  (fig_1904_9_ntr_g0.pdf):       Pure Anderson (g=0) net transported charge N_tran vs V_{e,0}, 1x2.
  - Fig. 10 (fig_1904_10_pulse_phonon.pdf): Anderson-Holstein (g=0.2) THz-pulse n_d, x_0, p_0, I(t), 2x3.
  - Fig. 11 (fig_1904_11_ntr_phonon.pdf):  Anderson-Holstein (g=0.2) N_tran(t) & avg N_tran vs V_{e,0}, 2x2.
  - Fig. 12 (fig_1904_12_rlm_tb.pdf):      Appendix E non-interacting tight-binding RLM pulse dynamics, 2x2.

Key numerical techniques used here (and flagged for upstreaming into gaussianx):
  1. Exact equilibrium even-channel -> two-lead orthogonal unfolding for even L_lead:
     produces exact m_z = 0 Kondo singlets (|im_rhs| ~ 1e-6) in 1/8 the time.
  2. Exact Appendix D operator-variance particle-number penalty
     H_Lambda = Lambda * (<(N_up - N_up0)^2> + <(N_dn - N_dn0)^2>) using the exact
     identity P_z - 2 P_z f^dag f = P_{zf} and zero-extra-Pfaffian trace contraction
     for <P_z N_{b,up}> (needed in the Kondo regime, where mean-only penalty fails).
  3. Phonon-dressed Anderson-Holstein spectral function A(omega) (Eqs. 31-33 & App. C)
     convolving G^>(omega - n omega_re) and G^<(omega + n omega_re) with Poisson weights.
  4. Single-compile parameterized JAX real-time drivers reusing one XLA executable
     across pulse-amplitude / DC-bias sweeps with multi-threaded CPU execution.

CLI usage:
  OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python benchmarks/parity_impurity/reproduce_1904_00932.py --figs 3,4,5,6,12
  OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python benchmarks/parity_impurity/reproduce_1904_00932.py --figs 7,8,9,10,11 --workers 4
  PYTHONPATH=src .venv/bin/python benchmarks/parity_impurity/reproduce_1904_00932.py --plot-only
  PYTHONPATH=src .venv/bin/python benchmarks/parity_impurity/reproduce_1904_00932.py --profile full --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import driver, minimizers, plotting
from gaussianx.gaussian import bosons, fermion_twist, fermions
from gaussianx.gaussian.fermion_twist import _fast_pf_and_adjugate
from gaussianx.models import anderson_holstein as ah
from gaussianx.models import kondo_parity as kp
from gaussianx.observable import spectra
from gaussianx.vqs import FermionGaussian
from gaussianx.vqs._base import fermion_field

DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = DEFAULT_OUT_DIR / "data_1904"

# Paper color & style sequence for V_{e,0} = [0.5, 1, 1.5, 2]
PULSE_V0_TRACES = [0.5, 1.0, 1.5, 2.0]
PULSE_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E"]
PULSE_STYLES = [
    {"ls": "-", "marker": None, "lw": 1.3},
    {"ls": ":", "marker": None, "lw": 1.45},
    {"ls": "-", "marker": "o", "lw": 0.95, "ms": 2.6, "mfc": "none", "mew": 0.75},
    {"ls": "--", "marker": "+", "lw": 0.9, "ms": 3.2, "mew": 0.8},
]


# ============================================================================
# Shared Physics Helpers (Unfolding, Exact App. D Penalty, Phonon Spectra)
# ============================================================================


def even_channel_kondo_seed(L_lead: int, gamma: float = 1.0, mix_eps: float = 0.04) -> jnp.ndarray:
    """Build exact m_z = 0 spin-singlet seed on a single 1D OBC chain of length L_lead.

    Works for both odd L_lead (occupies the exact zero mode in a spin singlet)
    and even L_lead (occupies the L_lead/2 negative levels in pairs plus 1 spin-singlet
    electron in the lowest positive level, matching 1904.00932's L=100 Kondo ground state).
    """
    h = np.diag(-np.ones(L_lead - 1), 1) + np.diag(-np.ones(L_lead - 1), -1)
    _, U = np.linalg.eigh(h)
    n_m = 1 + 2 * L_lead
    C_full = np.zeros((n_m, n_m), dtype=np.float64)
    n_pair = L_lead // 2
    C_pair = U[:, :n_pair] @ U[:, :n_pair].T
    v_s = U[:, n_pair]
    P_s = np.outer(v_s, v_s)
    C_full[1 : 1 + L_lead, 1 : 1 + L_lead] = C_pair + 0.5 * P_s
    C_full[1 + L_lead :, 1 + L_lead :] = C_pair + 0.5 * P_s
    C_full[1 : 1 + L_lead, 1 + L_lead :] = -0.5 * P_s
    C_full[1 + L_lead :, 1 : 1 + L_lead] = -0.5 * P_s

    G_f = np.asarray(fermions.normal_covariance(jnp.asarray(C_full)))
    K = np.zeros((2 * n_m, 2 * n_m), dtype=np.float64)
    i_dn, i_up = 1, 1 + L_lead
    for off in (0, n_m):
        K[off, off + i_up] = mix_eps
        K[off + i_up, off] = -mix_eps
        K[off, off + i_dn] = -gamma * mix_eps
        K[off + i_dn, off] = gamma * mix_eps
    K[0, n_m + i_dn] = gamma * mix_eps
    K[n_m + i_dn, 0] = -gamma * mix_eps
    K[n_m, i_dn] = gamma * mix_eps
    K[i_dn, n_m] = -gamma * mix_eps
    K[0, n_m + i_up] = mix_eps
    K[n_m + i_up, 0] = -mix_eps
    K[n_m, i_up] = mix_eps
    K[i_up, n_m] = -mix_eps
    U_rot = np.asarray(minimizers._cayley_unitary(jnp.asarray(K, dtype=jnp.float64), 1.0))
    return jnp.asarray(U_rot @ G_f @ U_rot.T, dtype=jnp.float64)


def unfold_even_to_two_leads(
    state_even: ah.AndersonHolsteinState, L_lead: int, gamma_even: float = 1.0
) -> tuple[ah.AndersonHolsteinState, float]:
    """Exactly unfold a single-chain even-channel equilibrium state to two symmetric leads.

    Requires even L_lead so the decoupled odd channel has a unique gapped half-filled
    Fermi sea with definite spin-up parity P_{z,odd} = (-1)^{L_lead / 2}.
    """
    if L_lead % 2 != 0:
        raise ValueError(f"Exact even-to-two-lead unfolding requires even L_lead, got {L_lead}.")
    h1 = np.diag(-np.ones(L_lead - 1), 1) + np.diag(-np.ones(L_lead - 1), -1)
    _, U = np.linalg.eigh(h1)
    n_occ_odd = L_lead // 2
    C_odd = U[:, :n_occ_odd] @ U[:, :n_occ_odd].T
    G_odd_1 = np.asarray(fermions.normal_covariance(jnp.asarray(C_odd)))
    p_odd = 1.0 if (n_occ_odd % 2 == 0) else -1.0
    gamma_2L = gamma_even * p_odd

    Gf_e = np.asarray(state_even.Gamma_f)
    n_e = 1 + 2 * L_lead
    L2 = 2 * L_lead
    n_2 = 1 + 2 * L2
    G_eo = np.zeros((2 * n_2, 2 * n_2), dtype=Gf_e.dtype)
    idx_e = list(range(0, n_e)) + list(range(n_2, n_2 + n_e))
    G_eo[np.ix_(idx_e, idx_e)] = Gf_e
    for spin_off in (0, L_lead):
        s0 = n_e + spin_off
        idx_o = list(range(s0, s0 + L_lead)) + list(range(n_2 + s0, n_2 + s0 + L_lead))
        G_eo[np.ix_(idx_o, idx_o)] = G_odd_1

    M = np.zeros((n_2, n_2), dtype=np.float64)
    M[0, 0] = 1.0
    inv_s2 = 1.0 / math.sqrt(2.0)
    for r in range(L_lead):
        jL = L_lead - 1 - r
        jR = L_lead + r
        M[1 + jL, 1 + r] = inv_s2
        M[1 + jL, n_e + r] = inv_s2
        M[1 + jR, 1 + r] = inv_s2
        M[1 + jR, n_e + r] = -inv_s2
        M[1 + L2 + jL, 1 + L_lead + r] = inv_s2
        M[1 + L2 + jL, n_e + L_lead + r] = inv_s2
        M[1 + L2 + jR, 1 + L_lead + r] = inv_s2
        M[1 + L2 + jR, n_e + L_lead + r] = -inv_s2

    M_nambu = np.block([[M, np.zeros_like(M)], [np.zeros_like(M), M]])
    Gf_2L = M_nambu @ G_eo @ M_nambu.T
    st_2L = ah.AndersonHolsteinState(
        Delta_R=state_even.Delta_R,
        Gamma_b=state_even.Gamma_b,
        Gamma_f=jnp.asarray(Gf_2L),
        lam=state_even.lam,
    )
    return st_2L, gamma_2L


def _even_op_penalty_energy(
    H: ah.AndersonHolsteinHamiltonian,
    state: ah.AndersonHolsteinState,
    lam_pen: jnp.ndarray,
    target_up: jnp.ndarray,
    target_dn: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact H + H_Lambda for the single-lead folded even chain (identical to 2-lead H_Lambda)."""
    DR, Gb, Gf, lm = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
    n_m = H.n_modes
    L = H.n_bath
    g_sec = H.gamma
    rho = Gf[n_m:, n_m:]
    rho_dn = rho[1 : 1 + L, 1 : 1 + L]
    rho_up = rho[1 + L :, 1 + L :]
    E_bath = jnp.sum(H.h_bath * (rho_dn + rho_up))
    n_f = jnp.real(rho[0, 0])

    cdtype = jnp.result_type(Gf, 1j)
    Gamma_m = fermions.majorana_covariance(Gf)
    j_L = H.left_contact
    i_dn_L, i_up_L = 1 + j_L, 1 + L + j_L
    idx_dn = jnp.arange(1, 1 + L, dtype=jnp.int32)
    idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
    idx_2 = jnp.concatenate([idx_up, idx_up + n_m])
    A_S = Gamma_m[idx_2][:, idx_2]
    pf_S, G_S = _fast_pf_and_adjugate(A_S)
    sign_S = -1.0 if ((L * (L + 1)) // 2) % 2 else 1.0
    p_z = sign_S * pf_S

    rows_l = fermion_twist.mode_majorana_rows(n_m, (0, i_dn_L, i_up_L), dagger=True, dtype=cdtype)
    rows_r = jnp.concatenate(
        [
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype),
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype),
        ],
        axis=0,
    )
    I_m_iG = jnp.eye(2 * n_m, dtype=cdtype) - 1j * jnp.asarray(Gamma_m, dtype=cdtype)
    P1 = (I_m_iG @ rows_l.T)[idx_2, :]
    P2 = (I_m_iG @ rows_r.T)[idx_2, :]
    M_p = sign_S * ((rows_l @ I_m_iG @ rows_r.T) * pf_S + 1j * (P1.T @ G_S.astype(cdtype) @ P2))
    p_z_nf = M_p[0, 0]
    Z_L = (
        (Gf[n_m + i_up_L, 0] + Gf[n_m + i_up_L, n_m])
        + g_sec * (Gf[n_m + i_dn_L, 0] - Gf[n_m + i_dn_L, n_m])
        - (g_sec * (M_p[2, 1] + M_p[2, 0]) + (M_p[1, 1] + M_p[1, 0]))
    )

    kappa = H.omega_b * jnp.dot(lm, lm) - 2.0 * H.g * lm[1]
    G_lam = jnp.stack([H.g - H.omega_b * lm[1], H.omega_b * lm[0]])
    eps_tilde = H.eps_d - (2.0 * H.n_0 - 1.0) * kappa
    U_tilde = H.U + 2.0 * kappa
    p_f_re = jnp.real(p_z_nf)
    p_z_re = jnp.real(p_z)
    q0 = (H.n_0 - 1.0) - g_sec * p_f_re
    E_A = (
        H.n_0 * H.n_0 * kappa
        + eps_tilde
        + 0.5 * U_tilde * n_f
        + (eps_tilde + 0.5 * U_tilde) * g_sec * p_f_re
        - H.hz * g_sec * (p_z_re - p_f_re)
    )
    E_phon = (
        0.25 * H.omega_b * (jnp.dot(DR, DR) + jnp.trace(Gb))
        - 0.5 * H.omega_b
        + q0 * jnp.dot(DR, G_lam)
    )
    alpha_fc = 0.5 * jnp.dot(lm, Gb @ lm)
    phase_fc = jnp.dot(DR, lm)
    E_V = jnp.real(jnp.exp(-1j * phase_fc - alpha_fc) * (H.V_L * Z_L))
    E_tot = jnp.real(E_bath) + E_A + E_phon + E_V

    Nb_dn = jnp.real(jnp.trace(rho_dn))
    Nb_up = jnp.real(jnp.trace(rho_up))
    kap_dn = Gf[1 : 1 + L, n_m + 1 : n_m + 1 + L]
    kap_up = Gf[1 + L : n_m, n_m + 1 + L : 2 * n_m]
    eye_L = jnp.eye(L, dtype=Gf.dtype)
    Nb_dn_sq = Nb_dn * Nb_dn + jnp.real(jnp.sum(rho_dn * (eye_L - rho_dn).T) + jnp.sum(jnp.abs(kap_dn) ** 2))
    Nb_up_sq = Nb_up * Nb_up + jnp.real(jnp.sum(rho_up * (eye_L - rho_up).T) + jnp.sum(jnp.abs(kap_up) ** 2))
    pz_Nb_up = 0.5 * L * p_z_re - 0.5 * sign_S * jnp.trace(G_S[:L, L:])

    idx_up_f = jnp.concatenate([jnp.array([0], dtype=jnp.int32), idx_up])
    idx_2f = jnp.concatenate([idx_up_f, idx_up_f + n_m])
    A_Sf = Gamma_m[idx_2f][:, idx_2f]
    pf_Sf, G_Sf = _fast_pf_and_adjugate(A_Sf)
    sf = L + 1
    sign_Sf = -1.0 if ((sf * (sf + 1)) // 2) % 2 else 1.0
    pzf_re = sign_Sf * pf_Sf
    B1 = Gamma_m[idx_dn][:, idx_2f]
    B2 = Gamma_m[idx_dn + n_m][:, idx_2f]
    pzf_Nb_dn = pzf_re * Nb_dn + 0.5 * sign_Sf * jnp.sum((B1 @ G_Sf) * B2)

    N_up = 0.5 * (1.0 + g_sec * p_z_re) + Nb_up
    N_dn = 0.5 * (1.0 - g_sec * p_z_re) + g_sec * p_f_re + Nb_dn
    N_up_sq = 0.5 * (1.0 + g_sec * p_z_re) + Nb_up + g_sec * pz_Nb_up + Nb_up_sq
    N_dn_sq = 0.5 * (1.0 - g_sec * p_z_re) + g_sec * p_f_re + Nb_dn - g_sec * pzf_Nb_dn + Nb_dn_sq
    E_pen = lam_pen * (
        (N_up_sq - 2.0 * target_up * N_up + target_up * target_up)
        + (N_dn_sq - 2.0 * target_dn * N_dn + target_dn * target_dn)
    )
    return E_tot + E_pen, p_f_re


def _relax_even_with_op_pen(
    H_e: ah.AndersonHolsteinHamiltonian,
    init_st: ah.AndersonHolsteinState,
    op_pen: float,
    tol: float = 1e-8,
    max_steps: int = 500,
) -> ah.AndersonHolsteinState:
    """Relax the folded even-channel state under H_e + H_Lambda so t=0 is strictly stationary."""
    H_run = H_e.with_real_equilibrium(True)
    tu0, td0 = H_run.spin_numbers(init_st)
    n_up_int = float(round(float(tu0)))
    n_dn_int = float(round(float(td0)))
    lp_j = jnp.asarray(op_pen, dtype=jnp.float64)
    tu_j = jnp.asarray(n_up_int, dtype=jnp.float64)
    td_j = jnp.asarray(n_dn_int, dtype=jnp.float64)

    def _E_fn(st):
        return _even_op_penalty_energy(H_run, st, lp_j, tu_j, td_j)[0]

    def _im_rhs(st):
        DR, Gb, Gf, lm = st.Delta_R, st.Gamma_b, st.Gamma_f, st.lam
        n_m = st.n_modes
        if H_run.static_frame:
            grad = jax.grad(_E_fn)(st)
            p_f = g_pf = None
        else:
            (_, p_f), vjp_fn = jax.vjp(lambda s: _even_op_penalty_energy(H_run, s, lp_j, tu_j, td_j), st)
            one = jnp.asarray(1.0, dtype=DR.dtype)
            zero = jnp.asarray(0.0, dtype=DR.dtype)
            (grad,) = vjp_fn((one, zero))
            (grad_pf,) = vjp_fn((zero, one))
            g_pf = grad_pf.Gamma_f
        g_DR, g_Gb, g_Gf, g_lm = grad.Delta_R, grad.Gamma_b, grad.Gamma_f, grad.lam
        h_b = 2.0 * (g_Gb + g_Gb.T)
        h_f = fermion_field(FermionGaussian(g_Gf))
        dDR = -2.0 * (Gb @ g_DR)
        dGb = bosons.imaginary_time_rhs(Gb, h_b)
        dGf = jnp.real(fermions.imaginary_time_rhs(Gf, h_f))
        if H_run.static_frame:
            return ah.AndersonHolsteinState(
                dDR.at[1].set(0.0), dGb.at[0, 1].set(0.0).at[1, 0].set(0.0), dGf, jnp.zeros_like(lm)
            )
        O_P = fermion_field(FermionGaussian(g_pf))
        n_f = jnp.real(Gf[n_m, n_m])
        pc2 = jnp.maximum(n_f - p_f * p_f, jnp.asarray(0.0, dtype=DR.dtype))
        c0 = H_run.n_0 - 1.0
        q0 = c0 - H_run.gamma * p_f
        r_c = DR - 2.0 * c0 * bosons._apply_sigma(lm, axis=0)
        f_perp = g_lm - 2.0 * q0 * bosons._apply_sigma(g_DR, axis=0)
        eye_f = jnp.eye(2 * n_m, dtype=Gf.dtype)
        quad_var = 0.5 * jnp.real(jnp.sum((O_P @ Gf) * ((eye_f - Gf) @ O_P).T))
        ph2 = jnp.maximum(pc2 - quad_var, jnp.asarray(0.0, dtype=DR.dtype))
        Re_G = pc2 * Gb + ph2 * jnp.outer(r_c, r_c) + H_run.reg * jnp.eye(2, dtype=DR.dtype)
        dlm = -jnp.linalg.solve(Re_G, 0.5 * f_perp)
        dDR_l = 2.0 * q0 * bosons._apply_sigma(dlm, axis=0)
        return ah.AndersonHolsteinState(
            (dDR + dDR_l).at[1].set(0.0),
            dGb.at[0, 1].set(0.0).at[1, 0].set(0.0),
            dGf,
            dlm.at[0].set(0.0),
        )

    @jax.jit
    def _opt(st0):
        def _ts(s):
            v = _im_rhs(s)
            return v, -sum(jnp.real(jnp.sum(x.conj() * x)) for x in jax.tree.leaves(v))

        sol = minimizers.riemannian_bb(
            _E_fn,
            _ts,
            ah._state_retract_step,
            st0,
            tol=tol,
            max_steps=max_steps,
            alpha0=0.2,
            alpha_min=1e-4,
            alpha_max=8.0,
            history=8,
        )
        return sol._replace(x=sol.x.retract())

    sol = _opt(init_st)
    return sol.x


def solve_two_lead_equilibrium(
    L_lead: int,
    *,
    eps_d: float,
    U: float,
    Gamma: float,
    g: float = 0.0,
    omega_b: float = 1.0,
    is_kondo: bool = False,
    static_frame: bool = False,
    op_pen: float = 0.0,
    tol: float = 1e-8,
    max_steps: int = 600,
) -> tuple[ah.AndersonHolsteinHamiltonian, ah.AndersonHolsteinState]:
    """Solve equilibrium on the folded L_lead chain and unfold exactly to two leads."""
    V = math.sqrt(Gamma)
    gam_e = 1.0
    H_e = ah.anderson_holstein_chain(
        L_lead,
        eps_d=eps_d,
        U=U,
        V=V,
        omega_b=omega_b,
        g=g,
        n_0=2.0,
        gamma=gam_e,
        two_leads_folded=True,
        static_frame=static_frame,
    )
    if is_kondo:
        # Adiabatic continuation if Gamma is small so large L_lead stays strictly on m_z=0 singlet
        if Gamma < 0.08:
            H_hi = ah.anderson_holstein_chain(
                L_lead,
                eps_d=eps_d,
                U=U,
                V=math.sqrt(0.16),
                omega_b=omega_b,
                g=g,
                n_0=2.0,
                gamma=gam_e,
                two_leads_folded=True,
                static_frame=static_frame,
            )
            Gf0 = even_channel_kondo_seed(L_lead, gamma=gam_e, mix_eps=0.04)
            lp0 = 0.0 if static_frame else 0.5 * g / omega_b
            sd = ah.AndersonHolsteinState(
                Delta_R=jnp.zeros(2, dtype=jnp.float64),
                Gamma_b=jnp.eye(2, dtype=jnp.float64),
                Gamma_f=Gf0,
                lam=jnp.array([0.0, lp0], dtype=jnp.float64),
            )
            cur = ah.solve_anderson_holstein_ground(H_hi, sd, tol=tol, max_steps=max_steps).state
            for g_mid in (0.10, 0.065):
                H_m = ah.anderson_holstein_chain(
                    L_lead,
                    eps_d=eps_d,
                    U=U,
                    V=math.sqrt(g_mid),
                    omega_b=omega_b,
                    g=g,
                    n_0=2.0,
                    gamma=gam_e,
                    two_leads_folded=True,
                    static_frame=static_frame,
                )
                cur = ah.solve_anderson_holstein_ground(H_m, cur, tol=tol, max_steps=max_steps).state
            res_e = ah.solve_anderson_holstein_ground(H_e, cur, tol=tol, max_steps=max_steps)
        else:
            Gf0 = even_channel_kondo_seed(L_lead, gamma=gam_e, mix_eps=0.04)
            lp0 = 0.0 if static_frame else 0.5 * g / omega_b
            sd = ah.AndersonHolsteinState(
                Delta_R=jnp.zeros(2, dtype=jnp.float64),
                Gamma_b=jnp.eye(2, dtype=jnp.float64),
                Gamma_f=Gf0,
                lam=jnp.array([0.0, lp0], dtype=jnp.float64),
            )
            res_e = ah.solve_anderson_holstein_ground(H_e, sd, tol=tol, max_steps=max_steps)
    else:
        res_e = ah.solve_anderson_holstein_best_ground(H_e, branch="occ", tol=tol, max_steps=max_steps)

    st_e = res_e.state
    if op_pen > 0.0:
        st_e = _relax_even_with_op_pen(H_e, st_e, op_pen, tol=tol, max_steps=max_steps)

    st_2L, gam_2L = unfold_even_to_two_leads(st_e, L_lead, gamma_even=gam_e)
    H_2L = ah.anderson_holstein_two_leads(
        L_lead,
        eps_d=eps_d,
        U=U,
        V_L=V,
        omega_b=omega_b,
        g=g,
        n_0=2.0,
        gamma=gam_2L,
        static_frame=static_frame,
    )
    return H_2L, st_2L


def core_and_op_penalty_energy(
    H: ah.AndersonHolsteinHamiltonian,
    state: ah.AndersonHolsteinState,
    lam_pen: jnp.ndarray,
    target_up: jnp.ndarray,
    target_dn: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact lab-frame energy plus Appendix D operator-variance penalty H_Lambda.

    Implements Eq. (51) & Appendix D of arXiv:1904.00932:
      H_Lambda = Lambda * (<(N_up - N_up0)^2> + <(N_dn - N_dn0)^2>)
    using the exact operator identity P_z - 2 P_z f^dag f = P_{zf} and reusing the
    A_S adjugate G_S from the contact parity contraction for <P_z N_{b,up}> (only 2
    real skew Pfaffians total per evaluation).
    """
    DR, Gb, Gf, lm = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
    n_m = H.n_modes
    L = H.n_bath
    g_sec = H.gamma

    rho = Gf[n_m:, n_m:]
    rho_dn = rho[1 : 1 + L, 1 : 1 + L]
    rho_up = rho[1 + L :, 1 + L :]
    E_bath = jnp.sum(H.h_bath * (rho_dn + rho_up))
    n_f = jnp.real(rho[0, 0])

    cdtype = jnp.result_type(Gf, 1j)
    Gamma_m = fermions.majorana_covariance(Gf)
    j_L = H.left_contact
    j_R = H.right_contact
    i_dn_L, i_dn_R = 1 + j_L, 1 + j_R
    i_up_L, i_up_R = 1 + L + j_L, 1 + L + j_R

    idx_dn = jnp.arange(1, 1 + L, dtype=jnp.int32)
    idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
    idx_2 = jnp.concatenate([idx_up, idx_up + n_m])
    A_S = Gamma_m[idx_2][:, idx_2]
    pf_S, G_S = _fast_pf_and_adjugate(A_S)
    sign_S = -1.0 if ((L * (L + 1)) // 2) % 2 else 1.0
    p_z = sign_S * pf_S

    rows_l = fermion_twist.mode_majorana_rows(
        n_m, (0, i_dn_L, i_dn_R, i_up_L, i_up_R), dagger=True, dtype=cdtype
    )
    rows_r = jnp.concatenate(
        [
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype),
            fermion_twist.mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype),
        ],
        axis=0,
    )
    I_m_iG = jnp.eye(2 * n_m, dtype=cdtype) - 1j * jnp.asarray(Gamma_m, dtype=cdtype)
    P1 = (I_m_iG @ rows_l.T)[idx_2, :]
    P2 = (I_m_iG @ rows_r.T)[idx_2, :]
    M_p = sign_S * ((rows_l @ I_m_iG @ rows_r.T) * pf_S + 1j * (P1.T @ G_S.astype(cdtype) @ P2))
    p_z_nf = M_p[0, 0]

    Z_L = (
        (Gf[n_m + i_up_L, 0] + Gf[n_m + i_up_L, n_m])
        + g_sec * (Gf[n_m + i_dn_L, 0] - Gf[n_m + i_dn_L, n_m])
        - (g_sec * (M_p[3, 1] + M_p[3, 0]) + (M_p[1, 1] + M_p[1, 0]))
    )
    Z_R = (
        (Gf[n_m + i_up_R, 0] + Gf[n_m + i_up_R, n_m])
        + g_sec * (Gf[n_m + i_dn_R, 0] - Gf[n_m + i_dn_R, n_m])
        - (g_sec * (M_p[4, 1] + M_p[4, 0]) + (M_p[2, 1] + M_p[2, 0]))
    )

    kappa = H.omega_b * jnp.dot(lm, lm) - 2.0 * H.g * lm[1]
    G_lam = jnp.stack([H.g - H.omega_b * lm[1], H.omega_b * lm[0]])
    eps_tilde = H.eps_d - (2.0 * H.n_0 - 1.0) * kappa
    U_tilde = H.U + 2.0 * kappa

    p_f_re = jnp.real(p_z_nf)
    p_z_re = jnp.real(p_z)
    q0 = (H.n_0 - 1.0) - g_sec * p_f_re
    E_A = (
        H.n_0 * H.n_0 * kappa
        + eps_tilde
        + 0.5 * U_tilde * n_f
        + (eps_tilde + 0.5 * U_tilde) * g_sec * p_f_re
        - H.hz * g_sec * (p_z_re - p_f_re)
    )
    E_phon = (
        0.25 * H.omega_b * (jnp.dot(DR, DR) + jnp.trace(Gb))
        - 0.5 * H.omega_b
        + q0 * jnp.dot(DR, G_lam)
    )
    alpha_fc = 0.5 * jnp.dot(lm, Gb @ lm)
    phase_fc = jnp.dot(DR, lm)
    E_V = jnp.real(jnp.exp(-1j * phase_fc - alpha_fc) * (H.V_L * Z_L + H.V_R * Z_R))
    E_tot = jnp.real(E_bath) + E_A + E_phon + E_V

    # Appendix D operator-variance penalty
    Nb_dn = jnp.real(jnp.trace(rho_dn))
    Nb_up = jnp.real(jnp.trace(rho_up))
    kap_dn = Gf[1 : 1 + L, n_m + 1 : n_m + 1 + L]
    kap_up = Gf[1 + L : n_m, n_m + 1 + L : 2 * n_m]
    eye_L = jnp.eye(L, dtype=Gf.dtype)
    Nb_dn_sq = Nb_dn * Nb_dn + jnp.real(jnp.sum(rho_dn * (eye_L - rho_dn).T) + jnp.sum(jnp.abs(kap_dn) ** 2))
    Nb_up_sq = Nb_up * Nb_up + jnp.real(jnp.sum(rho_up * (eye_L - rho_up).T) + jnp.sum(jnp.abs(kap_up) ** 2))

    # Zero-extra-Pfaffian exact trace <P_z N_{b,up}> = (L/2)<P_z> - (1/2) sign_S Tr(G_S[:L, L:])
    pz_Nb_up = 0.5 * L * p_z_re - 0.5 * sign_S * jnp.trace(G_S[:L, L:])

    # Pure-real contraction <P_{zf} N_{b,dn}>
    idx_up_f = jnp.concatenate([jnp.array([0], dtype=jnp.int32), idx_up])
    idx_2f = jnp.concatenate([idx_up_f, idx_up_f + n_m])
    A_Sf = Gamma_m[idx_2f][:, idx_2f]
    pf_Sf, G_Sf = _fast_pf_and_adjugate(A_Sf)
    sf = L + 1
    sign_Sf = -1.0 if ((sf * (sf + 1)) // 2) % 2 else 1.0
    pzf_re = sign_Sf * pf_Sf
    B1 = Gamma_m[idx_dn][:, idx_2f]
    B2 = Gamma_m[idx_dn + n_m][:, idx_2f]
    pzf_Nb_dn = pzf_re * Nb_dn + 0.5 * sign_Sf * jnp.sum((B1 @ G_Sf) * B2)

    N_up = 0.5 * (1.0 + g_sec * p_z_re) + Nb_up
    N_dn = 0.5 * (1.0 - g_sec * p_z_re) + g_sec * p_f_re + Nb_dn
    N_up_sq = 0.5 * (1.0 + g_sec * p_z_re) + Nb_up + g_sec * pz_Nb_up + Nb_up_sq
    N_dn_sq = 0.5 * (1.0 - g_sec * p_z_re) + g_sec * p_f_re + Nb_dn - g_sec * pzf_Nb_dn + Nb_dn_sq

    E_pen = lam_pen * (
        (N_up_sq - 2.0 * target_up * N_up + target_up * target_up)
        + (N_dn_sq - 2.0 * target_dn * N_dn + target_dn * target_dn)
    )
    return E_tot + E_pen, p_f_re


def _tdvp_rhs_moving_op(
    state: ah.AndersonHolsteinState,
    H: ah.AndersonHolsteinHamiltonian,
    lam_pen: jnp.ndarray,
    target_up: jnp.ndarray,
    target_dn: jnp.ndarray,
) -> ah.AndersonHolsteinState:
    DR, Gb, Gf, lm = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
    n_m = state.n_modes
    (_, p_f), vjp_fn = jax.vjp(
        lambda st: core_and_op_penalty_energy(H, st, lam_pen, target_up, target_dn), state
    )
    one = jnp.asarray(1.0, dtype=DR.dtype)
    zero = jnp.asarray(0.0, dtype=DR.dtype)
    (grad,) = vjp_fn((one, zero))
    (grad_pf,) = vjp_fn((zero, one))
    g_DR, g_Gb, g_Gf, g_lm = grad.Delta_R, grad.Gamma_b, grad.Gamma_f, grad.lam
    h_b = 2.0 * (g_Gb + g_Gb.T)
    h_f = fermion_field(FermionGaussian(g_Gf))
    dDR = 2.0 * bosons._apply_sigma(g_DR, axis=0)
    dGb = bosons.real_time_rhs(Gb, h_b)
    dGf = fermions.real_time_rhs(Gf, h_f)

    O_P = fermion_field(FermionGaussian(grad_pf.Gamma_f))
    n_f = jnp.real(Gf[n_m, n_m])
    pc2 = jnp.maximum(n_f - p_f * p_f, jnp.asarray(0.0, dtype=DR.dtype))
    c0 = H.n_0 - 1.0
    q0 = c0 - H.gamma * p_f
    r_c = DR - 2.0 * c0 * bosons._apply_sigma(lm, axis=0)
    sz_f = (
        jnp.zeros((2 * n_m, 2 * n_m), dtype=Gf.dtype)
        .at[0, 0]
        .set(1.0)
        .at[n_m, n_m]
        .set(-1.0)
    )

    def _lift(dlm):
        dDR_l = 2.0 * q0 * bosons._apply_sigma(dlm, axis=0)
        K_conn = -jnp.dot(lm, bosons._apply_sigma(dlm, axis=0)) * sz_f + H.gamma * jnp.dot(r_c, dlm) * O_P
        return dDR_l, 1j * (K_conn @ Gf - Gf @ K_conn)

    (lift_pb,) = jax.linear_transpose(_lift, jnp.zeros_like(lm))((g_DR, g_Gf))
    f_perp = g_lm + lift_pb
    reg = H.reg
    inv_2pc2 = pc2 / (2.0 * (pc2 * pc2 + reg * reg))
    dlm = inv_2pc2 * bosons._apply_sigma(f_perp, axis=0)
    dDR_l, dGf_l = _lift(dlm)
    return ah.AndersonHolsteinState(
        Delta_R=dDR + dDR_l, Gamma_b=dGb, Gamma_f=dGf + dGf_l, lam=dlm
    )


def _tdvp_rhs_static_op(
    state: ah.AndersonHolsteinState,
    H: ah.AndersonHolsteinHamiltonian,
    lam_pen: jnp.ndarray,
    target_up: jnp.ndarray,
    target_dn: jnp.ndarray,
) -> ah.AndersonHolsteinState:
    grad = jax.grad(lambda st: core_and_op_penalty_energy(H, st, lam_pen, target_up, target_dn)[0])(
        state
    )
    h_f = fermion_field(FermionGaussian(grad.Gamma_f))
    return ah.AndersonHolsteinState(
        Delta_R=jnp.zeros_like(state.Delta_R),
        Gamma_b=jnp.zeros_like(state.Gamma_b),
        Gamma_f=fermions.real_time_rhs(state.Gamma_f, h_f),
        lam=jnp.zeros_like(state.lam),
    )


def ah_spectral_function(
    H: ah.AndersonHolsteinHamiltonian,
    state: ah.AndersonHolsteinState,
    omega: np.ndarray,
    *,
    delta: float = 0.01,
    t_max: float = 300.0,
    n_t: int = 3000,
    n_ph_max: int = 24,
) -> tuple[np.ndarray, float, float]:
    """Phonon-dressed impurity spectral function A(omega) (1904.00932 Eqs. 31-33 & App. C)."""
    H_c = H.with_real_equilibrium(False)
    st_c = state.evolution_state(H_c, real_time=True)
    grad = jax.grad(H_c.energy)(st_c)
    H_f = np.asarray(fermion_field(FermionGaussian(grad.Gamma_f)), dtype=np.complex128)
    H_f = 0.5 * (H_f + H_f.conj().T)
    Omega_re = np.asarray(2.0 * (grad.Gamma_b + grad.Gamma_b.T), dtype=np.float64)
    omega_re = math.sqrt(max(float(np.linalg.det(Omega_re)), 1e-12))
    lam = np.asarray(state.lam, dtype=np.float64)
    Gb = np.asarray(state.Gamma_b, dtype=np.float64)
    alpha = float(lam @ Gb @ lam)

    Gamma_f = np.asarray(st_c.Gamma_f, dtype=np.complex128)
    n_modes = Gamma_f.shape[0] // 2
    L = (n_modes - 1) // 2
    g_sec = float(H.gamma)
    w_grid = np.asarray(omega, dtype=np.float64)

    w_f, V_f = np.linalg.eigh(H_f)
    u_p = np.zeros(2 * n_modes, dtype=np.complex128)
    u_p[0] = 1.0
    u_p[n_modes] = 1.0
    u_m = np.zeros(2 * n_modes, dtype=np.complex128)
    u_m[0] = 1.0
    u_m[n_modes] = -1.0

    Gm = np.asarray(fermions.majorana_covariance(jnp.asarray(Gamma_f)))
    eye_n = jnp.eye(n_modes, dtype=jnp.complex128)
    rows_C = jnp.block([[0.5 * eye_n, 0.5j * eye_n], [0.5 * eye_n, -0.5j * eye_n]])
    _, GP_j = H._bath_parity_2pt(jnp.asarray(Gm), rows_C, jnp.conj(rows_C))
    GP = np.asarray(GP_j)
    s_diag = np.ones(n_modes, dtype=np.float64)
    s_diag[1 + L :] = -1.0
    Theta = np.concatenate([s_diag, s_diag])
    G_CPC = Theta[:, None] * GP

    Vu_m = V_f.conj().T @ u_m
    V_Gf_um = V_f.conj().T @ (Gamma_f @ u_m)
    V_GCPC_up = V_f.conj().T @ (G_CPC @ u_p)
    c_g1 = np.conj(Vu_m) * V_Gf_um
    c_g2 = np.conj(Vu_m) * V_GCPC_up
    c_g3 = ((u_p @ GP) @ V_f) * Vu_m
    c_gt = 0.25 * (c_g1 + g_sec * c_g2 + g_sec * c_g3)

    c_l1 = ((u_m @ Gamma_f) @ V_f) * Vu_m
    c_l2 = -((u_m @ V_f) * V_GCPC_up)
    c_l3 = -(((u_p @ G_CPC) @ V_f) * Vu_m)
    c_lt = 0.25 * (c_l1 + g_sec * c_l2 + g_sec * c_l3)

    H_th = (Theta[:, None] * H_f) * Theta[None, :]
    H_th = 0.5 * (H_th + H_th.conj().T)
    w_th, U_th = np.linalg.eigh(H_th)
    eps = np.maximum(w_th[n_modes:], 0.0)
    U_pos = U_th[:, n_modes:]
    tau_idx = np.concatenate([np.arange(n_modes, 2 * n_modes), np.arange(n_modes)])
    U_neg = np.conj(U_pos[tau_idx, :])
    U_full = np.concatenate([U_pos, U_neg], axis=1)

    Gm_bar = Gm.copy()
    Gm_bar[0, :] *= -1.0
    Gm_bar[:, 0] *= -1.0
    Gf_bar = np.asarray(fermions.nambu_covariance(jnp.asarray(Gm_bar)))
    Gf_bar_rot = U_full.conj().T @ Gf_bar @ U_full
    Gm_bar_rot = np.asarray(fermions.majorana_covariance(jnp.asarray(Gf_bar_rot)))

    dt = t_max / n_t
    t_grid = np.arange(n_t + 1, dtype=np.float64) * dt
    eps_j = jnp.asarray(eps)
    t_j = jnp.asarray(t_grid)
    diag_err = max(
        float(np.max(np.abs(Gm_bar_rot[:n_modes, :n_modes]))),
        float(np.max(np.abs(Gm_bar_rot[n_modes:, n_modes:]))),
    )
    if diag_err < 1e-12:
        g4_arr, l4_arr = kp._eval_g4_l4_block(jnp.asarray(Gm_bar_rot[:n_modes, n_modes:]), eps_j, t_j)
    else:
        g4_arr, l4_arr = kp._eval_g4_l4_gen(jnp.asarray(Gm_bar_rot), eps_j, t_j)

    A_tot = np.zeros_like(w_grid)
    for n_ph in range(n_ph_max):
        wt = math.exp(-alpha) * (alpha**n_ph) / math.factorial(n_ph)
        if wt < 1e-9:
            break
        w_gt = w_grid - n_ph * omega_re
        w_lt = w_grid + n_ph * omega_re
        G123_gt = np.sum(c_gt[None, :] / (w_gt[:, None] + 1j * delta - w_f[None, :]), axis=1)
        G123_lt = np.sum(c_lt[None, :] / (w_lt[:, None] + 1j * delta + w_f[None, :]), axis=1)
        _, A4_gt = spectra.absorption(0.25 * g4_arr, dt, eta=delta, omega_grid=w_gt, pi_norm=True)
        _, A4_lt = spectra.absorption(0.25 * l4_arr, dt, eta=delta, omega_grid=w_lt, pi_norm=True)
        A_tot += wt * (-np.imag(G123_gt + G123_lt) / math.pi + np.asarray(A4_gt) + np.asarray(A4_lt))
    return A_tot, omega_re, alpha


def run_pulse_batch(
    H_2L: ah.AndersonHolsteinHamiltonian,
    st_2L: ah.AndersonHolsteinState,
    V0_list: list[float],
    *,
    dt: float,
    t_max: float,
    stride: int,
    op_pen: float = 0.0,
    workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a batch of THz-pulse amplitudes V0 reusing a SINGLE compiled XLA kernel.

    Returns (t_grid, series) where series has shape (len(V0_list), n_samples+1, 7) with columns:
      [n_d, x, p, I_L, I_R, N_tot, N_L]
    (paper current is I_paper = -I_L; net charge transferred L->R is Q_L = int I_L dt).
    """
    H_rt = H_2L.with_real_equilibrium(False)
    st_c = st_2L.evolution_state(H_rt, real_time=True)
    n_steps = (int(round(t_max / dt)) // stride) * stride
    t_grid = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)
    # Exact integer spin targets matching the H_Lambda equilibrium relaxation
    use_op = op_pen > 0.0
    is_static = H_rt.static_frame
    tu_raw, td_raw = H_rt.spin_numbers(st_c)
    tu = jnp.asarray(float(round(float(tu_raw))), dtype=jnp.float64) if use_op else tu_raw
    td = jnp.asarray(float(round(float(td_raw))), dtype=jnp.float64) if use_op else td_raw

    def rhs_t(st, t, params):
        H_b, V0, lp, n_up0, n_dn0 = params
        vb = ah.thz_voltage_pulse(t, V0=V0, t_c=5.0, alpha=1.0, omega_d=1.0)
        H_t = H_b.with_bias(0.0, vb)
        if use_op:
            if is_static:
                return _tdvp_rhs_static_op(st, H_t, lp, n_up0, n_dn0)
            return _tdvp_rhs_moving_op(st, H_t, lp, n_up0, n_dn0)
        return st.real_time_rhs(H_t)

    def obs_t(st, t, params, _):
        H_b, V0, _, _, _ = params
        vb = ah.thz_voltage_pulse(t, V0=V0, t_c=5.0, alpha=1.0, omega_d=1.0)
        o = H_b.with_bias(0.0, vb).observables(st)
        return jnp.array([o.n_d, o.x, o.p, o.I_L, o.I_R, o.N_tot, o.N_L])

    lp_j = jnp.asarray(op_pen, dtype=jnp.float64)

    @jax.jit
    def _run_one(v0_val):
        _, ser = driver.sample_path_t(
            rhs_t, st_c, (H_rt, v0_val, lp_j, tu, td), dt, n_steps, obs_t, stride=stride
        )
        return ser

    # Compile once cleanly on the first amplitude, then execute remaining in parallel
    first = np.asarray(_run_one(jnp.asarray(V0_list[0], dtype=jnp.float64)))
    if len(V0_list) == 1:
        return t_grid, first[None, ...]
    rest_v = V0_list[1:]
    if workers <= 1:
        rest = [np.asarray(_run_one(jnp.asarray(v, dtype=jnp.float64))) for v in rest_v]
    else:
        def _w(v):
            return np.asarray(_run_one(jnp.asarray(v, dtype=jnp.float64)))

        with ThreadPoolExecutor(max_workers=min(workers, len(rest_v))) as ex:
            rest = list(ex.map(_w, rest_v))
    return t_grid, np.stack([first, *rest], axis=0)


# ============================================================================
# Figure 3 & Figure 4 — Pure Anderson (g = 0) Correlations & Spectral Function
# ============================================================================


def compute_fig3_and_fig4(data_dir: Path, *, N_bath: int = 101) -> tuple[dict, dict]:
    """Compute Fig. 3 (spin correlations, 2x2) and Fig. 4 (spectral functions, 1x2) at N_bath=101."""
    print(f"=== Computing Figs. 3 & 4 (Pure Anderson g=0, N_bath={N_bath}) ===")
    t0 = time.perf_counter()
    gamma = 1.0 if ((N_bath - 1) // 2) % 2 == 0 else -1.0
    eps_d = -0.5

    cases = [
        ("a", 1.00, 0.16, 0.0, False),
        ("b", 1.00, 0.04, 0.0, True),
        ("c", 0.25, 0.04, 1.0, False),
        ("d", 0.05, 0.04, 1.0, True),
    ]
    omega_grid = np.linspace(-4.0, 4.0, 1601)
    d3: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "sites": np.arange(1, N_bath + 1)}
    d4: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "omega": omega_grid}

    state_a = None
    for tag, U, Gamma, f_occ, do_spec in cases:
        tc = time.perf_counter()
        V = math.sqrt(Gamma)
        H = kp.anderson_chain(N_bath, eps_d=eps_d, U=U, V=V, t_0=1.0, gamma=gamma, two_leads=True)
        if tag == "b" and state_a is not None:
            cur = state_a
            for g_mid in (0.12, 0.09, 0.065, 0.05):
                H_m = kp.anderson_chain(
                    N_bath, eps_d=eps_d, U=U, V=math.sqrt(g_mid), t_0=1.0, gamma=gamma, two_leads=True
                )
                cur = kp.solve_parity_ground(H_m, cur, dt=0.05, tol=1e-8, max_steps=600).state
            res = kp.solve_parity_ground(H, cur, dt=0.05, tol=1e-8, max_steps=600)
        else:
            sd = kp.anderson_seed(H.h_bath, f_occ=f_occ, gamma=gamma, mix_eps=0.03)
            res = kp.solve_parity_ground(H, sd, dt=0.05, tol=1e-8, max_steps=800)
            if tag == "a":
                state_a = res.state
        nd = float(H.impurity_occupancy(res.state))
        mz = float(H.impurity_mz(res.state))
        sc = H.spin_correlations(res.state)
        cx, cy, cz = 0.5 * np.asarray(sc.chi_x), 0.5 * np.asarray(sc.chi_y), 0.5 * np.asarray(sc.chi_z)
        d3[f"{tag}_cx"] = cx
        d3[f"{tag}_cy"] = cy
        d3[f"{tag}_cz"] = cz
        d3[f"{tag}_meta"] = np.array([U, Gamma, nd, mz], dtype=np.float64)
        print(
            f"  [Fig3({tag})] ({time.perf_counter()-tc:.1f}s) U={U}, G={Gamma}: "
            f"nd={nd:.4f}, mz={mz:+.1e}, C(1)=({cx[0]:+.5f},{cy[0]:+.5f},{cz[0]:+.5f}), "
            f"max|Cx-Cy|={float(np.max(np.abs(cx-cy))):.2e}"
        )
        if do_spec:
            ts = time.perf_counter()
            Aw = np.asarray(H.spectral_function(res.state, omega_grid, delta=0.01, t_max=300.0, n_t=3000))
            sp_tag = "a" if tag == "b" else "b"
            d4[f"{sp_tag}_Aw"] = Aw
            d4[f"{sp_tag}_meta"] = np.array([U, Gamma, nd, float(np.trapezoid(Aw, omega_grid))], dtype=np.float64)
            print(
                f"  [Fig4({sp_tag})] ({time.perf_counter()-ts:.1f}s) int A dw={float(np.trapezoid(Aw, omega_grid)):.4f}, "
                f"max A={Aw.max():.3f} at w={omega_grid[int(np.argmax(Aw))]:+.3f}"
            )

    np.savez(data_dir / "fig3.npz", **d3)
    np.savez(data_dir / "fig4.npz", **d4)
    print(f"Saved fig3.npz & fig4.npz in {time.perf_counter()-t0:.1f}s")
    return d3, d4


def plot_fig3(d3: dict, pdf_path: Path) -> None:
    sites = np.asarray(d3["sites"])
    mask = sites <= 100
    specs = [
        (0, 0, "a", r"(a)", (-0.05, 0.002), 1.0, [-0.04, -0.02, 0.0]),
        (0, 1, "b", r"(b)", (-0.03, 0.0012), 1.0, [-0.03, -0.02, -0.01, 0.0]),
        (1, 0, "c", r"(c)", (-8.8, 0.35), 1e3, [-8, -4, 0]),
        (1, 1, "d", r"(d)", (-5.35, 0.25), 1e3, [-5, -4, -3, -2, -1, 0]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6), layout="constrained")
        for r, c, tag, lbl, ylim, scale, yticks in specs:
            ax = axes[r, c]
            cx = np.asarray(d3[f"{tag}_cx"])[mask] * scale
            cy = np.asarray(d3[f"{tag}_cy"])[mask] * scale
            cz = np.asarray(d3[f"{tag}_cz"])[mask] * scale
            s = sites[mask]
            ax.plot(s, cx, "-", color="#0072BD", lw=1.25, label=r"$C_x$")
            ax.plot(s, cy, "o", color="black", ms=3.2, mfc="none", mew=0.85, label=r"$C_y$")
            ax.plot(s, cz, "+", color="#E31A1C", ms=3.5, mew=0.9, label=r"$C_z$")
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_xlabel("lattice site")
            if scale > 1.0:
                ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
            ax.text(0.84, 0.08, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.legend(loc="center right", bbox_to_anchor=(0.94, 0.65), frameon=True, edgecolor="black", fontsize=8.5)
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def plot_fig4(d4: dict, pdf_path: Path) -> None:
    w = np.asarray(d4["omega"])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")
        for idx, (tag, lbl, ymax, yticks) in enumerate([("a", "(a)", 4.2, [0, 1, 2, 3, 4]), ("b", "(b)", 7.0, [0, 2, 4, 6])]):
            ax = axes[idx]
            Aw = np.asarray(d4[f"{tag}_Aw"])
            ax.plot(w, Aw, "-", color="#0072BD", lw=1.25)
            ax.set_xlim(-4.0, 4.0)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_ylim(0.0, ymax)
            ax.set_yticks(yticks)
            ax.set_xlabel(r"$\omega$")
            if idx == 0:
                ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            ax.text(0.04, 0.86, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 5 — Anderson-Holstein Equilibrium n_d, x_0, and C_alpha(j)
# ============================================================================


def compute_fig5(data_dir: Path) -> dict:
    """Compute Fig. 5 (2x2): Kondo (N_bath=101, U=1, Gamma=0.16) & DO (N_bath=100, U=0.05, Gamma=0.04)."""
    print("=== Computing Fig. 5 (Anderson-Holstein equilibrium, N_bath=101/100) ===")
    t0 = time.perf_counter()
    eps_d, omega_b = -0.5, 1.0

    g_kondo = np.linspace(0.0, 1.0, 31)
    g_do = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.44, 12),
                np.linspace(0.46, 0.56, 16),
                np.linspace(0.58, 1.0, 12),
            ]
        )
    )
    g_corr_list = [0.1, 0.5, 0.9]

    # (a)-(b) Kondo regime: U=1, Gamma=0.16, N_bath=101 (exact odd-chain m_z=0 singlet)
    N_k = 101
    gam_k = 1.0 if ((N_k - 1) // 2) % 2 == 0 else -1.0
    V_k = math.sqrt(0.16)
    H_kp_k = kp.anderson_chain(N_k, eps_d=eps_d, U=1.0, V=V_k, gamma=gam_k, two_leads=True)
    nd_k, x_k = np.zeros_like(g_kondo), np.zeros_like(g_kondo)
    cur_st = None
    for i, gv in enumerate(g_kondo):
        H = ah.anderson_holstein_chain(
            N_k, eps_d=eps_d, U=1.0, V=V_k, omega_b=omega_b, g=float(gv), n_0=2.0, gamma=gam_k, two_leads_folded=True
        )
        sd = ah.anderson_holstein_seed(H, f_occ=0.0) if cur_st is None else cur_st
        res = ah.solve_anderson_holstein_ground(H, sd, tol=1e-8, max_steps=600)
        cur_st = res.state
        obs = H.observables(cur_st)
        nd_k[i] = float(obs.n_d)
        x_k[i] = float(obs.x)
    print(f"  [Fig5a Kondo sweep] ({time.perf_counter()-t0:.1f}s) nd: {nd_k[0]:.3f}->{nd_k[-1]:.3f}, x: {x_k[0]:+.3f}->{x_k[-1]:+.3f}")

    corr_k = {}
    for gv in g_corr_list:
        H = ah.anderson_holstein_chain(
            N_k, eps_d=eps_d, U=1.0, V=V_k, omega_b=omega_b, g=gv, n_0=2.0, gamma=gam_k, two_leads_folded=True
        )
        sd = ah.anderson_holstein_empty_seed(H) if gv > 0.7 else ah.anderson_holstein_seed(H, f_occ=0.0)
        res = ah.solve_anderson_holstein_ground(H, sd, tol=1e-8, max_steps=600)
        sc = H_kp_k.spin_correlations(res.state.fermions)
        cx = 0.5 * np.asarray(sc.chi_x)[:100]
        corr_k[gv] = cx
        print(f"  [Fig5b Kondo g={gv:.1f}] C(1)={cx[0]:+.5f}, nd={float(H.impurity_occupancy(res.state)):.4f}")

    # (c)-(d) Double-occ regime: U=0.05, Gamma=0.04, N_bath=100 (exact published size, sharp step at g ~ 0.505!)
    t1 = time.perf_counter()
    N_d = 100
    gam_d = 1.0
    V_d = math.sqrt(0.04)
    H_kp_d = kp.anderson_chain(N_d, eps_d=eps_d, U=0.05, V=V_d, gamma=gam_d, two_leads=True)
    nd_d, x_d = np.zeros_like(g_do), np.zeros_like(g_do)
    cur_st = None
    for i, gv in enumerate(g_do):
        H = ah.anderson_holstein_chain(
            N_d, eps_d=eps_d, U=0.05, V=V_d, omega_b=omega_b, g=float(gv), n_0=2.0, gamma=gam_d, two_leads_folded=True
        )
        if 0.46 <= gv <= 0.56:
            res = ah.solve_anderson_holstein_best_ground(H, branch="both", tol=1e-8, max_steps=600)
        elif cur_st is not None:
            res = ah.solve_anderson_holstein_ground(H, cur_st, tol=1e-8, max_steps=600)
        else:
            res = ah.solve_anderson_holstein_best_ground(H, branch="occ", tol=1e-8, max_steps=600)
        cur_st = res.state
        obs = H.observables(cur_st)
        nd_d[i] = float(obs.n_d)
        x_d[i] = float(obs.x)
    print(f"  [Fig5c DO sweep] ({time.perf_counter()-t1:.1f}s) nd: {nd_d[0]:.3f}->{nd_d[-1]:.3f}, x: {x_d[0]:+.3f}->{x_d[-1]:+.3f}")

    corr_d = {}
    for gv in g_corr_list:
        H = ah.anderson_holstein_chain(
            N_d, eps_d=eps_d, U=0.05, V=V_d, omega_b=omega_b, g=gv, n_0=2.0, gamma=gam_d, two_leads_folded=True
        )
        branch = "both" if 0.45 <= gv <= 0.56 else ("empty" if gv > 0.56 else "occ")
        res = ah.solve_anderson_holstein_best_ground(H, branch=branch, tol=1e-8, max_steps=600)
        sc = H_kp_d.spin_correlations(res.state.fermions)
        cx = 0.5 * np.asarray(sc.chi_x)[:100]
        corr_d[gv] = cx
        print(f"  [Fig5d DO g={gv:.1f}] C(1)={cx[0]:+.5f}, nd={float(H.impurity_occupancy(res.state)):.4f}")

    d5 = {
        "g_kondo": g_kondo,
        "nd_kondo": nd_k,
        "x_kondo": x_k,
        "g_do": g_do,
        "nd_do": nd_d,
        "x_do": x_d,
        "sites": np.arange(1, 101),
        "k_c_01": corr_k[0.1],
        "k_c_05": corr_k[0.5],
        "k_c_09": corr_k[0.9],
        "d_c_01": corr_d[0.1],
        "d_c_05": corr_d[0.5],
        "d_c_09": corr_d[0.9],
    }
    np.savez(data_dir / "fig5.npz", **d5)
    print(f"Saved fig5.npz in {time.perf_counter()-t0:.1f}s")
    return d5


def plot_fig5(d5: dict, pdf_path: Path) -> None:
    sites = np.asarray(d5["sites"])
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.8), layout="constrained")

        # (a) Kondo n_d, x_0
        ax = axes[0, 0]
        ax.plot(d5["g_kondo"], d5["nd_kondo"], "-", color="#0072BD", lw=1.4, label=r"$n_d$")
        ax.plot(d5["g_kondo"], d5["x_kondo"], "o", color="#D95319", ms=3.5, mfc="none", mew=0.95, label=r"$x_0$")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-4.0, 2.0)
        ax.set_yticks([-4, -2, 0, 2])
        ax.set_xlabel(r"$g$")
        ax.text(0.05, 0.08, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (b) Kondo C_alpha(j)
        ax = axes[0, 1]
        ax.plot(sites, d5["k_c_01"], "-", color="#0072BD", lw=1.25, label=r"$g=0.1$")
        ax.plot(sites, d5["k_c_05"], "o", color="#D95319", ms=3.2, mfc="none", mew=0.9, label=r"$g=0.5$")
        ax.plot(sites, d5["k_c_09"], "*", color="black", ms=3.4, mew=0.75, label=r"$g=0.9$")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.05, 0.002)
        ax.set_yticks([-0.04, -0.02, 0.0])
        ax.set_xlabel("lattice site")
        ax.text(0.06, 0.08, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", bbox_to_anchor=(0.96, 0.88), frameon=True, edgecolor="black", fontsize=8.5)

        # (c) DO n_d, x_0
        ax = axes[1, 0]
        ax.plot(d5["g_do"], d5["nd_do"], "-", color="#0072BD", lw=1.4, label=r"$n_d$")
        ax.plot(d5["g_do"], d5["x_do"], "o", color="#E31A1C", ms=3.4, mfc="none", mew=0.9, label=r"$x_0$")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0, 0.5, 1])
        ax.set_ylim(-4.0, 2.0)
        ax.set_yticks([-4, -2, 0, 2])
        ax.set_xlabel(r"$g$")
        ax.text(0.05, 0.08, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (d) DO C_alpha(j)
        ax = axes[1, 1]
        ax.plot(sites, d5["d_c_01"], "-", color="#0072BD", lw=1.25, label=r"$g=0.1$")
        ax.plot(sites, d5["d_c_05"], "o", color="#D95319", ms=3.2, mfc="none", mew=0.9, label=r"$g=0.5$")
        ax.plot(sites, d5["d_c_09"], "*", color="black", ms=3.4, mew=0.75, label=r"$g=0.9$")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.01, 0.0004)
        ax.set_yticks([-0.01, -0.005, 0.0])
        ax.set_xlabel("lattice site")
        ax.text(0.06, 0.08, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="center right", bbox_to_anchor=(0.96, 0.56), frameon=True, edgecolor="black", fontsize=8.5)

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 6 — Anderson-Holstein Spectral Function A(omega) at g = 0.3, 0.8
# ============================================================================


def compute_fig6(data_dir: Path, *, N_bath: int = 101) -> dict:
    """Compute Fig. 6 (2x2): phonon-dressed spectral functions at published panel values g=0.3, 0.8."""
    print(f"=== Computing Fig. 6 (Anderson-Holstein spectra, N_bath={N_bath}) ===")
    t0 = time.perf_counter()
    gamma = 1.0 if ((N_bath - 1) // 2) % 2 == 0 else -1.0
    eps_d, Gamma, omega_b = -0.5, 0.04, 1.0
    V = math.sqrt(Gamma)
    w_grid = np.linspace(-4.0, 4.0, 1601)

    d6: dict[str, np.ndarray] = {"N_bath": np.array(N_bath, dtype=np.int32), "omega": w_grid}
    specs = [
        ("a", 1.00, 0.3),
        ("b", 0.05, 0.3),
        ("c", 1.00, 0.8),
        ("d", 0.05, 0.8),
    ]
    for tag, U, g_val in specs:
        tc = time.perf_counter()
        H = ah.anderson_holstein_chain(
            N_bath, eps_d=eps_d, U=U, V=V, omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
        )
        if g_val > 0.6:
            res = ah.solve_anderson_holstein_ground(H, ah.anderson_holstein_empty_seed(H), tol=1e-8, max_steps=600)
        elif U > 0.5:
            # Adiabatic continuation from Gamma=0.16 to 0.04 to guarantee pure Kondo singlet
            H_hi = ah.anderson_holstein_chain(
                N_bath, eps_d=eps_d, U=U, V=math.sqrt(0.16), omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
            )
            cur = ah.solve_anderson_holstein_ground(H_hi, ah.anderson_holstein_seed(H_hi, f_occ=0.0), tol=1e-8, max_steps=600).state
            for gm in (0.10, 0.065):
                H_m = ah.anderson_holstein_chain(
                    N_bath, eps_d=eps_d, U=U, V=math.sqrt(gm), omega_b=omega_b, g=g_val, n_0=2.0, gamma=gamma, two_leads_folded=True
                )
                cur = ah.solve_anderson_holstein_ground(H_m, cur, tol=1e-8, max_steps=600).state
            res = ah.solve_anderson_holstein_ground(H, cur, tol=1e-8, max_steps=600)
        else:
            res = ah.solve_anderson_holstein_best_ground(H, branch="occ", tol=1e-8, max_steps=600)
        obs = H.observables(res.state)
        Aw, w_re, alpha = ah_spectral_function(H, res.state, w_grid, delta=0.01, t_max=300.0, n_t=3000)
        norm = float(np.trapezoid(Aw, w_grid))
        d6[f"{tag}_Aw"] = Aw
        d6[f"{tag}_meta"] = np.array(
            [U, g_val, float(obs.n_d), float(obs.m_z), float(obs.x), w_re, alpha, norm], dtype=np.float64
        )
        print(
            f"  [Fig6({tag}) U={U}, g={g_val}] ({time.perf_counter()-tc:.1f}s) "
            f"nd={float(obs.n_d):.3f} mz={float(obs.m_z):+.1e} w_re={w_re:.3f} alpha={alpha:.4f} "
            f"norm={norm:.4f} maxA={Aw.max():.2f} at w={w_grid[int(np.argmax(Aw))]:+.2f}"
        )

    np.savez(data_dir / "fig6.npz", **d6)
    print(f"Saved fig6.npz in {time.perf_counter()-t0:.1f}s")
    return d6


def plot_fig6(d6: dict, pdf_path: Path) -> None:
    w = np.asarray(d6["omega"])
    # Highlight boxes matching SFwithphonon.pdf 1-phonon shake-off peaks
    panel_cfg = [
        (0, 0, "a", "(a)", r"$g=0.3$", 5.7, [0, 2, 4], [(-1.30, 0.0, 0.50, 0.52), (0.85, 0.0, 0.50, 0.52)]),
        (0, 1, "b", "(b)", r"$g=0.3$", 6.9, [0, 2, 4, 6], [(-1.62, 0.0, 0.52, 0.72)]),
        (1, 0, "c", "(c)", r"$g=0.8$", 8.2, [0, 2, 4, 6, 8], [(2.54, 0.0, 0.52, 0.76)]),
        (1, 1, "d", "(d)", r"$g=0.8$", 8.2, [0, 2, 4, 6, 8], [(2.54, 0.0, 0.52, 0.76)]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), layout="constrained")
        for r, c, tag, lbl, glbl, ymax, yticks, boxes in panel_cfg:
            ax = axes[r, c]
            Aw = np.asarray(d6[f"{tag}_Aw"])
            ax.plot(w, Aw, "-", color="#0072BD", lw=1.2)
            for bx, by, bw, bh in boxes:
                rect = patches.Rectangle((bx, by), bw, bh, lw=1.0, ls=":", ec="black", fc="none")
                ax.add_patch(rect)
            ax.set_xlim(-4.0, 4.0)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_ylim(0.0, ymax)
            ax.set_yticks(yticks)
            if c == 0:
                ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            if r == 1:
                ax.set_xlabel(r"$\omega$")
            ax.text(0.03, 0.87, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.text(0.76, 0.88, glbl, transform=ax.transAxes, fontsize=10.5, fontweight="bold")
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 7 — Pure Anderson (g = 0) DC Conductance sigma_c and n_d vs V_e
# ============================================================================


def compute_fig7(data_dir: Path, *, L_lead: int = 48, workers: int = 4) -> dict:
    """Compute Fig. 7 (1x2): DC differential conductance sigma_c = 2pi dI/dV_e and steady-state n_d."""
    print(f"=== Computing Fig. 7 (Pure Anderson DC transport, L_lead={L_lead}, workers={workers}) ===")
    t0 = time.perf_counter()
    dt = 0.08
    t_max = 0.85 * L_lead
    stride = 4
    n_steps = (int(round(t_max / dt)) // stride) * stride
    t_arr = np.arange(n_steps // stride + 1, dtype=np.float64) * (dt * stride)
    win = (t_arr >= 0.42 * L_lead) & (t_arr <= 0.82 * L_lead)

    def _run_dc_sweep(U: float, Gamma: float, is_kondo: bool, Ve_grid: np.ndarray):
        H_2L, st_2L = solve_two_lead_equilibrium(
            L_lead, eps_d=-0.5, U=U, Gamma=Gamma, g=0.0, is_kondo=is_kondo, static_frame=True
        )
        H_rt = H_2L.with_real_equilibrium(False)
        st_c = st_2L.evolution_state(H_rt, real_time=True)

        @jax.jit
        def _evolve_ve(ve_val):
            H_v = H_rt.with_bias(0.0, ve_val)

            def obs_fn(st, H, _):
                o = H.observables(st)
                return jnp.array([o.I_L, o.I_R, o.n_d])

            _, ser = driver.RealTime(H_v, st_c, dt=dt, integrator="rk4").trajectory(
                n_steps, obs_fn, stride=stride
            )
            return ser

        first = np.asarray(_evolve_ve(jnp.asarray(Ve_grid[0], dtype=jnp.float64)))
        rest_v = list(Ve_grid[1:])
        if workers <= 1:
            rest = [np.asarray(_evolve_ve(jnp.asarray(v, dtype=jnp.float64))) for v in rest_v]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(rest_v))) as ex:
                rest = list(ex.map(lambda v: np.asarray(_evolve_ve(jnp.asarray(v, dtype=jnp.float64))), rest_v))
        all_ser = np.stack([first, *rest], axis=0)
        I_avg = 0.5 * (all_ser[:, :, 0] + all_ser[:, :, 1])
        I_bar = np.mean(I_avg[:, win], axis=1)
        nd_bar = np.mean(all_ser[:, win, 2], axis=1)
        # Differential conductance via central difference on non-uniform grid:
        sigma_c = 2.0 * math.pi * np.gradient(I_bar, Ve_grid, edge_order=2)
        return I_bar, nd_bar, sigma_c

    Ve_a = np.array([-0.50, -0.40, -0.30, -0.20, -0.10, -0.04, 0.00, 0.04, 0.10, 0.20, 0.30, 0.40, 0.50])
    ta = time.perf_counter()
    Ia, nda, siga = _run_dc_sweep(1.0, 0.16, True, Ve_a)
    print(f"  [Fig7a Kondo] ({time.perf_counter()-ta:.1f}s) sigma_c(0)={siga[6]:.3f}, nd=[{nda[0]:.3f}->{nda[-1]:.3f}]")

    Ve_b = np.array([-0.20, -0.05, 0.10, 0.22, 0.30, 0.36, 0.40, 0.44, 0.48, 0.52, 0.58, 0.68, 0.80])
    tb = time.perf_counter()
    Ib, ndb, sigb = _run_dc_sweep(0.05, 0.04, False, Ve_b)
    print(f"  [Fig7b DO] ({time.perf_counter()-tb:.1f}s) max sigma_c={sigb.max():.3f} at Ve={Ve_b[int(np.argmax(sigb))]:.2f}, nd=[{ndb[0]:.3f}->{ndb[-1]:.3f}]")

    d7 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "Ve_a": Ve_a,
        "I_a": Ia,
        "nd_a": nda,
        "sigma_a": siga,
        "Ve_b": Ve_b,
        "I_b": Ib,
        "nd_b": ndb,
        "sigma_b": sigb,
    }
    np.savez(data_dir / "fig7.npz", **d7)
    print(f"Saved fig7.npz in {time.perf_counter()-t0:.1f}s")
    return d7


def plot_fig7(d7: dict, pdf_path: Path) -> None:
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), layout="constrained")

        # (a) Kondo U=1, Gamma=0.16 — midpoint finite differences eliminate boundary overshoot
        ax = axes[0]
        Ve_a = np.asarray(d7["Ve_a"])
        I_a = np.asarray(d7["I_a"])
        mid_a = 0.5 * (Ve_a[:-1] + Ve_a[1:])
        sig_a = 2.0 * math.pi * np.diff(I_a) / np.diff(Ve_a)
        ax.plot(mid_a, sig_a, "-", color="#0072BD", lw=1.45, label=r"$\sigma_c$")
        ax.plot(Ve_a, d7["nd_a"], "o", color="#D95319", ms=3.8, mfc="none", mew=1.0, label=r"$n_d$")
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([-0.5, 0.0, 0.5])
        ax.set_ylim(0.72, 2.12)
        ax.set_yticks([1.0, 1.5, 2.0])
        ax.set_xlabel(r"$V_e$")
        ax.text(0.05, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        # (b) Double-occ U=0.05, Gamma=0.04
        ax = axes[1]
        Ve_b = np.asarray(d7["Ve_b"])
        I_b = np.asarray(d7["I_b"])
        mid_b = 0.5 * (Ve_b[:-1] + Ve_b[1:])
        sig_b = 2.0 * math.pi * np.diff(I_b) / np.diff(Ve_b)
        ax.plot(mid_b, sig_b, "-", color="#0072BD", lw=1.45, label=r"$\sigma_c$")
        ax.plot(Ve_b, d7["nd_b"], "o", color="#E31A1C", ms=3.8, mfc="none", mew=1.0, label=r"$n_d$")
        ax.set_xlim(-0.2, 0.8)
        ax.set_xticks([-0.2, 0.3, 0.8])
        ax.set_ylim(0.0, 2.05)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xlabel(r"$V_e$")
        ax.text(0.05, 0.14, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=8.5)

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 8 & Figure 9 — Pure Anderson (g = 0) THz-Pulse Dynamics & N_tran
# ============================================================================


def compute_fig8_and_fig9(
    data_dir: Path, *, L_lead: int = 60, t_max: float = 52.0, workers: int = 4, kondo_only: bool = False
) -> tuple[dict, dict]:
    """Compute Fig. 8 (2x2 transient I, n_d) and Fig. 9 (1x2 N_tran vs V_{e,0}) at g = 0."""
    print(f"=== Computing Figs. 8 & 9 (Pure Anderson g=0 pulse, L_lead={L_lead}, t_max={t_max}, kondo_only={kondo_only}) ===")
    t0 = time.perf_counter()
    V0_extra = [0.25, 0.75, 1.25, 1.75]
    t_max_ntr = min(t_max, 42.0)
    V0_all = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])

    if kondo_only and (data_dir / "fig8.npz").exists() and (data_dir / "fig9.npz").exists():
        d8_old = dict(np.load(data_dir / "fig8.npz"))
        d9_old = dict(np.load(data_dir / "fig9.npz"))
        t_do, I_do_arr, nd_do_arr, Ntr_do = d8_old["t_do"], d8_old["I_do"], d8_old["nd_do"], d9_old["Ntr_do"]
        print("  [Reusing cached DO row from fig8.npz & fig9.npz]")
    else:
        # Row 1: Double-occupation (U=0.05, g=0, static_frame=True, OP_PEN=0 -> dN ~ 2e-6)
        H_do, st_do = solve_two_lead_equilibrium(
            L_lead, eps_d=-0.5, U=0.05, Gamma=0.04, g=0.0, is_kondo=False, static_frame=True
        )
        t1 = time.perf_counter()
        t_do, ser_do = run_pulse_batch(
            H_do, st_do, PULSE_V0_TRACES, dt=0.10, t_max=t_max, stride=2, op_pen=0.0, workers=workers
        )
        print(f"  [Fig8ab DO traces] ({time.perf_counter()-t1:.1f}s) max|Ip|={np.max(np.abs(ser_do[:,:,3])):.5f}")

        t2 = time.perf_counter()
        t_do_x, ser_do_x = run_pulse_batch(
            H_do, st_do, V0_extra, dt=0.10, t_max=t_max_ntr, stride=2, op_pen=0.0, workers=workers
        )
        print(f"  [Fig9a DO extra V0] ({time.perf_counter()-t2:.1f}s)")

        m_do_pre = t_do <= t_max_ntr + 1e-6
        Ntr_do = np.zeros_like(V0_all)
        for k, v in enumerate(PULSE_V0_TRACES):
            idx = int(np.argmin(np.abs(V0_all - v)))
            Ntr_do[idx] = float(np.trapezoid(ser_do[k, m_do_pre, 3], t_do[m_do_pre]))
        for k, v in enumerate(V0_extra):
            idx = int(np.argmin(np.abs(V0_all - v)))
            Ntr_do[idx] = float(np.trapezoid(ser_do_x[k, :, 3], t_do_x))
        I_do_arr = -ser_do[:, :, 3]
        nd_do_arr = ser_do[:, :, 0]
        print(f"  [Fig9a N_tran DO]: {np.round(Ntr_do * 1e3, 3)} x10^-3")

    # Row 2: Kondo (U=1.0, g=0, static_frame=True, equilibrium & dynamics BOTH under H + H_Lambda(3.5)!)
    H_k, st_k = solve_two_lead_equilibrium(
        L_lead, eps_d=-0.5, U=1.0, Gamma=0.04, g=0.0, is_kondo=True, static_frame=True, op_pen=3.5
    )
    t3 = time.perf_counter()
    t_k, ser_k = run_pulse_batch(
        H_k, st_k, PULSE_V0_TRACES, dt=0.06, t_max=t_max, stride=4, op_pen=3.5, workers=workers
    )
    dN_k = float(np.max(np.abs(ser_k[:, :, 5] - ser_k[:, 0:1, 5])))
    pre_I_k = float(np.max(np.abs(ser_k[:, t_k < 3.0, 3])))
    print(f"  [Fig8cd Kondo traces] ({time.perf_counter()-t3:.1f}s) max|Ip|={np.max(np.abs(ser_k[:,:,3])):.5f}, pre_I={pre_I_k:.2e}, dN={dN_k:.2e}")

    t4 = time.perf_counter()
    t_k_x, ser_k_x = run_pulse_batch(
        H_k, st_k, V0_extra, dt=0.06, t_max=t_max_ntr, stride=4, op_pen=3.5, workers=workers
    )
    print(f"  [Fig9b Kondo extra V0] ({time.perf_counter()-t4:.1f}s)")

    m_k_pre = t_k <= t_max_ntr + 1e-6
    Ntr_k = np.zeros_like(V0_all)
    for k, v in enumerate(PULSE_V0_TRACES):
        idx = int(np.argmin(np.abs(V0_all - v)))
        Ntr_k[idx] = float(np.trapezoid(ser_k[k, m_k_pre, 3], t_k[m_k_pre]))
    for k, v in enumerate(V0_extra):
        idx = int(np.argmin(np.abs(V0_all - v)))
        Ntr_k[idx] = float(np.trapezoid(ser_k_x[k, :, 3], t_k_x))
    print(f"  [Fig9b N_tran Kondo]: {np.round(Ntr_k * 1e3, 3)} x10^-3")

    d8 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64),
        "t_do": t_do,
        "I_do": I_do_arr,
        "nd_do": nd_do_arr,
        "t_k": t_k,
        "I_k": -ser_k[:, :, 3],
        "nd_k": ser_k[:, :, 0],
        "dN_k": np.array(dN_k, dtype=np.float64),
    }
    d9 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "V0": V0_all,
        "Ntr_do": Ntr_do,
        "Ntr_k": Ntr_k,
    }
    np.savez(data_dir / "fig8.npz", **d8)
    np.savez(data_dir / "fig9.npz", **d9)
    print(f"Saved fig8.npz & fig9.npz in {time.perf_counter()-t0:.1f}s")
    return d8, d9


def plot_fig8(d8: dict, pdf_path: Path) -> None:
    L_lead = int(d8["L_lead"])
    t_do = np.asarray(d8["t_do"])
    t_k = np.asarray(d8["t_k"])
    # Cap plot strictly before the finite-lead boundary reflection t_ref ~ L_lead - 8
    t_end = min(float(t_do[-1]), 50.0) if L_lead < 80 else float(t_do[-1])
    V0s = np.asarray(d8["V0_traces"])
    xt = [0, int(t_end // 2), int(t_end)]

    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6), layout="constrained")
        panels = [
            (0, 0, t_do[m_do], np.asarray(d8["I_do"])[:, m_do] * 1e3, "Current", "(a)", True, (-4.9, 1.3), [-4, -2, 0]),
            (0, 1, t_do[m_do], np.asarray(d8["nd_do"])[:, m_do], r"$n_d$", "(b)", False, (1.85, 1.93), [1.86, 1.89, 1.92]),
            (1, 0, t_k[m_k], np.asarray(d8["I_k"])[:, m_k], "Current", "(c)", False, (-0.024, 0.015), [-0.02, -0.01, 0, 0.01]),
            (1, 1, t_k[m_k], np.asarray(d8["nd_k"])[:, m_k], r"$n_d$", "(d)", False, (0.93, 1.08), [0.95, 1.0, 1.05]),
        ]
        for r, c, tv, yarr, ylab, lbl, has_1e3, ylim, yticks in panels:
            ax = axes[r, c]
            markevery = max(1, len(tv) // 55)
            for k, v0 in enumerate(V0s):
                st = dict(PULSE_STYLES[k])
                if st["marker"] is not None:
                    st["markevery"] = markevery
                ax.plot(tv, yarr[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
            ax.set_xlim(0.0, t_end)
            ax.set_xticks(xt)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_ylabel(ylab)
            if r == 1:
                ax.set_xlabel(r"$t$")
            if has_1e3:
                ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
            ax.text(0.84, 0.86, lbl, transform=ax.transAxes, fontsize=13, fontweight="bold")
            ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def plot_fig9(d9: dict, pdf_path: Path) -> None:
    V0 = np.asarray(d9["V0"])
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
        # (a) DO
        ax = axes[0]
        y_do = np.asarray(d9["Ntr_do"]) * 1e3
        ax.plot(V0, y_do, "-o", color="#0072BD", lw=1.4, ms=3.5, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 20.0)
        ax.set_yticks([0, 10, 20])
        ax.set_xlabel(r"$V_{e,0}$")
        ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.85, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        # (b) Kondo
        ax = axes[1]
        y_k = np.asarray(d9["Ntr_k"]) * 1e3
        ymax_k = max(4.0, math.ceil(float(y_k.max()) * 1.12))
        ax.plot(V0, y_k, "-o", color="#0072BD", lw=1.4, ms=3.5, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, ymax_k)
        ax.set_xlabel(r"$V_{e,0}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.85, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 10 & Figure 11 — Anderson-Holstein (g = 0.2) THz-Pulse Dynamics & N_tran
# ============================================================================


def compute_fig10_and_fig11(
    data_dir: Path, *, L_lead: int = 60, t_max: float = 52.0, workers: int = 4, kondo_only: bool = False
) -> tuple[dict, dict]:
    """Compute Fig. 10 (2x3) and Fig. 11 (2x2) at exact g = 0.2, omega_b = 1."""
    print(f"=== Computing Figs. 10 & 11 (Anderson-Holstein g=0.2, L_lead={L_lead}, t_max={t_max}, kondo_only={kondo_only}) ===")
    t0 = time.perf_counter()
    V0_extra = [0.25, 0.75, 1.25, 1.75]
    t_max_ntr = min(t_max, 44.0)
    V0_all = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])

    def _avg_over_osc(t_arr: np.ndarray, Q_arr: np.ndarray) -> float:
        """Average N_tran(t) over identical pre-reflection 3-period phonon window ending at t_max_ntr."""
        t_hi = min(float(t_arr[-1]), t_max_ntr)
        t_lo = max(20.0, t_hi - 3.0 * 2.0 * math.pi)
        m = (t_arr >= t_lo) & (t_arr <= t_hi)
        return float(np.mean(Q_arr[m]))

    if kondo_only and (data_dir / "fig10.npz").exists() and (data_dir / "fig11.npz").exists():
        d10_old = dict(np.load(data_dir / "fig10.npz"))
        d11_old = dict(np.load(data_dir / "fig11.npz"))
        t_do = d10_old["t_do"]
        nd_do, x_do, p_do, I_do = d10_old["nd_do"], d10_old["x_do"], d10_old["p_do"], d10_old["I_do"]
        Q_do_t, Ntr_do_avg = d11_old["Q_do_t"], d11_old["Ntr_do_avg"]
        # Recompute the 4 trace points in Ntr_do_avg using the exact same pre-reflection window
        Ntr_do_avg = Ntr_do_avg.copy()
        for k, v in enumerate(PULSE_V0_TRACES):
            idx = int(np.argmin(np.abs(V0_all - v)))
            Ntr_do_avg[idx] = _avg_over_osc(t_do, Q_do_t[k])
        print("  [Reusing cached DO row from fig10.npz & fig11.npz]")
    else:
        # Row 1: Double-occ (U=0.05, g=0.2, moving polaron, OP_PEN=0 -> dN ~ 1e-5)
        H_do, st_do = solve_two_lead_equilibrium(
            L_lead, eps_d=-0.5, U=0.05, Gamma=0.04, g=0.2, omega_b=1.0, is_kondo=False, static_frame=False
        )
        t1 = time.perf_counter()
        t_do, ser_do = run_pulse_batch(
            H_do, st_do, PULSE_V0_TRACES, dt=0.10, t_max=t_max, stride=2, op_pen=0.0, workers=workers
        )
        dt_do_s = float(t_do[1] - t_do[0])
        Q_do_t = np.stack(
            [np.asarray(ah._cumulative_trapezoid(jnp.asarray(ser_do[k, :, 3]), dt_do_s)) for k in range(len(PULSE_V0_TRACES))],
            axis=0,
        )
        nd_do, x_do, p_do, I_do = ser_do[:, :, 0], ser_do[:, :, 1], ser_do[:, :, 2], -ser_do[:, :, 3]
        print(
            f"  [Fig10abc DO g=0.2] ({time.perf_counter()-t1:.1f}s) "
            f"nd0={nd_do[0,0]:.4f}, x0={x_do[0,0]:+.4f}, Q_end(2)={Q_do_t[-1,-1]:+.5f}"
        )

        t2 = time.perf_counter()
        t_do_x, ser_do_x = run_pulse_batch(
            H_do, st_do, V0_extra, dt=0.10, t_max=t_max_ntr, stride=2, op_pen=0.0, workers=workers
        )
        dt_do_xs = float(t_do_x[1] - t_do_x[0])
        print(f"  [Fig11b DO extra V0] ({time.perf_counter()-t2:.1f}s)")

        Ntr_do_avg = np.zeros_like(V0_all)
        for k, v in enumerate(PULSE_V0_TRACES):
            idx = int(np.argmin(np.abs(V0_all - v)))
            Ntr_do_avg[idx] = _avg_over_osc(t_do, Q_do_t[k])
        for k, v in enumerate(V0_extra):
            idx = int(np.argmin(np.abs(V0_all - v)))
            Qk = np.asarray(ah._cumulative_trapezoid(jnp.asarray(ser_do_x[k, :, 3]), dt_do_xs))
            Ntr_do_avg[idx] = _avg_over_osc(t_do_x, Qk)
        print(f"  [Fig11b avg N_tran DO]: {np.round(Ntr_do_avg * 1e3, 3)} x10^-3")

    # Row 2: Kondo (U=1.0, g=0.2, moving polaron, BOTH equilibrium & dynamics under H + H_Lambda(3.0)!)
    H_k, st_k = solve_two_lead_equilibrium(
        L_lead, eps_d=-0.5, U=1.0, Gamma=0.04, g=0.2, omega_b=1.0, is_kondo=True, static_frame=False, op_pen=3.0
    )
    t3 = time.perf_counter()
    t_k, ser_k = run_pulse_batch(
        H_k, st_k, PULSE_V0_TRACES, dt=0.06, t_max=t_max, stride=4, op_pen=3.0, workers=workers
    )
    dt_k_s = float(t_k[1] - t_k[0])
    Q_k_t = np.stack(
        [np.asarray(ah._cumulative_trapezoid(jnp.asarray(ser_k[k, :, 3]), dt_k_s)) for k in range(len(PULSE_V0_TRACES))],
        axis=0,
    )
    dN_k = float(np.max(np.abs(ser_k[:, :, 5] - ser_k[:, 0:1, 5])))
    pre_I_k = float(np.max(np.abs(ser_k[:, t_k < 3.0, 3])))
    print(
        f"  [Fig10def Kondo g=0.2] ({time.perf_counter()-t3:.1f}s) "
        f"nd0={ser_k[0,0,0]:.4f}, x0={ser_k[0,0,1]:+.4f}, pre_I={pre_I_k:.2e}, "
        f"Q_max(2)={Q_k_t[-1].max():+.4f}, Q_avg(2)={_avg_over_osc(t_k, Q_k_t[-1]):+.5f}, dN={dN_k:.2e}"
    )

    t4 = time.perf_counter()
    t_k_x, ser_k_x = run_pulse_batch(
        H_k, st_k, V0_extra, dt=0.06, t_max=t_max_ntr, stride=4, op_pen=3.0, workers=workers
    )
    dt_k_xs = float(t_k_x[1] - t_k_x[0])
    print(f"  [Fig11d Kondo extra V0] ({time.perf_counter()-t4:.1f}s)")

    Ntr_k_avg = np.zeros_like(V0_all)
    for k, v in enumerate(PULSE_V0_TRACES):
        idx = int(np.argmin(np.abs(V0_all - v)))
        Ntr_k_avg[idx] = _avg_over_osc(t_k, Q_k_t[k])
    for k, v in enumerate(V0_extra):
        idx = int(np.argmin(np.abs(V0_all - v)))
        Qk = np.asarray(ah._cumulative_trapezoid(jnp.asarray(ser_k_x[k, :, 3]), dt_k_xs))
        Ntr_k_avg[idx] = _avg_over_osc(t_k_x, Qk)
    print(f"  [Fig11d avg N_tran Kondo]: {np.round(Ntr_k_avg * 1e3, 3)} x10^-3")

    d10 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64),
        "t_do": t_do,
        "nd_do": nd_do,
        "x_do": x_do,
        "p_do": p_do,
        "I_do": I_do,
        "t_k": t_k,
        "nd_k": ser_k[:, :, 0],
        "x_k": ser_k[:, :, 1],
        "p_k": ser_k[:, :, 2],
        "I_k": -ser_k[:, :, 3],
        "dN_k": np.array(dN_k, dtype=np.float64),
    }
    d11 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64),
        "t_do": t_do,
        "Q_do_t": Q_do_t,
        "t_k": t_k,
        "Q_k_t": Q_k_t,
        "V0": V0_all,
        "Ntr_do_avg": Ntr_do_avg,
        "Ntr_k_avg": Ntr_k_avg,
    }
    np.savez(data_dir / "fig10.npz", **d10)
    np.savez(data_dir / "fig11.npz", **d11)
    print(f"Saved fig10.npz & fig11.npz in {time.perf_counter()-t0:.1f}s")
    return d10, d11


def plot_fig10(d10: dict, pdf_path: Path) -> None:
    L_lead = int(d10["L_lead"])
    t_do = np.asarray(d10["t_do"])
    t_k = np.asarray(d10["t_k"])
    t_end = min(float(t_do[-1]), float(t_k[-1]), 50.0) if L_lead < 80 else min(float(t_do[-1]), float(t_k[-1]))
    xt = [0, int(t_end // 2), int(t_end)]
    V0s = np.asarray(d10["V0_traces"])
    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6

    with plotting.style():
        fig = plt.figure(figsize=(10.6, 6.6), layout="constrained")
        outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.18, wspace=0.14)

        def _plot_curves(ax, tv, yarr, mark_n=50):
            me = max(1, len(tv) // mark_n)
            for k, v0 in enumerate(V0s):
                st = dict(PULSE_STYLES[k])
                if st["marker"] is not None:
                    st["markevery"] = me
                ax.plot(tv, yarr[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)

        # Row 1: Double-occ (a) n_d, (b) x_0/p_0, (c) Current
        ax_a = fig.add_subplot(outer[0, 0])
        _plot_curves(ax_a, t_do[m_do], np.asarray(d10["nd_do"])[:, m_do])
        ax_a.set_xlim(0, t_end); ax_a.set_xticks(xt)
        ax_a.set_ylim(1.84, 1.924); ax_a.set_yticks([1.84, 1.88, 1.92])
        ax_a.set_xlabel(r"$t$"); ax_a.set_ylabel(r"$n_d$")
        ax_a.text(0.84, 0.86, "(a)", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold")
        ax_a.legend(loc="lower right", bbox_to_anchor=(0.96, 0.12), frameon=True, edgecolor="black", fontsize=7.5)

        gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.10)
        ax_b1 = fig.add_subplot(gs_b[0, 0])
        ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
        _plot_curves(ax_b1, t_do[m_do], np.asarray(d10["x_do"])[:, m_do], mark_n=45)
        ax_b1.set_ylim(-0.09, 0.042); ax_b1.set_yticks([-0.08, -0.04, 0.0])
        ax_b1.set_ylabel(r"$x_0$")
        ax_b1.tick_params(labelbottom=False)
        ax_b1.text(0.84, 0.74, "(b)", transform=ax_b1.transAxes, fontsize=12.5, fontweight="bold")
        ax_b1.legend(loc="upper left", ncol=2, frameon=True, edgecolor="black", fontsize=6.1, columnspacing=0.45, handlelength=1.2)
        _plot_curves(ax_b2, t_do[m_do], np.asarray(d10["p_do"])[:, m_do], mark_n=45)
        ax_b2.set_xlim(0, t_end); ax_b2.set_xticks(xt)
        ax_b2.set_ylim(-0.052, 0.052); ax_b2.set_yticks([-0.05, 0.0, 0.05])
        ax_b2.set_xlabel(r"$t$"); ax_b2.set_ylabel(r"$p_0$")

        ax_c = fig.add_subplot(outer[0, 2])
        _plot_curves(ax_c, t_do[m_do], np.asarray(d10["I_do"])[:, m_do] * 1e3)
        ax_c.set_xlim(0, t_end); ax_c.set_xticks(xt)
        ax_c.set_ylim(-5.0, 2.0); ax_c.set_yticks([-4, -2, 0, 2])
        ax_c.set_xlabel(r"$t$"); ax_c.set_ylabel("Current")
        ax_c.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax_c.transAxes, fontsize=8.0)
        ax_c.text(0.84, 0.86, "(c)", transform=ax_c.transAxes, fontsize=12.5, fontweight="bold")
        ax_c.legend(loc="lower right", bbox_to_anchor=(0.96, 0.06), frameon=True, edgecolor="black", fontsize=7.5)

        # Row 2: Kondo (d) n_d, (e) x_0/p_0, (f) Current
        ax_d = fig.add_subplot(outer[1, 0])
        _plot_curves(ax_d, t_k[m_k], np.asarray(d10["nd_k"])[:, m_k])
        ax_d.set_xlim(0, t_end); ax_d.set_xticks(xt)
        ax_d.set_ylim(0.88, 1.048); ax_d.set_yticks([0.9, 0.95, 1.0])
        ax_d.set_xlabel(r"$t$"); ax_d.set_ylabel(r"$n_d$")
        ax_d.text(0.84, 0.86, "(d)", transform=ax_d.transAxes, fontsize=12.5, fontweight="bold")
        ax_d.legend(loc="lower right", bbox_to_anchor=(0.96, 0.08), frameon=True, edgecolor="black", fontsize=7.5)

        gs_e = outer[1, 1].subgridspec(2, 1, hspace=0.10)
        ax_e1 = fig.add_subplot(gs_e[0, 0])
        ax_e2 = fig.add_subplot(gs_e[1, 0], sharex=ax_e1)
        _plot_curves(ax_e1, t_k[m_k], np.asarray(d10["x_k"])[:, m_k], mark_n=45)
        ax_e1.set_ylim(-0.50, -0.25); ax_e1.set_yticks([-0.5, -0.4, -0.3])
        ax_e1.set_ylabel(r"$x_0$")
        ax_e1.tick_params(labelbottom=False)
        ax_e1.text(0.84, 0.74, "(e)", transform=ax_e1.transAxes, fontsize=12.5, fontweight="bold")
        ax_e1.legend(loc="upper left", ncol=2, frameon=True, edgecolor="black", fontsize=6.1, columnspacing=0.45, handlelength=1.2)
        _plot_curves(ax_e2, t_k[m_k], np.asarray(d10["p_k"])[:, m_k], mark_n=45)
        ax_e2.set_xlim(0, t_end); ax_e2.set_xticks(xt)
        ax_e2.set_ylim(-0.10, 0.10); ax_e2.set_yticks([-0.1, 0.0, 0.1])
        ax_e2.set_xlabel(r"$t$"); ax_e2.set_ylabel(r"$p_0$")

        ax_f = fig.add_subplot(outer[1, 2])
        _plot_curves(ax_f, t_k[m_k], np.asarray(d10["I_k"])[:, m_k])
        ax_f.set_xlim(0, t_end); ax_f.set_xticks(xt)
        ax_f.set_ylim(-0.025, 0.012); ax_f.set_yticks([-0.02, -0.01, 0.0, 0.01])
        ax_f.set_xlabel(r"$t$"); ax_f.set_ylabel("Current")
        ax_f.text(0.84, 0.86, "(f)", transform=ax_f.transAxes, fontsize=12.5, fontweight="bold")
        ax_f.legend(loc="lower right", bbox_to_anchor=(0.96, 0.06), frameon=True, edgecolor="black", fontsize=7.5)

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


def plot_fig11(d11: dict, pdf_path: Path) -> None:
    L_lead = int(d11["L_lead"])
    t_do = np.asarray(d11["t_do"])
    t_k = np.asarray(d11["t_k"])
    t_end = min(float(t_do[-1]), float(t_k[-1]), 50.0) if L_lead < 80 else min(float(t_do[-1]), float(t_k[-1]))
    xt = [0, int(t_end // 2), int(t_end)]
    V0s = np.asarray(d11["V0_traces"])
    V0_all = np.asarray(d11["V0"])
    m_do = t_do <= t_end + 1e-6
    m_k = t_k <= t_end + 1e-6

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.8), layout="constrained")

        # (a) DO N_tran(t)
        ax = axes[0, 0]
        me = max(1, int(np.sum(m_do)) // 55)
        Q_do = np.asarray(d11["Q_do_t"])[:, m_do] * 1e3
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t_do[m_do], Q_do[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
        ax.set_xlim(0, t_end); ax.set_xticks(xt)
        ax.set_ylim(0.0, 21.5); ax.set_yticks([0, 10, 20])
        ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", ncol=2, frameon=True, edgecolor="black", fontsize=6.9, columnspacing=0.5, handlelength=1.3)

        # (b) DO avg N_tran vs V_{e,0}
        ax = axes[0, 1]
        ax.plot(V0_all, d11["Ntr_do_avg"], "-o", color="#0072BD", lw=1.4, ms=3.4, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 0.0205); ax.set_yticks([0.0, 0.01, 0.02])
        ax.text(0.04, 0.86, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        # (c) Kondo N_tran(t)
        ax = axes[1, 0]
        me_k = max(1, int(np.sum(m_k)) // 55)
        Q_k = np.asarray(d11["Q_k_t"])[:, m_k]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me_k
            ax.plot(t_k[m_k], Q_k[k], color=PULSE_COLORS[k], label=rf"$V_{{e,0}}={v0:g}$", **st)
        ax.set_xlim(0, t_end); ax.set_xticks(xt)
        ax.set_ylim(0.0, 0.06); ax.set_yticks([0.0, 0.03, 0.06])
        ax.set_xlabel(r"$t$"); ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.04, 0.86, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, edgecolor="black", fontsize=7.8)

        # (d) Kondo avg N_tran vs V_{e,0}
        ax = axes[1, 1]
        yk = np.asarray(d11["Ntr_k_avg"]) * 1e3
        ymax_k = max(4.0, math.ceil(float(yk.max()) * 1.15))
        ax.plot(V0_all, yk, "-o", color="#0072BD", lw=1.4, ms=3.4, mfc="white", mew=0.9)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, ymax_k)
        ax.set_xlabel(r"$V_{e,0}$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.04, 0.86, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# Figure 12 — Appendix E Non-Interacting Tight-Binding RLM (Exact L_lead = 100)
# ============================================================================


def _rlm_tb_pulse(
    L_lead: int,
    eps_d: float,
    Gamma: float,
    V0: float,
    *,
    t_max: float = 100.0,
    dt: float = 0.025,
    stride: int = 4,
    t_c: float = 5.0,
    alpha: float = 1.0,
    omega_d: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact non-interacting spinless tight-binding RLM under pulse Eq. (54)."""
    V = math.sqrt(Gamma)
    N = 2 * L_lead + 1
    H0 = np.zeros((N, N), dtype=np.complex128)
    for j in range(L_lead - 1):
        H0[j, j + 1] = H0[j + 1, j] = -1.0
    for j in range(L_lead + 1, 2 * L_lead):
        H0[j, j + 1] = H0[j + 1, j] = -1.0
    H0[L_lead, L_lead] = eps_d
    H0[L_lead - 1, L_lead] = H0[L_lead, L_lead - 1] = V
    H0[L_lead + 1, L_lead] = H0[L_lead, L_lead + 1] = V

    evals, evecs = np.linalg.eigh(H0)
    # Match paper's L=100 half-filling convention (including the zero mode at eps_d=0)
    occ = evals <= 1e-12
    U_occ = evecs[:, occ].astype(np.complex128)

    n_steps = (int(round(t_max / dt)) // stride) * stride
    n_samples = n_steps // stride
    t_arr = np.arange(n_samples + 1, dtype=np.float64) * (dt * stride)
    I_paper = np.zeros(n_samples + 1, dtype=np.float64)

    def _ve(tv: float) -> float:
        return -V0 * math.exp(-alpha * alpha * (tv - t_c) ** 2) * math.sin(omega_d * (tv - t_c))

    def _rhs(U_m: np.ndarray, tv: float) -> np.ndarray:
        HU = H0 @ U_m
        HU[L_lead + 1 :] -= _ve(tv) * U_m[L_lead + 1 :]
        return -1j * HU

    def _cur(U_m: np.ndarray) -> float:
        return 2.0 * V * float(np.imag(np.vdot(U_m[L_lead - 1], U_m[L_lead])))

    U = U_occ.copy()
    I_paper[0] = _cur(U)
    for s in range(n_samples):
        for k in range(stride):
            tv = (s * stride + k) * dt
            k1 = _rhs(U, tv)
            k2 = _rhs(U + 0.5 * dt * k1, tv + 0.5 * dt)
            k3 = _rhs(U + 0.5 * dt * k2, tv + 0.5 * dt)
            k4 = _rhs(U + dt * k3, tv + dt)
            U = U + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        I_paper[s + 1] = _cur(U)

    N_tran = float(-np.trapezoid(I_paper, t_arr))
    return t_arr, I_paper, N_tran


def compute_fig12(data_dir: Path, *, L_lead: int = 100) -> dict:
    """Compute Fig. 12 (Appendix E, 2x2): exact tight-binding RLM at L_lead=100, t_max=100."""
    print(f"=== Computing Fig. 12 (Appendix E tight-binding RLM, L_lead={L_lead}) ===")
    t0 = time.perf_counter()
    V0_sweep = np.linspace(0.0, 2.0, 21)

    I_m05, I_0 = [], []
    t_arr = None
    for v0 in PULSE_V0_TRACES:
        t_arr, ia, _ = _rlm_tb_pulse(L_lead, -0.5, 0.25, v0, t_max=100.0, dt=0.04, stride=5)
        _, ib, _ = _rlm_tb_pulse(L_lead, 0.0, 0.25, v0, t_max=100.0, dt=0.04, stride=5)
        I_m05.append(ia)
        I_0.append(ib)
    I_m05 = np.stack(I_m05, axis=0)
    I_0 = np.stack(I_0, axis=0)

    Ntr_m05 = np.zeros_like(V0_sweep)
    Ntr_0 = np.zeros_like(V0_sweep)
    for idx, v0 in enumerate(V0_sweep):
        if v0 == 0.0:
            continue
        _, _, Ntr_m05[idx] = _rlm_tb_pulse(L_lead, -0.5, 0.25, float(v0), t_max=100.0, dt=0.04, stride=5)
        _, _, Ntr_0[idx] = _rlm_tb_pulse(L_lead, 0.0, 0.25, float(v0), t_max=100.0, dt=0.04, stride=5)

    print(
        f"  [Fig12 done in {time.perf_counter()-t0:.1f}s] "
        f"eps=-0.5: I=[{I_m05[-1].min():+.4f},{I_m05[-1].max():+.4f}], Ntr(2)={Ntr_m05[-1]:.5f} | "
        f"eps=0.0: I=[{I_0[-1].min():+.4f},{I_0[-1].max():+.4f}], Ntr(2)={Ntr_0[-1]:.5f}"
    )
    d12 = {
        "L_lead": np.array(L_lead, dtype=np.int32),
        "t": t_arr,
        "V0_traces": np.asarray(PULSE_V0_TRACES, dtype=np.float64),
        "I_m05": I_m05,
        "I_0": I_0,
        "V0_sweep": V0_sweep,
        "Ntr_m05": Ntr_m05,
        "Ntr_0": Ntr_0,
    }
    np.savez(data_dir / "fig12.npz", **d12)
    return d12


def plot_fig12(d12: dict, pdf_path: Path) -> None:
    t = np.asarray(d12["t"])
    V0s = np.asarray(d12["V0_traces"])
    V0_sw = np.asarray(d12["V0_sweep"])
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6), layout="constrained")
        me = max(1, len(t) // 65)

        # (a) eps_d = -0.5 Current
        ax = axes[0, 0]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t, d12["I_m05"][k], color=PULSE_COLORS[k], label=rf"$V_0={v0:g}$", **st)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.049, 0.030); ax.set_yticks([-0.04, -0.02, 0.0, 0.02])
        ax.set_xlabel(r"$t$"); ax.set_ylabel("Current")
        ax.text(0.84, 0.86, "(a)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        # (b) eps_d = 0 Current
        ax = axes[0, 1]
        for k, v0 in enumerate(V0s):
            st = dict(PULSE_STYLES[k])
            if st["marker"] is not None:
                st["markevery"] = me
            ax.plot(t, d12["I_0"][k], color=PULSE_COLORS[k], label=rf"$V_0={v0:g}$", **st)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.054, 0.042); ax.set_yticks([-0.04, 0.0, 0.04])
        ax.set_xlabel(r"$t$")
        ax.text(0.84, 0.86, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", bbox_to_anchor=(0.95, 0.14), frameon=True, edgecolor="black", fontsize=8.0)

        # (c) eps_d = -0.5 N_tran vs V_0 (correctly labeled V_0, fixing paper's MATLAB index erratum!)
        ax = axes[1, 0]
        ax.plot(V0_sw, d12["Ntr_m05"], "-", color="#0072BD", lw=1.45)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 0.035); ax.set_yticks([0.0, 0.01, 0.02, 0.03])
        ax.set_xlabel(r"$V_0$"); ax.set_ylabel(r"$N_{\mathrm{tran}}$")
        ax.text(0.84, 0.86, "(c)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        # (d) eps_d = 0 N_tran vs V_0
        ax = axes[1, 1]
        ax.plot(V0_sw, np.asarray(d12["Ntr_0"]) * 1e3, "-", color="#0072BD", lw=1.45)
        ax.set_xlim(0.0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.set_ylim(0.0, 4.0); ax.set_yticks([0, 2, 4])
        ax.set_xlabel(r"$V_0$")
        ax.text(0.01, 1.02, r"$\times 10^{-3}$", transform=ax.transAxes, fontsize=8.5)
        ax.text(0.84, 0.86, "(d)", transform=ax.transAxes, fontsize=13, fontweight="bold")

        plotting.savepdf(fig, pdf_path)
        plt.close(fig)


# ============================================================================
# CLI Main Entry Point
# ============================================================================


FIG_PDF_NAMES = {
    3: "fig_1904_3_corr_g0.pdf",
    4: "fig_1904_4_sf_g0.pdf",
    5: "fig_1904_5_eq_phonon.pdf",
    6: "fig_1904_6_sf_phonon.pdf",
    7: "fig_1904_7_dc_g0.pdf",
    8: "fig_1904_8_pulse_g0.pdf",
    9: "fig_1904_9_ntr_g0.pdf",
    10: "fig_1904_10_pulse_phonon.pdf",
    11: "fig_1904_11_ntr_phonon.pdf",
    12: "fig_1904_12_rlm_tb.pdf",
}

PLOT_FUNCS = {
    3: plot_fig3,
    4: plot_fig4,
    5: plot_fig5,
    6: plot_fig6,
    7: plot_fig7,
    8: plot_fig8,
    9: plot_fig9,
    10: plot_fig10,
    11: plot_fig11,
    12: plot_fig12,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Complete 1-to-1 reproduction of all 10 numerical figures in arXiv:1904.00932."
    )
    parser.add_argument(
        "--figs",
        type=str,
        default="3,4,5,6,7,8,9,10,11,12",
        help="Comma-separated figure numbers to compute/plot (default: 3,4,5,6,7,8,9,10,11,12).",
    )
    parser.add_argument(
        "--profile",
        choices=("local", "full"),
        default="local",
        help="local: N=101/100 eq & RLM, L_lead=48 (Fig 7), L_lead=60 t=60 (Figs 8-11); full: L_lead=100 t=100.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU threads for bias/pulse sweeps.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDFs.")
    parser.add_argument("--datadir", type=Path, default=DEFAULT_DATA_DIR, help="Cache directory for NPZ files.")
    parser.add_argument("--plot-only", action="store_true", help="Plot PDFs from cached NPZ files without computing.")
    parser.add_argument("--kondo-only", action="store_true", help="Reuse cached DO row and recompute only Kondo row in Figs. 8-11.")
    args = parser.parse_args()

    figs = sorted({int(tok.strip()) for tok in args.figs.split(",") if tok.strip()})
    for fnum in figs:
        if fnum not in FIG_PDF_NAMES:
            raise ValueError(f"Invalid figure number {fnum}; expected subset of {sorted(FIG_PDF_NAMES)}.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    args.datadir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        jax.config.update("jax_enable_x64", True)
        L_dc = 48 if args.profile == "local" else 100
        L_pulse = 60 if args.profile == "local" else 100
        t_pulse = 52.0 if args.profile == "local" else 100.0

        if 3 in figs or 4 in figs:
            compute_fig3_and_fig4(args.datadir, N_bath=101)
        if 5 in figs:
            compute_fig5(args.datadir)
        if 6 in figs:
            compute_fig6(args.datadir, N_bath=101)
        if 7 in figs:
            compute_fig7(args.datadir, L_lead=L_dc, workers=args.workers)
        if 8 in figs or 9 in figs:
            compute_fig8_and_fig9(
                args.datadir, L_lead=L_pulse, t_max=t_pulse, workers=args.workers, kondo_only=args.kondo_only
            )
        if 10 in figs or 11 in figs:
            compute_fig10_and_fig11(
                args.datadir, L_lead=L_pulse, t_max=t_pulse, workers=args.workers, kondo_only=args.kondo_only
            )
        if 12 in figs:
            compute_fig12(args.datadir, L_lead=100)

    for fnum in figs:
        npz_path = args.datadir / f"fig{fnum}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing cached data {npz_path}; run without --plot-only first.")
        data = dict(np.load(npz_path))
        pdf_path = args.outdir / FIG_PDF_NAMES[fnum]
        PLOT_FUNCS[fnum](data, pdf_path)
        print(f"Plotted Fig. {fnum} -> {pdf_path}")


if __name__ == "__main__":
    main()
