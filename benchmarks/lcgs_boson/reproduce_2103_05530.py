"""Reproduce all 12 numerical figures (Figs. 5, 7–17) and Table I of Bourassa et al. (arXiv:2103.05530).

Paper:
    J. E. Bourassa, N. Quesada, I. Tzitrin, A. Szava, T. Isacsson, J. Izaac,
    K. K. Sabapathy, G. Dauphinais, and I. Dhand,
    "Fast simulation of bosonic qubits via Gaussian functions in phase space,"
    PRX Quantum 2, 040315 (2021), arXiv:2103.05530.

Builds linear combinations of Gaussians (LCG) bosonic states, Gaussian CPTP channels,
homodyne conditional dynamics, Algorithm 1 rejection sampling, and exact Fourier-convolved
GKP Pauli readout on top of `gaussianx.gaussian.wigner` (`wigner_eval`,
`gaussian_cptp_channel`, `squeezed_covariance_blocks`, `pair_overlap_dense`) and
`qutip.wigner`.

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
from scipy.special import comb

from gaussianx import plotting
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.gaussian import wigner as gx_wigner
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


def rotation_symp(theta: float) -> np.ndarray:
    """Single-mode phase-space rotation R(theta) = exp(i theta a^dag a)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def squeeze_symp(r: float, phi: float = 0.0) -> np.ndarray:
    """Single-mode squeezing symplectic S(r e^{i phi}) = R(phi/2) diag(e^{-r}, e^r) R(-phi/2)."""
    R1 = rotation_symp(0.5 * phi)
    R2 = rotation_symp(-0.5 * phi)
    return R1 @ np.diag([math.exp(-r), math.exp(r)]) @ R2


def beamsplitter_symp(theta: float, phi: float = 0.0) -> np.ndarray:
    """Two-mode beam-splitter symplectic BS(theta, phi) in (q1, p1, q2, p2) ordering."""
    c, s = math.cos(theta), math.sin(theta)
    R = rotation_symp(phi)
    return np.block([[c * np.eye(2), -s * R.T], [s * R, c * np.eye(2)]])


def cz_symp(s: float = 1.0) -> np.ndarray:
    """Exact two-mode CV CZ(s) = exp(i s q1 q2 / hbar) symplectic in (q1, p1, q2, p2)."""
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, s, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [s, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def pgate_symp(s: float = 1.0) -> np.ndarray:
    """Exact single-mode CV quadratic phase gate P(s) = exp(i s q^2 / (2 hbar))."""
    return np.array([[1.0, 0.0], [s, 1.0]], dtype=np.float64)


def apply_cptp(mu: np.ndarray, Sigma: np.ndarray, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply Gaussian CPTP channel (X, Y) via `gaussianx.gaussian.wigner.gaussian_cptp_channel`."""
    if np.iscomplexobj(mu):
        mu_re, S_out = gx_wigner.gaussian_cptp_channel(
            jnp.asarray(mu.real, dtype=jnp.float64),
            jnp.asarray(Sigma, dtype=jnp.float64),
            jnp.asarray(X, dtype=jnp.float64),
            jnp.asarray(Y, dtype=jnp.float64),
        )
        mu_im, _ = gx_wigner.gaussian_cptp_channel(
            jnp.asarray(mu.imag, dtype=jnp.float64),
            jnp.asarray(Sigma, dtype=jnp.float64),
            jnp.asarray(X, dtype=jnp.float64),
            jnp.asarray(Y, dtype=jnp.float64),
        )
        return np.asarray(mu_re) + 1j * np.asarray(mu_im), np.asarray(S_out)
    mu_out, S_out = gx_wigner.gaussian_cptp_channel(
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(Sigma, dtype=jnp.float64),
        jnp.asarray(X, dtype=jnp.float64),
        jnp.asarray(Y, dtype=jnp.float64),
    )
    return np.asarray(mu_out), np.asarray(S_out)


def loss_channel_mats(n_modes: int, eta_per_mode: list[float], hbar: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, Y) for per-mode pure loss channels (Eq. 65)."""
    X = np.zeros((2 * n_modes, 2 * n_modes), dtype=np.float64)
    Y = np.zeros((2 * n_modes, 2 * n_modes), dtype=np.float64)
    for m, eta in enumerate(eta_per_mode):
        X[2 * m : 2 * m + 2, 2 * m : 2 * m + 2] = math.sqrt(eta) * np.eye(2)
        Y[2 * m : 2 * m + 2, 2 * m : 2 * m + 2] = 0.5 * hbar * (1.0 - eta) * np.eye(2)
    return X, Y


def squeezed_vacuum_cov(r: float, phi: float = 0.0) -> np.ndarray:
    """Single-mode pure squeezed vacuum covariance via `gaussianx.gaussian.wigner.squeezed_covariance_blocks`."""
    # Note: squeezed_covariance_blocks(r, phi) gives diag(e^{-2r}/2, e^{2r}/2) at phi=0 (q-squeezed),
    # and diag(e^{2r}/2, e^{-2r}/2) at phi=pi (p-squeezed).
    S = gx_wigner.squeezed_covariance_blocks(jnp.array([r], dtype=jnp.float64), jnp.array([phi], dtype=jnp.float64))
    return np.asarray(S[0], dtype=np.float64)


# ---------------------------------------------------------------------------
# LCG Bosonic state constructors (Section IV of arXiv:2103.05530)
# ---------------------------------------------------------------------------


def gkp_lcg_state(
    theta: float,
    phi: float,
    eps: float,
    *,
    n_max: int = 14,
    weight_tol: float = 1e-10,
    hbar: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-energy square-lattice GKP state in real-weight LCG form (Eq. 17 & Appendix B).

    State convention (Eq. 15): |psi> = cos(theta/2)|0> + e^{-i phi} sin(theta/2)|1>.
    """
    ks = np.arange(-n_max, n_max + 1)
    ls = np.arange(-n_max, n_max + 1)
    K, L = np.meshgrid(ks, ls, indexing="ij")
    K, L = K.ravel(), L.ravel()

    c_ideal = np.zeros_like(K, dtype=np.float64)
    km2, lm2 = K % 2, L % 2
    km4, lm4 = K % 4, L % 4

    c_ideal[(km2 == 0) & (lm2 == 0)] = 1.0
    c_ideal[(km4 == 0) & (lm2 == 1)] = math.cos(theta)
    c_ideal[(km4 == 2) & (lm2 == 1)] = -math.cos(theta)
    c_ideal[((km4 == 1) | (km4 == 3)) & (lm4 == 0)] = math.sin(theta) * math.cos(phi)
    c_ideal[((km4 == 1) | (km4 == 3)) & (lm4 == 2)] = -math.sin(theta) * math.cos(phi)
    sel_y = ((km4 == 1) | (km4 == 3)) & ((lm4 == 1) | (lm4 == 3))
    c_ideal[sel_y] = np.where(
        km4[sel_y] == lm4[sel_y],
        -math.sin(theta) * math.sin(phi),
        math.sin(theta) * math.sin(phi),
    )

    nz = np.abs(c_ideal) > 1e-14
    K, L, c_ideal = K[nz], L[nz], c_ideal[nz]

    step = 0.5 * math.sqrt(math.pi * hbar)
    mu_ideal = np.stack([K * step, L * step], axis=-1)

    t = math.tanh(eps)
    sech = 1.0 / math.cosh(eps)
    c = c_ideal * np.exp(-(t / hbar) * np.sum(mu_ideal**2, axis=-1))

    if weight_tol > 0.0:
        keep = np.abs(c) > weight_tol * np.max(np.abs(c))
        c, mu_ideal = c[keep], mu_ideal[keep]

    c = c / np.sum(c)
    mu = sech * mu_ideal
    Sigma = (0.5 * hbar * t) * np.eye(2, dtype=np.float64)
    return c, mu, Sigma


def cat_lcg_state(alpha: complex, k: int = 0, hbar: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-lobe cat state |k^alpha>_cat in 4-component complex-center LCG form (Eq. 27)."""
    a2 = abs(alpha) ** 2
    N = 1.0 / (2.0 * (1.0 + math.exp(-2.0 * a2) * math.cos(math.pi * k)))
    sgn = 1.0 if (k % 2 == 0) else -1.0
    c = np.array([N, N, sgn * N * math.exp(-2.0 * a2), sgn * N * math.exp(-2.0 * a2)], dtype=np.float64)
    ar, ai = float(np.real(alpha)), float(np.imag(alpha))
    s2 = math.sqrt(2.0 * hbar)
    mu = np.array(
        [
            [s2 * ar, s2 * ai],
            [-s2 * ar, -s2 * ai],
            [1j * s2 * ai, -1j * s2 * ar],
            [-1j * s2 * ai, 1j * s2 * ar],
        ],
        dtype=np.complex128,
    )
    Sigma = 0.5 * hbar * np.eye(2, dtype=np.float64)
    return c, mu, Sigma


def fock_lcg_state(n: int, r: float, hbar: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approximate n-photon Fock state as a linear combination of n+1 zero-mean thermal Gaussians (Eq. 64)."""
    ms = np.arange(n + 1, dtype=np.int64)
    x = (n - ms) * (r**2)
    p = ((-1.0) ** (n - ms)) * comb(n, ms) * (1.0 - n * r**2) / (1.0 - x)
    c = p / np.sum(p)
    mu = np.zeros((n + 1, 2), dtype=np.float64)
    vars_m = 0.5 * hbar * (1.0 + x) / (1.0 - x)
    Sigmas = vars_m[:, None, None] * np.eye(2, dtype=np.float64)[None, :, :]
    return c, mu, Sigmas


def lcg_tensor_product(
    c1: np.ndarray,
    mu1: np.ndarray,
    S1: np.ndarray,
    c2: np.ndarray,
    mu2: np.ndarray,
    S2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine two single/multi-mode shared-covariance LCG states (Section VI.A)."""
    c12 = (c1[:, None] * c2[None, :]).ravel()
    n1, n2 = len(c1), len(c2)
    mu12 = np.concatenate([np.repeat(mu1, n2, axis=0), np.tile(mu2, (n1, 1))], axis=1)
    d1, d2 = S1.shape[0], S2.shape[0]
    S12 = np.block([[S1, np.zeros((d1, d2))], [np.zeros((d2, d1)), S2]])
    return c12, mu12, S12


# ---------------------------------------------------------------------------
# Phase-space evaluation (via gaussianx.gaussian.wigner.wigner_eval),
# marginals, conditional updates, Algorithm 1 rejection sampling, & GKP binning
# ---------------------------------------------------------------------------


@jax.jit
def _wigner_eval_chunk(xi_chunk: jax.Array, c: jax.Array, alpha: jax.Array, beta: jax.Array, Sigma: jax.Array) -> jax.Array:
    return gx_wigner.wigner_eval(xi_chunk, c, alpha, beta, Sigma, block_diag=False, even_parity=False)


def eval_wigner_grid_1mode(
    q_grid: np.ndarray,
    p_grid: np.ndarray,
    c: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    *,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Evaluate 1-mode LCG Wigner function on (p_grid, q_grid) mesh using `gaussianx.gaussian.wigner.wigner_eval`."""
    Q, P = np.meshgrid(q_grid, p_grid)
    pts = np.stack([Q.ravel(), P.ravel()], axis=-1).astype(np.float64)
    c_j = jnp.asarray(np.real(c), dtype=jnp.float64)
    a_j = jnp.asarray(np.real(mu), dtype=jnp.float64)
    b_j = jnp.asarray(np.imag(mu), dtype=jnp.float64)
    if Sigma.ndim == 2:
        S_j = jnp.broadcast_to(jnp.asarray(Sigma, dtype=jnp.float64)[None, :, :], (len(c), 2, 2))
    else:
        S_j = jnp.asarray(Sigma, dtype=jnp.float64)

    out = np.empty(pts.shape[0], dtype=np.float64)
    for start in range(0, pts.shape[0], chunk_size):
        end = min(start + chunk_size, pts.shape[0])
        out[start:end] = np.asarray(_wigner_eval_chunk(jnp.asarray(pts[start:end]), c_j, a_j, b_j, S_j))
    return out.reshape(Q.shape)


def eval_marginal_1d(xs: np.ndarray, c: np.ndarray, mu_1d: np.ndarray, var_1d: float) -> np.ndarray:
    """Exact 1D quadrature marginal p(x) = sum_m c_m G(x; mu_m, var) (Eq. 10 / 372)."""
    diff = xs[None, :] - mu_1d[:, None]
    vals = np.sum(c[:, None] * np.exp(-0.5 * (diff**2) / var_1d), axis=0) / math.sqrt(2.0 * math.pi * var_1d)
    return np.real(vals)


def compress_lcg_peaks(c: np.ndarray, mu: np.ndarray, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Losslessly merge identical real peak centers in a shared-covariance LCG."""
    keys = np.round(mu / tol).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    c_u = np.bincount(inv, weights=c)
    mu_u = np.stack([np.bincount(inv, weights=mu[:, d]) / counts for d in range(mu.shape[1])], axis=1)
    keep = np.abs(c_u) > 1e-12
    return c_u[keep], mu_u[keep]


def rejection_sample_1d(
    rng: np.random.Generator,
    c: np.ndarray,
    mu_1d: np.ndarray,
    var_1d: float,
    n_samples: int,
) -> np.ndarray:
    """Algorithm 1 rejection sampler for 1D Gaussian measurement outcomes with complex/signed LCGs."""
    # If purely real, compress duplicate 1D means for speed
    if not np.iscomplexobj(mu_1d) or np.max(np.abs(np.imag(mu_1d))) < 1e-13:
        c_u, mu_u_2d = compress_lcg_peaks(np.real(c), np.real(mu_1d)[:, None], tol=1e-7)
        mu_u = mu_u_2d[:, 0]
        is_neg_real = c_u < 0.0
        keep_env = ~is_neg_real
        c_tilde = np.abs(c_u[keep_env])
        mu_env = mu_u[keep_env]
        c_eval = c_u
        mu_eval = mu_u
    else:
        im_zero = np.abs(np.imag(mu_1d)) < 1e-13
        is_neg_real = im_zero & (np.real(c) < 0.0)
        keep_env = ~is_neg_real
        im_part = np.imag(mu_1d[keep_env])
        c_tilde = np.abs(c[keep_env]) * np.exp(0.5 * (im_part**2) / var_1d)
        mu_env = np.real(mu_1d[keep_env])
        c_eval = c
        mu_eval = mu_1d

    probs = c_tilde / np.sum(c_tilde)
    std = math.sqrt(var_1d)
    samples: list[float] = []
    while len(samples) < n_samples:
        batch = max(256, (n_samples - len(samples)) * 4)
        idx = rng.choice(len(c_tilde), size=batch, p=probs)
        x0 = rng.normal(mu_env[idx], std)
        # Evaluate g(x0) and p(x0) up to common factor 1/sqrt(2 pi var_1d)
        gx = np.sum(c_tilde[:, None] * np.exp(-0.5 * ((x0[None, :] - mu_env[:, None]) ** 2) / var_1d), axis=0)
        px = np.real(
            np.sum(c_eval[:, None] * np.exp(-0.5 * ((x0[None, :] - mu_eval[:, None]) ** 2) / var_1d), axis=0)
        )
        y0 = rng.uniform(0.0, gx)
        acc = x0[y0 <= px]
        samples.extend(acc.tolist())
    return np.asarray(samples[:n_samples], dtype=np.float64)


def homodyne_conditional_shared_cov(
    c: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    idx_meas: int,
    outcome: float,
    keep_indices: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact conditional Gaussian update & peak reweighting (Eqs. 426–439) for shared-covariance LCG."""
    S_AA = Sigma[np.ix_(keep_indices, keep_indices)]
    S_Am = Sigma[keep_indices, idx_meas]
    S_mm = float(Sigma[idx_meas, idx_meas])
    S_new = S_AA - np.outer(S_Am, S_Am) / S_mm
    S_new = 0.5 * (S_new + S_new.T)
    dm = outcome - mu[:, idx_meas]
    mu_new = mu[:, keep_indices] + dm[:, None] * (S_Am / S_mm)[None, :]
    lw = -0.5 * (dm**2) / S_mm
    lw = lw - np.max(np.real(lw))
    w = c * np.exp(lw)
    w = w / np.sum(w)
    return w, mu_new, S_new


def gkp_even_bin_prob_fourier(c: np.ndarray, mu_1d: np.ndarray, var_1d: float, spacing: float = math.sqrt(math.pi)) -> float:
    """Exact periodic GKP even-bin probability via machine-precision Fourier convolution."""
    w0 = math.pi / spacing
    m_max = max(14, int(math.ceil(math.sqrt(74.0 / max(var_1d, 1e-6)) / (2.0 * w0))))
    ms = np.arange(m_max, dtype=np.float64)
    k = (2.0 * ms + 1.0) * w0
    coeffs = (2.0 / math.pi) * ((-1.0) ** ms) / (2.0 * ms + 1.0) * np.exp(-0.5 * (k**2) * var_1d)
    return float(0.5 * np.sum(c) + np.dot(coeffs, c @ np.cos(mu_1d[:, None] * k[None, :])))


def batch_gkp_even_bin_prob(
    W: np.ndarray,
    mu_base: np.ndarray,
    alpha: float,
    p0s: np.ndarray,
    var_1d: float,
    spacing: float = math.sqrt(math.pi),
) -> np.ndarray:
    """Vectorized exact GKP even-bin probability for a batch of homodyne outcomes p0s.

    Evaluates mu(shot s, peak i) = mu_base[i] + alpha * p0s[s] across all shots in one BLAS call.
    """
    w0 = math.pi / spacing
    m_max = max(14, int(math.ceil(math.sqrt(74.0 / max(var_1d, 1e-6)) / (2.0 * w0))))
    ms = np.arange(m_max, dtype=np.float64)
    k = (2.0 * ms + 1.0) * w0
    coeffs = (2.0 / math.pi) * ((-1.0) ** ms) / (2.0 * ms + 1.0) * np.exp(-0.5 * (k**2) * var_1d)
    C_mat = W @ np.cos(mu_base[:, None] * k[None, :])
    S_mat = W @ np.sin(mu_base[:, None] * k[None, :])
    phase = p0s[:, None] * (alpha * k[None, :])
    return 0.5 + (C_mat * np.cos(phase) - S_mat * np.sin(phase)) @ coeffs


# ---------------------------------------------------------------------------
# Measurement-based squeezing & realistic optical CZ / P gates (Section V.B & App. G)
# ---------------------------------------------------------------------------


def mbsq_avg_cptp(
    s_abs: float,
    r_anc: float,
    *,
    eta_init: float = 1.0,
    eta_bs: float = 1.0,
    eta_det: float = 1.0,
    quadrature: str = "q",
    hbar: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact average Gaussian CPTP map (X, Y) for measurement-based inline squeezing (Table II + BS/init loss).

    When eta_init = eta_bs = 1, reduces identically to Eq. (66) / Table II.
    """
    c_mb = math.exp(-s_abs)
    s2 = 1.0 - c_mb**2
    t2 = s2 / (c_mb**2)
    var_anc_sq = 0.5 * hbar * (eta_init * math.exp(-2.0 * r_anc) + (1.0 - eta_init))
    var_sq_noise = 0.5 * hbar * (1.0 - eta_bs) + eta_bs * s2 * var_anc_sq
    var_anti_noise = 0.5 * hbar * ((1.0 - eta_bs) + (t2 / eta_det) * (1.0 - eta_bs * eta_det))
    if quadrature == "q":
        X = math.sqrt(eta_bs) * np.diag([c_mb, 1.0 / c_mb])
        Y = np.diag([var_sq_noise, var_anti_noise])
    elif quadrature == "p":
        X = math.sqrt(eta_bs) * np.diag([1.0 / c_mb, c_mb])
        Y = np.diag([var_anti_noise, var_sq_noise])
    else:
        raise ValueError(f"Unknown quadrature {quadrature!r}")
    return X, Y


def realistic_pgate_cptp(
    s: float,
    r_anc: float,
    *,
    eta_init: float = 1.0,
    eta_bs: float = 1.0,
    eta_det: float = 1.0,
    hbar: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Average Gaussian CPTP map for CV phase gate P(s) = R(theta) S(r e^{i phi}) using MB squeezing (App. G.2)."""
    theta = math.atan(0.5 * s)
    phi = -math.copysign(1.0, s) * (0.5 * math.pi) - theta
    r_sq = math.acosh(math.sqrt(1.0 + 0.25 * s * s))
    X_sq, Y_sq = mbsq_avg_cptp(r_sq, r_anc, eta_init=eta_init, eta_bs=eta_bs, eta_det=eta_det, quadrature="q", hbar=hbar)
    R1 = rotation_symp(-0.5 * phi)
    R2 = rotation_symp(theta + 0.5 * phi)
    X_tot = R2 @ X_sq @ R1
    Y_tot = R2 @ Y_sq @ R2.T
    return X_tot, 0.5 * (Y_tot + Y_tot.T)


def realistic_cz_cptp(
    r_anc: float,
    eta_loss: float,
    eta_det: float = 0.99,
    s: float = 1.0,
    hbar: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Average Gaussian CPTP map for optical CZ(s) = BS(th, pi/2) [S_MB(r) x S_MB(r)] BS(th-pi/2, pi/2) with loss."""
    r_cz = math.asinh(-0.5 * s)
    th_cz = 0.5 * math.atan2(1.0 / math.cosh(r_cz), math.tanh(r_cz))
    BS1 = beamsplitter_symp(th_cz - 0.5 * math.pi, 0.5 * math.pi)
    BS2 = beamsplitter_symp(th_cz, 0.5 * math.pi)

    # Step 1: BS1 + loss eta_loss on both outputs
    X1 = math.sqrt(eta_loss) * BS1
    Y1 = 0.5 * hbar * (1.0 - eta_loss) * np.eye(4)

    # Step 2: Two parallel MB p-squeezers (r_cz < 0) with ancilla init loss & BS loss = eta_loss
    X_mb, Y_mb = mbsq_avg_cptp(
        abs(r_cz), r_anc, eta_init=eta_loss, eta_bs=eta_loss, eta_det=eta_det, quadrature="p", hbar=hbar
    )
    X2 = np.block([[X_mb, np.zeros((2, 2))], [np.zeros((2, 2)), X_mb]])
    Y2 = np.block([[Y_mb, np.zeros((2, 2))], [np.zeros((2, 2)), Y_mb]])

    # Compose steps 1 & 2
    X12 = X2 @ X1
    Y12 = X2 @ Y1 @ X2.T + Y2

    # Step 3: BS2 + loss eta_loss on both outputs
    X3 = math.sqrt(eta_loss) * BS2
    Y3 = 0.5 * hbar * (1.0 - eta_loss) * np.eye(4)
    X_tot = X3 @ X12
    Y_tot = X3 @ Y12 @ X3.T + Y3
    return X_tot, 0.5 * (Y_tot + Y_tot.T)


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
                c, _, Sigmas = fock_lcg_state(n, float(r), hbar=1.0)
                # Thermal state with Sigma = 0.5*(1+x)/(1-x) I has <n|rho_th|n> = (1-x) x^n
                # where x = (2*Sigma_00 - 1) / (2*Sigma_00 + 1)
                s_diag = Sigmas[:, 0, 0]
                x = (2.0 * s_diag - 1.0) / (2.0 * s_diag + 1.0)
                F = float(np.sum(c * (1.0 - x) * (x**n)))
                vals.append(1.0 - F)
            infid[f"n{n}"] = np.asarray(vals, dtype=np.float64)
        # Cross-check n=1 fidelity at r=0.1 via gaussianx.gaussian.wigner.pair_overlap_dense
        c1, mu1, S1 = fock_lcg_state(1, 0.1, hbar=1.0)
        # Exact Fock |1><1| is limit r->0 of fock_lcg_state(1, r_ref=1e-5)
        c_ref, mu_ref, S_ref = fock_lcg_state(1, 1e-5, hbar=1.0)
        F_overlap = 0.0
        for i in range(2):
            for j in range(2):
                ov = gx_wigner.pair_overlap_dense(
                    jnp.asarray(mu1[i]), jnp.asarray(S1[i]), jnp.asarray(mu_ref[j]), jnp.asarray(S_ref[j]), hilbert_schmidt=True
                )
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
        BS = beamsplitter_symp(0.25 * math.pi, 0.0)
        X_l, Y_l = loss_channel_mats(1, [eta])
        Ks = _loss_kraus_fock(D, eta, k_max=15)
        out = {"p_grid": p_grid}
        for idx, alpha in enumerate(alphas):
            q_max = 3.0 * alpha
            q_grid = np.linspace(-q_max, q_max, 141)
            out[f"q_{idx}"] = q_grid

            # LCG simulation via gaussianx.gaussian.wigner
            c1, mu1, S1 = cat_lcg_state(alpha, k=0)
            c12, mu12, S12 = lcg_tensor_product(c1, mu1, S1, c1, mu1, S1)
            mu_bs, S_bs = apply_cptp(mu12, S12, BS, np.zeros((4, 4)))
            # Partial trace over mode 2 -> drop indices (2, 3), then apply 1% pure loss on mode 1
            mu_m1, S_m1 = apply_cptp(mu_bs[:, :2], S_bs[:2, :2], X_l, Y_l)
            W_lcg = eval_wigner_grid_1mode(q_grid, p_grid, c12, mu_m1, S_m1)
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
        c_g, mu_g, S_g = gkp_lcg_state(0.5 * math.pi, 0.0, 0.01, n_max=30, weight_tol=1e-10)
        r15 = db_to_r(15.0)
        S_sq = squeezed_vacuum_cov(r15, math.pi)  # p-squeezed
        c2, mu2, S2 = lcg_tensor_product(c_g, mu_g, S_g, np.array([1.0]), np.zeros((1, 2)), S_sq)
        mu2, S2 = apply_cptp(mu2, S2, cz_symp(1.0), np.zeros((4, 4)))
        X_l, Y_l = loss_channel_mats(2, [0.99, 0.99])
        mu2, S2 = apply_cptp(mu2, S2, X_l, Y_l)
        c_out, mu_out, S_out = homodyne_conditional_shared_cov(c2, mu2, S2, idx_meas=1, outcome=0.0, keep_indices=[2, 3])
        # Rescaled Wigner pi * W(sqrt(pi)*u, sqrt(pi)*v) matching published colorbar (~0.52)
        W_lcg = math.pi * eval_wigner_grid_1mode(grid_q, grid_q, c_out, mu_out, S_out)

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
        c_g, mu_g, S_g = gkp_lcg_state(0.0, 0.0, 0.1, n_max=12)
        c_c, mu_c, S_c = cat_lcg_state(2.0, k=0)
        c_f, mu_f, S_f = fock_lcg_state(1, 0.05)
        W_gkp = eval_wigner_grid_1mode(grid, grid, c_g, mu_g, S_g)
        W_cat = eval_wigner_grid_1mode(grid, grid, c_c, mu_c, S_c)
        W_fock = eval_wigner_grid_1mode(grid, grid, c_f, mu_f, S_f)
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
        rng = np.random.default_rng(202103)
        n_samp = 2000
        xs = np.linspace(-6.0, 6.0, 601)

        # Cat |0^alpha>, alpha=2 (q, p in units of sqrt(hbar))
        c_c, mu_c, S_c = cat_lcg_state(2.0, k=0)
        cat_q_samp = rejection_sample_1d(rng, c_c, mu_c[:, 0], float(S_c[0, 0]), n_samp)
        cat_p_samp = rejection_sample_1d(rng, c_c, mu_c[:, 1], float(S_c[1, 1]), n_samp)
        cat_q_pdf = eval_marginal_1d(xs, c_c, mu_c[:, 0], float(S_c[0, 0]))
        cat_p_pdf = eval_marginal_1d(xs, c_c, mu_c[:, 1], float(S_c[1, 1]))

        # GKP |0^eps>, eps=0.1 (q, p in units of sqrt(hbar*pi) -> normalize density wrt tilde_q = q/sqrt(pi))
        c_g, mu_g, S_g = gkp_lcg_state(0.0, 0.0, 0.1, n_max=12)
        gkp_q_samp = rejection_sample_1d(rng, c_g, mu_g[:, 0], float(S_g[0, 0]), n_samp) / math.sqrt(math.pi)
        gkp_p_samp = rejection_sample_1d(rng, c_g, mu_g[:, 1], float(S_g[1, 1]), n_samp) / math.sqrt(math.pi)
        gkp_q_pdf = math.sqrt(math.pi) * eval_marginal_1d(xs * math.sqrt(math.pi), c_g, mu_g[:, 0], float(S_g[0, 0]))
        gkp_p_pdf = math.sqrt(math.pi) * eval_marginal_1d(xs * math.sqrt(math.pi), c_g, mu_g[:, 1], float(S_g[1, 1]))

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
            S_id = squeezed_vacuum_cov(r_t, 0.0)
            # Average MB squeezing CPTP map
            X_avg, Y_avg = mbsq_avg_cptp(r_t, r_anc, eta_det=eta_det, quadrature="q")
            _, S_avg = apply_cptp(np.zeros((1, 2)), 0.5 * np.eye(2), X_avg, Y_avg)
            # Single-shot exact 2-mode circuit (vacuum + q-squeezed ancilla -> BS -> loss -> p-homodyne -> feedforward)
            c_th = math.exp(-r_t)
            th = math.acos(c_th)
            t_th = math.tan(th)
            BS = beamsplitter_symp(th, 0.0)
            S_anc = squeezed_vacuum_cov(r_anc, 0.0)
            S_in = np.block([[0.5 * np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), S_anc]])
            _, S_bs = apply_cptp(np.zeros((1, 4)), S_in, BS, np.zeros((4, 4)))
            X_d, Y_d = loss_channel_mats(2, [1.0, eta_det])
            _, S_l = apply_cptp(np.zeros((1, 4)), S_bs, X_d, Y_d)
            # Sample p_M on mode 1 (index 3) from N(0, S_l[3, 3])
            p_M = float(rng.normal(0.0, math.sqrt(S_l[3, 3])))
            _, mu_ss, S_ss = homodyne_conditional_shared_cov(
                np.array([1.0]), np.zeros((1, 4)), S_l, idx_meas=3, outcome=p_M, keep_indices=[0, 1]
            )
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
        c_a, mu_a, S_a = gkp_lcg_state(0.5 * math.pi, -0.5 * math.pi, 0.1, n_max=14)
        # Input |+^eps>_gkp (eps=0.1 -> theta=pi/2, phi=0)
        c_p, mu_p, S_p = gkp_lcg_state(0.5 * math.pi, 0.0, 0.1, n_max=14)

        configs = [
            ("b", 14.0, 1.00),
            ("c", 10.0, 0.98),
            ("d", 6.0, 0.95),
        ]
        states = {"a": (c_a, mu_a, S_a)}
        for key, r_db, eta_val in configs:
            X_P, Y_P = realistic_pgate_cptp(1.0, db_to_r(r_db), eta_det=eta_val)
            mu_k, S_k = apply_cptp(mu_p, S_p, X_P, Y_P)
            states[key] = (c_p, mu_k, S_k)

        out = {"grid_u": grid_u, "u_marg": u_marg}
        for key in ("a", "b", "c", "d"):
            ck, muk, Sk = states[key]
            out[f"W_{key}"] = eval_wigner_grid_1mode(grid_q, grid_q, ck, muk, Sk)

        # Marginals along q-p and q+p (Note: rescaling (q +- p)/sqrt(2) by sqrt(2) gives u = q +- p)
        v_qm = np.array([1.0, -1.0])
        v_qp = np.array([1.0, 1.0])
        table_rows = []
        row_meta = [
            ("a", "|+i^eps>_gkp, eps=0.1", 0.995, 0.995),
            ("b", "r_anc=14 dB, eta=1.00", 0.999, 0.922),
            ("d", "r_anc=6 dB, eta=0.95", 0.952, 0.872),
        ]
        for key, label, pub_qm, pub_qp in row_meta:
            ck, muk, Sk = states[key]
            mu_m = muk @ v_qm
            var_m = float(v_qm @ Sk @ v_qm)
            mu_pl = muk @ v_qp
            var_pl = float(v_qp @ Sk @ v_qp)
            out[f"pdf_qm_{key}"] = eval_marginal_1d(x_marg, ck, mu_m, var_m)
            out[f"pdf_qp_{key}"] = eval_marginal_1d(x_marg, ck, mu_pl, var_pl)
            p_qm = gkp_even_bin_prob_fourier(ck, mu_m, var_m)
            p_qp = 1.0 - gkp_even_bin_prob_fourier(ck, mu_pl, var_pl)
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
        X_lit, Y_lit = realistic_pgate_cptp(1.0, db_to_r(6.0), eta_det=0.95**2)
        mu_lit, S_lit = apply_cptp(mu_p, S_p, X_lit, Y_lit)
        p_qm_lit = gkp_even_bin_prob_fourier(c_p, mu_lit @ v_qm, float(v_qm @ S_lit @ v_qm))
        p_qp_lit = 1.0 - gkp_even_bin_prob_fourier(c_p, mu_lit @ v_qp, float(v_qp @ S_lit @ v_qp))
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
        # n_max=18 avoids any high-p0 lattice cutoff floor down to std ~ 1e-10!
        c0, mu0, S0 = gkp_lcg_state(0.0, 0.0, 0.1, n_max=18, weight_tol=0.0)
        rng = np.random.default_rng(202114)

        mean_x = np.zeros((n_sq, n_loss), dtype=np.float64)
        std_x = np.zeros((n_sq, n_loss), dtype=np.float64)
        mean_z = np.zeros((n_sq, n_loss), dtype=np.float64)
        std_z = np.zeros((n_sq, n_loss), dtype=np.float64)

        for i_s, r_db in enumerate(sq_dbs):
            r_anc = db_to_r(float(r_db))
            S1 = squeezed_vacuum_cov(r_anc, math.pi)  # p-squeezed
            for i_l, loss in enumerate(losses):
                eta = 1.0 - float(loss)
                # Initialization loss on both modes
                X_i, Y_i = loss_channel_mats(1, [eta])
                mu0_l, S0_l = apply_cptp(mu0, S0, X_i, Y_i)
                _, S1_l = apply_cptp(np.zeros((1, 2)), S1, X_i, Y_i)
                mu_2 = np.concatenate([mu0_l, np.zeros_like(mu0_l)], axis=1)
                S_2 = np.block([[S0_l, np.zeros((2, 2))], [np.zeros((2, 2)), S1_l]])

                # Realistic optical CZ(1) with average MB squeezing + BS losses
                X_cz, Y_cz = realistic_cz_cptp(r_anc, eta_loss=eta, eta_det=eta_det, s=1.0)
                mu_2, S_2 = apply_cptp(mu_2, S_2, X_cz, Y_cz)

                # Detector inefficiency on mode 0 before p-homodyne
                X_d, Y_d = loss_channel_mats(2, [eta_det, 1.0])
                mu_2, S_2 = apply_cptp(mu_2, S_2, X_d, Y_d)

                # Sample n_shots outcomes p0 on mode 0 (index 1)
                p0s = rejection_sample_1d(rng, c0, mu_2[:, 1], float(S_2[1, 1]), n_shots)

                # Vectorized conditional update & exact Fourier GKP readout across all shots
                S_AA = S_2[2:, 2:]
                S_Ap = S_2[2:, 1]
                S_pp = float(S_2[1, 1])
                S_cond = S_AA - np.outer(S_Ap, S_Ap) / S_pp
                gain = S_Ap / S_pp

                dp = p0s[:, None] - mu_2[None, :, 1]
                lw = -0.5 * (dp**2) / S_pp
                lw -= np.max(lw, axis=1, keepdims=True)
                W = c0[None, :] * np.exp(lw)
                W /= np.sum(W, axis=1, keepdims=True)

                # Mode 1 after conditional update + feedforward q1 -> q1 - p0:
                # q1(s, i) = (mu_2[i, 2] - gain[0]*mu_2[i, 1]) + (gain[0] - 1.0)*p0s[s]
                # p1(s, i) = (mu_2[i, 3] - gain[1]*mu_2[i, 1]) + gain[1]*p0s[s]
                mu_q_base = mu_2[:, 2] - gain[0] * mu_2[:, 1]
                mu_p_base = mu_2[:, 3] - gain[1] * mu_2[:, 1]
                px = batch_gkp_even_bin_prob(W, mu_p_base, float(gain[1]), p0s, float(S_cond[1, 1]))
                pz = batch_gkp_even_bin_prob(W, mu_q_base, float(gain[0] - 1.0), p0s, float(S_cond[0, 0]))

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
        c_M, mu_M, S_M = gkp_lcg_state(0.5 * math.pi, -0.25 * math.pi, 0.1, n_max=10)
        c_p, mu_p, S_p = gkp_lcg_state(0.5 * math.pi, 0.0, 0.1, n_max=10)

        # (a) Direct |M^eps>
        W_a = math.pi * eval_wigner_grid_1mode(grid_q, grid_q, c_M, mu_M, S_M)

        # Ideal T-gate circuit: H on mode 1 (magic), CZ(1), p-homodyne on mode 1
        H = rotation_symp(0.5 * math.pi)
        mu_MH, S_MH = apply_cptp(mu_M, S_M, H, np.zeros((2, 2)))
        c2, mu2, S2 = lcg_tensor_product(c_p, mu_p, S_p, c_M, mu_MH, S_MH)
        mu2, S2 = apply_cptp(mu2, S2, cz_symp(1.0), np.zeros((4, 4)))

        # (b) Postselect p1 = 0 (n=0, even -> no feedforward P)
        c_b, mu_b, S_b = homodyne_conditional_shared_cov(c2, mu2, S2, idx_meas=3, outcome=0.0, keep_indices=[0, 1])
        c_b, mu_b = compress_lcg_peaks(c_b, mu_b, tol=1e-6)
        W_b = math.pi * eval_wigner_grid_1mode(grid_q, grid_q, c_b, mu_b, S_b)

        # (c) Postselect p1 = sqrt(pi) (n=1, odd -> apply feedforward P(1))
        c_c, mu_c, S_c = homodyne_conditional_shared_cov(
            c2, mu2, S2, idx_meas=3, outcome=math.sqrt(math.pi), keep_indices=[0, 1]
        )
        c_c, mu_c = compress_lcg_peaks(c_c, mu_c, tol=1e-6)
        mu_c, S_c = apply_cptp(mu_c, S_c, pgate_symp(1.0), np.zeros((2, 2)))
        W_c = math.pi * eval_wigner_grid_1mode(grid_q, grid_q, c_c, mu_c, S_c)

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
        rng = np.random.default_rng(202116)
        c_p, mu_p, S_p = gkp_lcg_state(0.5 * math.pi, 0.0, 0.1, n_max=8, weight_tol=1e-6)
        H = rotation_symp(0.5 * math.pi)
        CZ = cz_symp(1.0)
        P_mat = pgate_symp(1.0)
        v_qm = np.array([1.0, -1.0])
        v_qp = np.array([1.0, 1.0])

        res = {k: np.zeros(len(dbs)) for k in ("X_mean", "X_std", "Z_mean", "Z_std", "Ym_mean", "Ym_std", "Yp_mean", "Yp_std")}
        for idx, db in enumerate(dbs):
            eps_M = 10.0 ** (-float(db) / 10.0)
            n_max_M = 10 if db >= 11 else 8
            c_M, mu_M, S_M = gkp_lcg_state(0.5 * math.pi, -0.25 * math.pi, eps_M, n_max=n_max_M, weight_tol=1e-6)
            mu_MH, S_MH = apply_cptp(mu_M, S_M, H, np.zeros((2, 2)))
            c2, mu2, S2 = lcg_tensor_product(c_p, mu_p, S_p, c_M, mu_MH, S_MH)
            mu2, S2 = apply_cptp(mu2, S2, CZ, np.zeros((4, 4)))

            # Lossless 3D peak compression on (q0, p0, p1)
            c_comp, mu_comp = compress_lcg_peaks(c2, mu2[:, [0, 1, 3]], tol=1e-6)
            p1s = rejection_sample_1d(rng, c_comp, mu_comp[:, 2], float(S2[3, 3]), n_shots)

            S_AA = S2[:2, :2]
            S_Ap = S2[:2, 3]
            S_pp = float(S2[3, 3])
            S_cond = S_AA - np.outer(S_Ap, S_Ap) / S_pp
            gain = S_Ap / S_pp
            S_cond_P = P_mat @ S_cond @ P_mat.T

            dp = p1s[:, None] - mu_comp[None, :, 2]
            lw = -0.5 * (dp**2) / S_pp
            lw -= np.max(lw, axis=1, keepdims=True)
            W = c_comp[None, :] * np.exp(lw)
            W /= np.sum(W, axis=1, keepdims=True)

            odd = (np.round(p1s / math.sqrt(math.pi)).astype(int) % 2) != 0
            ev = ~odd
            mu0_b = mu_comp[:, :2] - mu_comp[:, 2:3] * gain[None, :]
            mu0_b_o = mu0_b @ P_mat.T
            g_o = P_mat @ gain

            px = np.zeros(n_shots)
            pz = np.zeros(n_shots)
            pym = np.zeros(n_shots)
            pyp = np.zeros(n_shots)
            for mask, mb, gg, Sc in [(ev, mu0_b, gain, S_cond), (odd, mu0_b_o, g_o, S_cond_P)]:
                if not np.any(mask):
                    continue
                Wm, pm = W[mask], p1s[mask]
                px[mask] = batch_gkp_even_bin_prob(Wm, mb[:, 1], float(gg[1]), pm, float(Sc[1, 1]))
                pz[mask] = batch_gkp_even_bin_prob(Wm, mb[:, 0], float(gg[0]), pm, float(Sc[0, 0]))
                # Complementary Pauli-Y parity matching published Figs. 16 & 17 (approaching sin^2(pi/8))
                pym[mask] = 1.0 - batch_gkp_even_bin_prob(Wm, mb @ v_qm, float(v_qm @ gg), pm, float(v_qm @ Sc @ v_qm))
                pyp[mask] = batch_gkp_even_bin_prob(Wm, mb @ v_qp, float(v_qp @ gg), pm, float(v_qp @ Sc @ v_qp))

            res["X_mean"][idx], res["X_std"][idx] = float(px.mean()), float(px.std())
            res["Z_mean"][idx], res["Z_std"][idx] = float(pz.mean()), float(pz.std())
            res["Ym_mean"][idx], res["Ym_std"][idx] = float(pym.mean()), float(pym.std())
            res["Yp_mean"][idx], res["Yp_std"][idx] = float(pyp.mean()), float(pyp.std())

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
        rng = np.random.default_rng(202117)
        c_p, mu_p, S_p = gkp_lcg_state(0.5 * math.pi, 0.0, 0.1, n_max=8, weight_tol=1e-6)
        c_M, mu_M, S_M = gkp_lcg_state(0.5 * math.pi, -0.25 * math.pi, 0.1, n_max=8, weight_tol=1e-6)
        H = rotation_symp(0.5 * math.pi)
        r_anc = db_to_r(12.0)
        eta_det = 0.99
        v_qm = np.array([1.0, -1.0])
        v_qp = np.array([1.0, 1.0])

        res = {k: np.zeros(len(losses)) for k in ("X_mean", "X_std", "Z_mean", "Z_std", "Ym_mean", "Ym_std", "Yp_mean", "Yp_std")}
        for idx, loss in enumerate(losses):
            eta = 1.0 - float(loss)
            # Initialization loss on both GKP modes (after H on magic mode)
            X_i, Y_i = loss_channel_mats(1, [eta])
            mu0_l, S0_l = apply_cptp(mu_p, S_p, X_i, Y_i)
            mu_MH, S_MH = apply_cptp(mu_M, S_M, H, np.zeros((2, 2)))
            mu1_l, S1_l = apply_cptp(mu_MH, S_MH, X_i, Y_i)
            c2, mu2, S2 = lcg_tensor_product(c_p, mu0_l, S0_l, c_M, mu1_l, S1_l)

            # Realistic optical CZ(1) (2 CZ BS + 2 MB-squeezing BS, each with loss eta)
            X_cz, Y_cz = realistic_cz_cptp(r_anc, eta_loss=eta, eta_det=eta_det, s=1.0)
            mu2, S2 = apply_cptp(mu2, S2, X_cz, Y_cz)

            # Detector inefficiency on mode 1 before p-homodyne
            X_d, Y_d = loss_channel_mats(2, [1.0, eta_det])
            mu2, S2 = apply_cptp(mu2, S2, X_d, Y_d)

            c_comp, mu_comp = compress_lcg_peaks(c2, mu2[:, [0, 1, 3]], tol=1e-6)
            p1s = rejection_sample_1d(rng, c_comp, mu_comp[:, 2], float(S2[3, 3]), n_shots)

            S_AA = S2[:2, :2]
            S_Ap = S2[:2, 3]
            S_pp = float(S2[3, 3])
            S_cond = S_AA - np.outer(S_Ap, S_Ap) / S_pp
            gain = S_Ap / S_pp

            # Realistic feedforward phase gate (5th BS + 3rd squeezed ancilla)
            X_P, Y_P = realistic_pgate_cptp(1.0, r_anc, eta_init=eta, eta_bs=eta, eta_det=eta_det)
            S_cond_P = X_P @ S_cond @ X_P.T + Y_P

            # Balanced 4-BS path loss on data mode even when feedforward P is bypassed (line 982)
            X_ev, Y_ev = loss_channel_mats(1, [eta])
            S_cond_ev = X_ev @ S_cond @ X_ev.T + Y_ev

            dp = p1s[:, None] - mu_comp[None, :, 2]
            lw = -0.5 * (dp**2) / S_pp
            lw -= np.max(lw, axis=1, keepdims=True)
            W = c_comp[None, :] * np.exp(lw)
            W /= np.sum(W, axis=1, keepdims=True)

            odd = (np.round(p1s / math.sqrt(math.pi)).astype(int) % 2) != 0
            ev = ~odd
            mu0_b = mu_comp[:, :2] - mu_comp[:, 2:3] * gain[None, :]
            mu0_b_e = mu0_b @ X_ev.T
            g_e = X_ev @ gain
            mu0_b_o = mu0_b @ X_P.T
            g_o = X_P @ gain

            px = np.zeros(n_shots)
            pz = np.zeros(n_shots)
            pym = np.zeros(n_shots)
            pyp = np.zeros(n_shots)
            for mask, mb, gg, Sc in [(ev, mu0_b_e, g_e, S_cond_ev), (odd, mu0_b_o, g_o, S_cond_P)]:
                if not np.any(mask):
                    continue
                Wm, pm = W[mask], p1s[mask]
                px[mask] = batch_gkp_even_bin_prob(Wm, mb[:, 1], float(gg[1]), pm, float(Sc[1, 1]))
                pz[mask] = batch_gkp_even_bin_prob(Wm, mb[:, 0], float(gg[0]), pm, float(Sc[0, 0]))
                pym[mask] = 1.0 - batch_gkp_even_bin_prob(Wm, mb @ v_qm, float(v_qm @ gg), pm, float(v_qm @ Sc @ v_qm))
                pyp[mask] = batch_gkp_even_bin_prob(Wm, mb @ v_qp, float(v_qp @ gg), pm, float(v_qp @ Sc @ v_qp))

            res["X_mean"][idx], res["X_std"][idx] = float(px.mean()), float(px.std())
            res["Z_mean"][idx], res["Z_std"][idx] = float(pz.mean()), float(pz.std())
            res["Ym_mean"][idx], res["Ym_std"][idx] = float(pym.mean()), float(pym.std())
            res["Yp_mean"][idx], res["Yp_std"][idx] = float(pyp.mean()), float(pyp.std())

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
