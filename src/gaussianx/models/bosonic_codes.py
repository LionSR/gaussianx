r"""Bosonic quantum error-correction gates and GKP Pauli readouts (`arXiv:2103.05530`).

Implements measurement-based squeezing channels, realistic lossy continuous-variable
phase and $\mathrm{CZ}$ gates, and Monte Carlo homodyne Pauli readouts for
Gottesman–Kitaev–Preskill (GKP) magic-state injection circuits from
J. E. Bourassa et al., *Fast simulation of bosonic qubits via Gaussian functions in
phase space*, PRX Quantum **2**, 040315 (2021)
([arXiv:2103.05530](https://arxiv.org/abs/2103.05530), Sec. V.B, Sec. VI, App. G).

All symplectic matrices and phase-space channels follow the interleaved
$(q_1, p_1, \dots, q_M, p_M)$ Wigner convention of `gaussianx.gaussian.wigner`
($[\hat{q}_j, \hat{p}_k] = i\hbar \delta_{jk}$, vacuum variance $\frac{1}{2}\hbar$).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from ..gaussian import wigner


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
    r"""Average Gaussian CPTP map `(X, Y)` for measurement-based inline squeezing (`2103.05530` Eq. 66, Table II).

    Includes ancilla initialization transmissivity `eta_init`, beam-splitter
    transmissivity `eta_bs`, and homodyne detector efficiency `eta_det`.
    Reduces identically to Table II when `eta_init = eta_bs = 1.0`.

    Parameters
    ----------
    s_abs : float
        Non-negative target squeezing strength $|s|$.
    r_anc : float
        Ancilla squeezing parameter $r_{\mathrm{anc}}$.
    eta_init : float, optional
        Ancilla preparation transmissivity (default `1.0`).
    eta_bs : float, optional
        Beam-splitter transmissivity (default `1.0`).
    eta_det : float, optional
        Homodyne detector efficiency (default `1.0`).
    quadrature : {"q", "p"}, optional
        Squeezed quadrature axis (default `"q"`).
    hbar : float, optional
        Reduced Planck constant $\hbar$ (default `1.0`).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        `(X, Y)` real `(2, 2)` CPTP matrices mapping
        $(\boldsymbol{\mu}, \Sigma) \mapsto (X \boldsymbol{\mu}, X \Sigma X^{\mathsf{T}} + Y)$.
    """
    c_mb = math.exp(-float(s_abs))
    s2 = 1.0 - c_mb * c_mb
    t2 = s2 / (c_mb * c_mb)
    hb = float(hbar)
    ei = float(eta_init)
    eb = float(eta_bs)
    ed = float(eta_det)

    var_anc_sq = 0.5 * hb * (ei * math.exp(-2.0 * float(r_anc)) + (1.0 - ei))
    var_sq_noise = 0.5 * hb * (1.0 - eb) + eb * s2 * var_anc_sq
    var_anti_noise = 0.5 * hb * ((1.0 - eb) + (t2 / ed) * (1.0 - eb * ed))

    if quadrature == "q":
        X = math.sqrt(eb) * np.diag([c_mb, 1.0 / c_mb])
        Y = np.diag([var_sq_noise, var_anti_noise])
    elif quadrature == "p":
        X = math.sqrt(eb) * np.diag([1.0 / c_mb, c_mb])
        Y = np.diag([var_anti_noise, var_sq_noise])
    else:
        raise ValueError(f"Unknown quadrature {quadrature!r}; expected 'q' or 'p'.")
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
    r"""Average Gaussian CPTP map `(X, Y)` for a measurement-based CV phase gate $P(s)$ (`2103.05530` App. G.2).

    Decomposes $P(s) = R(\theta)\, S(r e^{i\phi})$ into passive phase rotations and
    one measurement-based inline $q$-squeezer (`mbsq_avg_cptp`).
    """
    s_f = float(s)
    theta = math.atan(0.5 * s_f)
    phi = -math.copysign(1.0, s_f) * (0.5 * math.pi) - theta
    r_sq = math.acosh(math.sqrt(1.0 + 0.25 * s_f * s_f))
    X_sq, Y_sq = mbsq_avg_cptp(
        r_sq,
        r_anc,
        eta_init=eta_init,
        eta_bs=eta_bs,
        eta_det=eta_det,
        quadrature="q",
        hbar=hbar,
    )
    with jax.enable_x64():
        R1 = np.asarray(wigner.rotation_symplectic(-0.5 * phi), dtype=np.float64)
        R2 = np.asarray(wigner.rotation_symplectic(theta + 0.5 * phi), dtype=np.float64)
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
    r"""Average Gaussian CPTP map `(X, Y)` for an optical $\mathrm{CZ}(s)$ gate with per-element loss (`2103.05530` App. G.1).

    Composes $\mathrm{BS}(\theta_{\mathrm{CZ}}, \pi/2)\, [S_{\mathrm{MB}}(r) \otimes S_{\mathrm{MB}}(r)]\,
    \mathrm{BS}(\theta_{\mathrm{CZ}} - \pi/2, \pi/2)$ with pure loss `eta_loss` on every
    optical element and ancilla preparation, plus homodyne efficiency `eta_det`.
    """
    r_cz = math.asinh(-0.5 * float(s))
    th_cz = 0.5 * math.atan2(1.0 / math.cosh(r_cz), math.tanh(r_cz))
    with jax.enable_x64():
        BS1 = np.asarray(
            wigner.beamsplitter_symplectic(th_cz - 0.5 * math.pi, 0.5 * math.pi),
            dtype=np.float64,
        )
        BS2 = np.asarray(
            wigner.beamsplitter_symplectic(th_cz, 0.5 * math.pi),
            dtype=np.float64,
        )
        X_l, Y_l = (
            np.asarray(mat, dtype=np.float64)
            for mat in wigner.loss_channel(eta_loss, n_modes=2, hbar=hbar)
        )

    X1 = X_l @ BS1
    Y1 = Y_l

    X_mb, Y_mb = mbsq_avg_cptp(
        abs(r_cz),
        r_anc,
        eta_init=eta_loss,
        eta_bs=eta_loss,
        eta_det=eta_det,
        quadrature="p",
        hbar=hbar,
    )
    zero2 = np.zeros((2, 2), dtype=np.float64)
    X2 = np.block([[X_mb, zero2], [zero2, X_mb]])
    Y2 = np.block([[Y_mb, zero2], [zero2, Y_mb]])

    X12 = X2 @ X1
    Y12 = X2 @ Y1 @ X2.T + Y2

    X3 = X_l @ BS2
    Y3 = Y_l
    X_tot = X3 @ X12
    Y_tot = X3 @ Y12 @ X3.T + Y3
    return X_tot, 0.5 * (Y_tot + Y_tot.T)


def gkp_tgate_pauli_readout(
    c_comp: Array | np.ndarray,
    mu_comp: Array | np.ndarray,
    cov2: Array | np.ndarray,
    *,
    key: Array,
    n_shots: int = 500,
    even_cptp: tuple[Array | np.ndarray, Array | np.ndarray] | None = None,
    odd_cptp: tuple[Array | np.ndarray, Array | np.ndarray] | None = None,
) -> dict[str, float]:
    r"""Sample homodyne magic-state injection outcomes and evaluate logical GKP Pauli readouts (`2103.05530` Figs. 16–17).

    Draws `n_shots` exact samples of the ancilla momentum quadrature $p_1$ via
    `wigner.sample_homodyne_1d`, conditions the data mode $(q_0, p_0)$ on each outcome,
    applies the parity-dependent feedforward CPTP channel (`even_cptp` when
    $\mathrm{round}(p_1 / \sqrt{\pi})$ is even, `odd_cptp` when odd), and computes
    logical Pauli bin probabilities via `wigner.batch_gkp_bin_probability`.

    Parameters
    ----------
    c_comp : Array or np.ndarray
        Compressed component weights of shape `(N_G,)`.
    mu_comp : Array or np.ndarray
        Compressed component means of shape `(N_G, 3)` ordered `(q0, p0, p1)`.
    cov2 : Array or np.ndarray
        Shared `(4, 4)` two-mode covariance over `(q0, p0, q1, p1)`.
    key : Array
        JAX PRNG key for `wigner.sample_homodyne_1d`.
    n_shots : int, optional
        Number of homodyne shots to sample (default `500`).
    even_cptp : tuple of two (2, 2) arrays, optional
        Feedforward `(X_even, Y_even)` applied on even ancilla outcomes;
        defaults to the identity channel `(I_2, 0)`.
    odd_cptp : tuple of two (2, 2) arrays, optional
        Feedforward `(X_odd, Y_odd)` applied on odd ancilla outcomes;
        defaults to the ideal phase gate `(phase_gate_symplectic(1.0), 0)`.

    Returns
    -------
    dict[str, float]
        Dictionary with Python float entries ``X_mean``, ``X_std``, ``Z_mean``,
        ``Z_std``, ``Ym_mean``, ``Ym_std``, ``Yp_mean``, and ``Yp_std``.
    """
    ns = int(n_shots)
    if ns < 1:
        raise ValueError(f"n_shots must be >= 1, got {n_shots}.")

    with jax.enable_x64():
        c_a = jnp.asarray(c_comp)
        c_a = c_a.astype(jnp.complex128 if jnp.iscomplexobj(c_a) else jnp.float64)
        mu_a = jnp.asarray(mu_comp)
        mu_a = mu_a.astype(jnp.complex128 if jnp.iscomplexobj(mu_a) else jnp.float64)
        S2 = jnp.asarray(cov2, dtype=jnp.float64)

        S_pp = float(S2[3, 3])
        p1s, n_acc = wigner.sample_homodyne_1d(
            key, c_a, mu_a[:, 2], S_pp, n_samples=ns, return_count=True
        )
        if int(n_acc) < ns:
            raise RuntimeError(
                f"wigner.sample_homodyne_1d exhausted max_rounds after {int(n_acc)}/{ns} accepted shots."
            )

        S_AA = S2[:2, :2]
        S_Ap = S2[:2, 3]
        S_cond = S_AA - jnp.outer(S_Ap, S_Ap) / S_pp
        S_cond = 0.5 * (S_cond + S_cond.T)
        gain = S_Ap / S_pp

        if even_cptp is None:
            X_ev = jnp.eye(2, dtype=jnp.float64)
            Y_ev = jnp.zeros((2, 2), dtype=jnp.float64)
        else:
            X_ev = jnp.asarray(even_cptp[0], dtype=jnp.float64)
            Y_ev = jnp.asarray(even_cptp[1], dtype=jnp.float64)

        if odd_cptp is None:
            X_od = wigner.phase_gate_symplectic(1.0)
            Y_od = jnp.zeros((2, 2), dtype=jnp.float64)
        else:
            X_od = jnp.asarray(odd_cptp[0], dtype=jnp.float64)
            Y_od = jnp.asarray(odd_cptp[1], dtype=jnp.float64)

        dp = p1s[:, None] - mu_a[None, :, 2]
        lw = -0.5 * (dp * dp) / S_pp
        lw = lw - jnp.max(jnp.real(lw), axis=1, keepdims=True)
        W = c_a[None, :] * jnp.exp(lw)
        denom = jnp.real(jnp.sum(W, axis=1, keepdims=True))
        W = W / jnp.where(jnp.abs(denom) > 1e-300, denom, 1.0)

        p1s_np = np.asarray(p1s, dtype=np.float64)
        odd_np = (np.round(p1s_np / math.sqrt(math.pi)).astype(np.int64) % 2) != 0
        ev_np = ~odd_np

        mu0_b = mu_a[:, :2] - mu_a[:, 2:3] * gain[None, :]
        S_ev = 0.5 * (X_ev @ S_cond @ X_ev.T + Y_ev + (X_ev @ S_cond @ X_ev.T + Y_ev).T)
        S_od = 0.5 * (X_od @ S_cond @ X_od.T + Y_od + (X_od @ S_cond @ X_od.T + Y_od).T)

        branches = (
            (ev_np, mu0_b @ X_ev.T, X_ev @ gain, S_ev),
            (odd_np, mu0_b @ X_od.T, X_od @ gain, S_od),
        )
        v_qm = jnp.array([1.0, -1.0], dtype=jnp.float64)
        v_qp = jnp.array([1.0, 1.0], dtype=jnp.float64)

        px = np.zeros(ns, dtype=np.float64)
        pz = np.zeros(ns, dtype=np.float64)
        pym = np.zeros(ns, dtype=np.float64)
        pyp = np.zeros(ns, dtype=np.float64)
        for mask_np, mb, gg, Sc in branches:
            if not np.any(mask_np):
                continue
            idx = jnp.asarray(np.flatnonzero(mask_np), dtype=jnp.int32)
            Wm = W[idx]
            pm = p1s[idx]
            px[mask_np] = np.asarray(
                wigner.batch_gkp_bin_probability(Wm, mb[:, 1], Sc[1, 1], pm, alpha=gg[1]),
                dtype=np.float64,
            )
            pz[mask_np] = np.asarray(
                wigner.batch_gkp_bin_probability(Wm, mb[:, 0], Sc[0, 0], pm, alpha=gg[0]),
                dtype=np.float64,
            )
            pym[mask_np] = 1.0 - np.asarray(
                wigner.batch_gkp_bin_probability(
                    Wm, mb @ v_qm, v_qm @ Sc @ v_qm, pm, alpha=v_qm @ gg
                ),
                dtype=np.float64,
            )
            pyp[mask_np] = np.asarray(
                wigner.batch_gkp_bin_probability(
                    Wm, mb @ v_qp, v_qp @ Sc @ v_qp, pm, alpha=v_qp @ gg
                ),
                dtype=np.float64,
            )

    return {
        "X_mean": float(px.mean()),
        "X_std": float(px.std()),
        "Z_mean": float(pz.mean()),
        "Z_std": float(pz.std()),
        "Ym_mean": float(pym.mean()),
        "Ym_std": float(pym.std()),
        "Yp_mean": float(pyp.mean()),
        "Yp_std": float(pyp.std()),
    }


__all__ = [
    "gkp_tgate_pauli_readout",
    "mbsq_avg_cptp",
    "realistic_cz_cptp",
    "realistic_pgate_cptp",
]
