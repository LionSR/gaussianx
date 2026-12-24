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
    if quadrature not in ("q", "p"):
        raise ValueError(f"Unknown quadrature {quadrature!r}; expected 'q' or 'p'.")
    scale = math.exp(-s_abs)
    reflected = 1.0 - scale * scale
    ancilla = 0.5 * hbar * (eta_init * math.exp(-2.0 * r_anc) + 1.0 - eta_init)
    squeezed = 0.5 * hbar * (1.0 - eta_bs) + eta_bs * reflected * ancilla
    lost = 1.0 - eta_bs + reflected / (scale * scale) / eta_det * (1.0 - eta_bs * eta_det)
    # The entries of the squeezed quadrature come first.
    X, Y = np.array([scale, 1.0 / scale]), np.array([squeezed, 0.5 * hbar * lost])
    order = [0, 1] if quadrature == "q" else [1, 0]
    return math.sqrt(eta_bs) * np.diag(X[order]), np.diag(Y[order])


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
    theta = math.atan(0.5 * s)
    phi = -math.copysign(0.5 * math.pi, s) - theta
    X, Y = mbsq_avg_cptp(
        math.acosh(math.hypot(1.0, 0.5 * s)),
        r_anc,
        eta_init=eta_init,
        eta_bs=eta_bs,
        eta_det=eta_det,
        hbar=hbar,
    )
    with jax.enable_x64():
        R1, R2 = (np.asarray(wigner.rotation_symplectic(angle)) for angle in (-0.5 * phi, theta + 0.5 * phi))
    Y = R2 @ Y @ R2.T
    return R2 @ X @ R1, 0.5 * (Y + Y.T)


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
    r = math.asinh(-0.5 * s)
    theta = 0.5 * math.atan2(1.0 / math.cosh(r), math.tanh(r))
    with jax.enable_x64():
        first, last = (
            np.asarray(wigner.beamsplitter_symplectic(angle, 0.5 * math.pi))
            for angle in (theta - 0.5 * math.pi, theta)
        )
        loss, noise = map(np.asarray, wigner.loss_channel(eta_loss, n_modes=2, hbar=hbar))
    squeezer = mbsq_avg_cptp(
        abs(r),
        r_anc,
        eta_init=eta_loss,
        eta_bs=eta_loss,
        eta_det=eta_det,
        quadrature="p" if r < 0.0 else "q",
        hbar=hbar,
    )
    X, Y = loss @ first, noise
    for X_next, Y_next in ([np.kron(np.eye(2), block) for block in squeezer], (loss @ last, noise)):
        X, Y = X_next @ X, X_next @ Y @ X_next.T + Y_next
    return X, 0.5 * (Y + Y.T)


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
    if n_shots < 1:
        raise ValueError(f"n_shots must be >= 1, got {n_shots}.")

    with jax.enable_x64():
        mu, S = jnp.asarray(mu_comp), jnp.asarray(cov2, jnp.float64)
        kept = np.array([0, 1, 3])
        shots, accepted = wigner.sample_homodyne_1d(
            key, c_comp, mu[:, 2], S[3, 3], n_samples=n_shots, return_count=True
        )
        if accepted < n_shots:
            raise RuntimeError(
                f"wigner.sample_homodyne_1d exhausted max_rounds after {accepted}/{n_shots} accepted shots."
            )
        weights, offsets, gain, covariance = wigner.homodyne_shots(
            shots, c_comp, mu, S[kept[:, None], kept], meas_index=2, keep_indices=[0, 1]
        )
        even = (np.eye(2), np.zeros((2, 2))) if even_cptp is None else even_cptp
        odd = (wigner.phase_gate_symplectic(1.0), np.zeros((2, 2))) if odd_cptp is None else odd_cptp
        is_odd = np.round(np.asarray(shots) / math.sqrt(math.pi)) % 2 == 1

        # Logical X, Z and the two readouts of Y are the parities of the bins of these combinations of (q, p).
        directions = {"X": [0.0, 1.0], "Z": [1.0, 0.0], "Ym": [1.0, -1.0], "Yp": [1.0, 1.0]}

        def readout(channel, v: Array) -> Array:
            """Probability of an even bin along `v` for every shot after the `channel`."""
            X, Y = (jnp.asarray(x, jnp.float64) for x in channel)
            means, noise = wigner.gaussian_cptp_channel(offsets, covariance, X, Y)
            return wigner.batch_gkp_bin_probability(weights, means @ v, v @ noise @ v, shots, alpha=v @ X @ gain)

        # Both channels act on all shots: the number of odd shots changes with `key`, and with it the compiled shapes.
        probabilities = {
            name: np.where(is_odd, readout(odd, jnp.asarray(v)), readout(even, jnp.asarray(v)))
            for name, v in directions.items()
        }
    probabilities["Ym"] = 1.0 - probabilities["Ym"]
    return {
        f"{name}_{statistic}": float(value)
        for name, p in probabilities.items()
        for statistic, value in (("mean", p.mean()), ("std", p.std()))
    }


__all__ = [
    "gkp_tgate_pauli_readout",
    "mbsq_avg_cptp",
    "realistic_cz_cptp",
    "realistic_pgate_cptp",
]
