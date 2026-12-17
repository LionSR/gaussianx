r"""Real-time quench dynamics, Ramsey interferometry, and RF spectroscopy of 3D Bose polarons.

Implements the Lee--Low--Pines time-dependent coherent-state variational
dynamics, multi-phonon bound-state spectrum, single-excitation (Chevy / NSCT)
dynamics, and ideal-BEC self-consistent T-matrix (SCT) benchmark of
Shchadilova, Schmidt, Grusdt & Demler (*Phys. Rev. Lett.* **117**, 113002
(2016), `arXiv:1604.06469`).

At total momentum $\mathbf{P} = 0$, the spherical $s$-wave coherent-state
equations of motion (Eq. 6 of `1604.06469`) form a canonical linear-affine
symplectic system

$$
\dot{q} = H_p p, \qquad \dot{p} = -H_q q - f, \qquad
\dot{\phi} = g_\Lambda n_0 + \frac{1}{2} f^{\mathsf{T}} q,
$$

with $H_q = \mathrm{diag}(\Omega) + g_\Lambda \tilde{W}\tilde{W}^{\mathsf{T}}$,
$H_p = \mathrm{diag}(\Omega) + g_\Lambda \tilde{U}\tilde{U}^{\mathsf{T}}$,
and $f = \sqrt{2 n_0}\, g_\Lambda \tilde{W}$. Integrating with the exact
implicit midpoint rule conserves variational energy $E_{\mathrm{coh}}(t) =
g_\Lambda n_0$ to machine precision for arbitrarily long quench times.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ... import solvers
from ...quadrature import QuadratureGrid


@dataclass(frozen=True)
class BosePolaronQuenchModel:
    r"""Discretized 3D spherical-wave Bogoliubov Bose polaron for quench dynamics (`1604.06469`).

    Default units match `arXiv:1604.06469`: $\hbar = n_0 = m_B = m_I = 1$
    ($\mu_{\mathrm{red}} = 1/2$, two-body dimer energy $\epsilon_B = -1/a_{IB}^2$),
    $a_{BB} n_0^{1/3} = 0.05$, UV cutoff $\Lambda n_0^{-1/3} = 20$.
    """

    k: Array
    phase_weights: Array
    omega_b: Array
    W: Array
    Omega: Array
    W_tilde: Array
    U_tilde: Array
    uv_sum: float
    a_bb: float
    cutoff: float
    m_b: float
    m_i: float
    n0: float

    @property
    def mu_red(self) -> float:
        """Reduced impurity--boson mass $\\mu_{\\mathrm{red}} = m_I m_B / (m_I + m_B)$."""
        return (self.m_i * self.m_b) / (self.m_i + self.m_b)

    @classmethod
    def build(
        cls,
        *,
        a_bb: float = 0.05,
        cutoff: float = 20.0,
        m_b: float = 1.0,
        m_i: float = 1.0,
        n0: float = 1.0,
        n_k: int = 160,
    ) -> "BosePolaronQuenchModel":
        """Construct a composite Gauss--Legendre radial momentum grid on $[0, \\Lambda]$."""
        # Cluster infrared nodes near the healing momentum k_xi ~ sqrt(16 pi a_bb n0)
        b1 = min(0.5, 0.05 * cutoff)
        b2 = min(2.5, 0.2 * cutoff)
        b3 = min(7.0, 0.45 * cutoff)
        n1 = max(16, n_k // 5)
        n2 = max(24, n_k // 4)
        n3 = max(24, n_k // 4)
        n4 = max(24, n_k - n1 - n2 - n3)
        grid = QuadratureGrid.composite_gauss_legendre(
            (0.0, b1, b2, b3, float(cutoff)), (n1, n2, n3, n4)
        )
        rdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        k = jnp.asarray(grid.nodes, dtype=rdtype)
        w = jnp.asarray(grid.weights, dtype=rdtype)
        # 3D spherical phase-space measure: d^3k / (2 pi)^3 = k^2 dk / (2 pi^2)
        phase_weights = (k * k * w) / (2.0 * math.pi * math.pi)
        eps_k = (k * k) / (2.0 * m_b)
        g_bb = 4.0 * math.pi * a_bb / m_b
        omega_b = jnp.sqrt(eps_k * (eps_k + 2.0 * g_bb * n0))
        W = jnp.sqrt(eps_k / omega_b) if a_bb > 0.0 else jnp.ones_like(k)
        Omega = omega_b + (k * k) / (2.0 * m_i)
        sqrt_pw = jnp.sqrt(phase_weights)
        W_tilde = sqrt_pw * W
        U_tilde = sqrt_pw / W
        mu_red = (m_i * m_b) / (m_i + m_b)
        uv_sum = float(jnp.sum(phase_weights * (2.0 * mu_red / (k * k))))
        return cls(
            k=k,
            phase_weights=phase_weights,
            omega_b=omega_b,
            W=W,
            Omega=Omega,
            W_tilde=W_tilde,
            U_tilde=U_tilde,
            uv_sum=uv_sum,
            a_bb=float(a_bb),
            cutoff=float(cutoff),
            m_b=float(m_b),
            m_i=float(m_i),
            n0=float(n0),
        )

    def g_bare(self, inv_a_ib: Array | float) -> Array:
        r"""Bare contact coupling $g_\Lambda$ from the Lippmann--Schwinger relation (Eq. 2)."""
        g_inv = (self.mu_red / (2.0 * math.pi)) * jnp.asarray(inv_a_ib) - self.uv_sum
        return 1.0 / g_inv

    def a0_inv(self) -> float:
        r"""Many-body shifted resonance position $a_0^{-1}$ (Eq. 5 / SM Eq. 16)."""
        integral = float(
            jnp.sum(
                self.phase_weights
                * (2.0 * self.mu_red / (self.k * self.k) - (self.W * self.W) / self.Omega)
            )
        )
        return (2.0 * math.pi / self.mu_red) * integral

    def polaron_energy(self, inv_a_ib: Array | float) -> Array:
        r"""Mean-field saddle-point polaron energy $E_{\mathrm{pol}}$ at $\mathbf{P} = 0$ (Eq. 5)."""
        return (2.0 * math.pi / self.mu_red) * self.n0 / (jnp.asarray(inv_a_ib) - self.a0_inv())

    def bound_state_binding_energy(self, inv_a_ib: float) -> float:
        r"""Single-quasiparticle bound-state shift $\Delta E = \omega - E_{\mathrm{pol}} < 0$ (Eq. 8).

        Returns `float('nan')` when no discrete bound state exists below the
        Bogoliubov continuum threshold ($\Delta E = 0^-$).
        """
        mu = self.mu_red
        pw = self.phase_weights
        w_avg = 0.5 * (self.W * self.W + 1.0 / (self.W * self.W))
        uv_term = 2.0 * mu / (self.k * self.k)
        lhs_const = (mu / (2.0 * math.pi)) * float(inv_a_ib)

        def secular(de):
            # de < 0: 1 / (de - Omega) < 0, so bracket is positive and decreases as de -> -inf
            val = jnp.sum(pw * (w_avg / (de - self.Omega) + uv_term))
            return lhs_const - val

        # Threshold at de = 0^-: secular(0^-) > 0 iff a discrete bound state exists
        if float(secular(-1e-9)) <= 0.0:
            return float("nan")
        lo = -max(4.0 / (2.0 * mu) * max(inv_a_ib, 1.0) ** 2, 10.0)
        while float(secular(lo)) > 0.0 and lo > -1e5:
            lo *= 2.0
        if float(secular(lo)) > 0.0:
            return float("nan")
        root, _, _ = solvers.bisect(secular, lo, -1e-9, xtol=1e-12, max_steps=80)
        return float(root)

    def hamiltonian_blocks(self, inv_a_ib: Array | float) -> tuple[Array, Array, Array, Array]:
        r"""Return `(H_q, H_p, f, g_lam)` for the canonical $\mathbf{P}=0$ coherent-state ODE."""
        g_lam = self.g_bare(inv_a_ib)
        diag_O = jnp.diag(self.Omega)
        H_q = diag_O + g_lam * jnp.outer(self.W_tilde, self.W_tilde)
        H_p = diag_O + g_lam * jnp.outer(self.U_tilde, self.U_tilde)
        f = math.sqrt(2.0 * self.n0) * g_lam * self.W_tilde
        return H_q, H_p, f, g_lam


class QuenchTrajectory(NamedTuple):
    r"""Real-time Bose polaron quench trajectory from $|\Psi(0)\rangle = |0\rangle$."""

    times: Array
    overlap: Array
    phonon_number: Array
    phase: Array
    energy_drift: Array


def coherent_quench(
    model: BosePolaronQuenchModel,
    inv_a_ib: float,
    *,
    t_max: float = 5.0,
    n_steps: int = 2000,
) -> QuenchTrajectory:
    r"""Exact energy-conserving implicit-midpoint integration of coherent-state dynamics (Eq. 6).

    Integrates $\dot{q} = H_p p$, $\dot{p} = -H_q q - f$,
    $\dot{\phi} = g_\Lambda n_0 + \frac{1}{2} f^{\mathsf{T}} q$ from
    $q(0) = p(0) = 0, \phi(0) = 0$.
    """
    H_q, H_p, f, g_lam = model.hamiltonian_blocks(inv_a_ib)
    dt = float(t_max) / int(n_steps)
    half_dt = 0.5 * dt
    nk = model.k.shape[0]
    eye = jnp.eye(nk, dtype=H_q.dtype)

    # Pre-invert the constant linear-system matrix (I + (dt/2)^2 H_p H_q) once
    M_inv = jnp.linalg.inv(eye + (half_dt * half_dt) * (H_p @ H_q))
    rhs_const = -(half_dt * half_dt) * (H_p @ f)
    e_const = g_lam * model.n0

    def step_fn(carry, _):
        q, p, phi = carry
        q_mid = M_inv @ (q + half_dt * (H_p @ p) + rhs_const)
        p_mid = p - half_dt * (H_q @ q_mid + f)
        q_next = 2.0 * q_mid - q
        p_next = 2.0 * p_mid - p
        phi_next = phi + dt * (e_const + 0.5 * jnp.dot(f, q_mid))
        n_ph = 0.5 * (jnp.dot(q_next, q_next) + jnp.dot(p_next, p_next))
        overlap = jnp.exp(-1j * phi_next - 0.5 * n_ph)
        return (q_next, p_next, phi_next), (overlap, n_ph, phi_next)

    q0 = jnp.zeros((nk,), dtype=H_q.dtype)
    p0 = jnp.zeros((nk,), dtype=H_q.dtype)
    phi0 = jnp.zeros((), dtype=H_q.dtype)
    (q_end, p_end, _), (ov_seq, nph_seq, phi_seq) = jax.lax.scan(
        step_fn, (q0, p0, phi0), None, length=n_steps
    )

    times = jnp.linspace(0.0, float(t_max), n_steps + 1, dtype=H_q.dtype)
    one_c = jnp.ones((1,), dtype=ov_seq.dtype)
    zero_r = jnp.zeros((1,), dtype=H_q.dtype)
    overlaps = jnp.concatenate([one_c, ov_seq])
    n_ph_all = jnp.concatenate([zero_r, nph_seq])
    phases = jnp.concatenate([zero_r, phi_seq])

    # Exact energy conservation diagnostic at final state
    e_end = e_const + 0.5 * jnp.dot(q_end, H_q @ q_end) + 0.5 * jnp.dot(p_end, H_p @ p_end) + jnp.dot(f, q_end)
    energy_drift = jnp.abs(e_end - e_const)
    return QuenchTrajectory(
        times=times,
        overlap=overlaps,
        phonon_number=n_ph_all,
        phase=phases,
        energy_drift=energy_drift,
    )


def chevy_hamiltonian(model: BosePolaronQuenchModel, inv_a_ib: Array | float) -> Array:
    r"""Exact $(N_k + 1)\times (N_k + 1)$ single-excitation (Chevy / NSCT) Hamiltonian (Eq. 9)."""
    g_lam = model.g_bare(inv_a_ib)
    nk = model.k.shape[0]
    e0 = g_lam * model.n0
    v1 = 0.5 * (
        jnp.outer(model.W_tilde, model.W_tilde) + jnp.outer(model.U_tilde, model.U_tilde)
    )
    H_11 = jnp.diag(e0 + model.Omega) + g_lam * v1
    coup = g_lam * math.sqrt(model.n0) * model.W_tilde
    H = jnp.zeros((nk + 1, nk + 1), dtype=model.k.dtype)
    H = H.at[0, 0].set(e0)
    H = H.at[0, 1:].set(coup)
    H = H.at[1:, 0].set(coup)
    H = H.at[1:, 1:].set(H_11)
    return H


def chevy_quench(
    model: BosePolaronQuenchModel,
    inv_a_ib: float,
    times: Array,
) -> QuenchTrajectory:
    r"""Exact spectral evaluation of single-excitation (Chevy) quench dynamics (Eq. 9)."""
    H = chevy_hamiltonian(model, inv_a_ib)
    evals, evecs = jnp.linalg.eigh(H)
    weights = evecs[0, :] ** 2
    t = jnp.asarray(times, dtype=evals.dtype)
    # S(t) = alpha_0(t) = sum_nu |<0|nu>|^2 exp(-i E_nu t)
    phases_mat = jnp.exp(-1j * jnp.outer(t, evals))
    overlap = phases_mat @ weights
    n_ph = jnp.maximum(0.0, 1.0 - jnp.abs(overlap) ** 2)
    return QuenchTrajectory(
        times=t,
        overlap=overlap,
        phonon_number=n_ph,
        phase=-jnp.angle(overlap),
        energy_drift=jnp.zeros((), dtype=evals.dtype),
    )


def chevy_rf_spectrum(
    model: BosePolaronQuenchModel,
    inv_a_ib: float,
    omega_grid: Array,
    *,
    eta: float = 0.35,
) -> Array:
    r"""Exact Lorentzian-broadened RF absorption spectrum $A_{\mathrm{1ex}}(\omega)$ from Eq. (9)."""
    H = chevy_hamiltonian(model, inv_a_ib)
    evals, evecs = jnp.linalg.eigh(H)
    weights = evecs[0, :] ** 2
    w = jnp.asarray(omega_grid, dtype=evals.dtype)
    diff = w[:, None] - evals[None, :]
    lorentz = (2.0 * eta) / (diff * diff + eta * eta)
    return lorentz @ weights


def rf_spectrum_from_overlap(
    times: Array,
    overlap: Array,
    omega_grid: Array,
    *,
    eta: float = 0.35,
) -> Array:
    r"""Compute RF absorption spectrum $A(\omega) = 2\operatorname{Re}\int_0^{T} dt\, e^{(i\omega - \eta)t} S(t)$.

    Uses composite trapezoidal integration on the uniform time grid `times`,
    preserving the exact spectral sum rule $\int \frac{d\omega}{2\pi} A(\omega) = S(0) = 1$.
    """
    t = jnp.asarray(times)
    s = jnp.asarray(overlap)
    w = jnp.asarray(omega_grid, dtype=t.dtype)
    dt = t[1] - t[0]
    trap_w = jnp.ones_like(t) * dt
    trap_w = trap_w.at[0].set(0.5 * dt).at[-1].set(0.5 * dt)
    damped = s * jnp.exp(-eta * t) * trap_w
    kernel = jnp.exp(1j * jnp.outer(w, t))
    return 2.0 * jnp.real(kernel @ damped)


def sct_rf_spectrum_ideal_bec(
    inv_a_ib: float,
    omega_grid: Array,
    *,
    cutoff: float = 20.0,
    m_b: float = 1.0,
    m_i: float = 1.0,
    n0: float = 1.0,
    eta: float = 0.45,
    n_k: int = 80,
    n_iters: int = 24,
    mix: float = 0.55,
) -> Array:
    r"""Self-consistent T-matrix (SCT) RF spectrum at $a_{BB} = 0$ (Fig. S1(b) of `1604.06469`).

    Solves the Rath--Schmidt (PRA 88, 053632 (2013)) self-consistent in-medium
    T-matrix loop in the Galilean-shifted center-of-mass self-energy
    approximation $\Sigma(\mathbf{p}, \omega) \approx \Sigma(\mathbf{0}, \omega - \frac{p^2}{2(m_I+m_B)})$:

    $$
    T^{-1}(\omega) = \frac{\mu_{\mathrm{red}}}{2\pi a_{IB}}
    - \int_0^\Lambda \frac{k^2\,dk}{2\pi^2} \left[\frac{2\mu_{\mathrm{red}}}{k^2}
    + \int \frac{d\omega'}{2\pi} \frac{A_I(\omega')}{\omega - \omega' - \frac{k^2}{2\mu_{\mathrm{red}}} + i\eta}\right],
    $$

    with $G_I(\omega) = [\omega - n_0 T(\omega) + i\eta]^{-1}$ and
    $A_I(\omega) = -2\operatorname{Im} G_I(\omega)$.
    """
    mu_red = (m_i * m_b) / (m_i + m_b)
    w = jnp.asarray(omega_grid, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    dw = w[1] - w[0]

    # Radial momentum quadrature on [0, cutoff]
    b1 = min(2.0, 0.2 * cutoff)
    grid = QuadratureGrid.composite_gauss_legendre(
        (0.0, b1, float(cutoff)), (n_k // 2, n_k - n_k // 2)
    )
    k = jnp.asarray(grid.nodes, dtype=w.dtype)
    pw = jnp.asarray((grid.nodes**2 * grid.weights) / (2.0 * math.pi * math.pi), dtype=w.dtype)
    eps_rel = (k * k) / (2.0 * mu_red)
    uv_int = jnp.sum(pw * (2.0 * mu_red / (k * k)))

    # Precompute bare pair kernel K_0(z) = int_0^Lambda (k^2 dk / 2pi^2) [2 mu_red / k^2 + 1 / (z - k^2/(2 mu_red) + i eta)]
    # as a function of z = w_i - w_j on the shifted frequency difference grid
    def bare_pair_bubble(z_grid: Array) -> Array:
        # z_grid: (M,), eps_rel: (n_k,)
        denom = z_grid[:, None] - eps_rel[None, :] + 1j * eta
        return uv_int + jnp.sum(pw[None, :] / denom, axis=-1)

    # Differences w_i - w_j form a Toeplitz grid of size 2*N_w - 1
    nw = w.shape[0]
    shifts = (jnp.arange(-(nw - 1), nw, dtype=w.dtype)) * dw
    bubble_shifts = bare_pair_bubble(shifts)
    # Build (nw, nw) Toeplitz matrix B[i, j] = bubble(w[i] - w[j])
    idx = jnp.arange(nw)
    B_mat = bubble_shifts[(idx[:, None] - idx[None, :]) + (nw - 1)]

    # Initialize from bare impurity spectral function A_0(w) = 2*eta / (w^2 + eta^2)
    A = (2.0 * eta) / (w * w + eta * eta)
    A = A / (jnp.sum(A) * dw / (2.0 * math.pi))
    pref = (mu_red / (2.0 * math.pi)) * jnp.asarray(inv_a_ib, dtype=w.dtype)

    def iter_fn(A_cur, _):
        # Dressed bubble Pi(w) = int (dw' / 2pi) A(w') * bubble(w - w')
        pi_w = (B_mat @ A_cur) * (dw / (2.0 * math.pi))
        T_w = 1.0 / (pref - pi_w)
        G_w = 1.0 / (w - n0 * T_w + 1j * eta)
        A_new = jnp.maximum(0.0, -2.0 * jnp.imag(G_w))
        norm = jnp.sum(A_new) * (dw / (2.0 * math.pi))
        A_new = jnp.where(norm > 1e-12, A_new / norm, A_cur)
        return (1.0 - mix) * A_cur + mix * A_new, None

    A_final, _ = jax.lax.scan(iter_fn, A, None, length=n_iters)
    return A_final


__all__ = [
    "BosePolaronQuenchModel",
    "QuenchTrajectory",
    "chevy_hamiltonian",
    "chevy_quench",
    "chevy_rf_spectrum",
    "coherent_quench",
    "rf_spectrum_from_overlap",
    "sct_rf_spectrum_ideal_bec",
]
