r"""Parity-decoupled Anderson–Holstein molecular junction with moving polaron frame.

Implements the variational non-Gaussian formalism of Shi, Cirac & Demler
([`arXiv:1904.00932`](https://arxiv.org/abs/1904.00932)) for a vibrating molecular
orbital (HOMO) coupled to one or two tight-binding metallic leads under equilibrium
and ultrafast THz voltage-cycle driving:

$$
|\Psi_{\mathrm{NGS}}\rangle = U_{\mathrm{ph}}(\boldsymbol{\lambda})\, U_A\, |\Psi_{\mathrm{GS}}\rangle_b\, |\Psi_{\mathrm{GS}}\rangle_f,
$$

where:

- $U_{\mathrm{ph}}(\boldsymbol{\lambda}) = \exp\!\big(i \mathbf{R}^{\mathsf{T}} \boldsymbol{\lambda}\, (n_0 - n_d)\big)$
  is a two-quadrature variational conditional displacement (moving Lang–Firsov /
  `ConditionalWeyl` polaron transformation with $\mathbf{R} = (x, p)^{\mathsf{T}} = (b^\dagger + b,\, i(b^\dagger - b))^{\mathsf{T}}$,
  $[x, p] = 2i$, and $\boldsymbol{\lambda} = (\lambda_x, \lambda_p)^{\mathsf{T}} \in \mathbb{R}^2$).
- $U_A = (I + i \Sigma^y P_z)/\sqrt{2}$ is the exact spin-up parity decoupling
  (`AndersonParity`) reducing the two-spin impurity orbital to a single active
  charge/spin fermion $f$ in fixed parity sector $\gamma \in \{+1, -1\}$.
- $|\Psi_{\mathrm{GS}}\rangle_b$ is a general displaced, squeezed bosonic Gaussian state
  $(\Delta_R, \Gamma_b)$ for the vibrational phonon mode.
- $|\Psi_{\mathrm{GS}}\rangle_f$ is a general paired fermionic Gaussian state $\Gamma_f$ on
  $n_{\mathrm{modes}} = 1 + 2L$ modes in FlowNGS ordering $(f, \downarrow_0 \dots \downarrow_{L-1}, \uparrow_0 \dots \uparrow_{L-1})$.

**Laboratory-frame Hamiltonian** (`1904.00932` Eqs. 1–5, generalized to arbitrary
reference charge $n_0$, asymmetric couplings $V_L, V_R$, Zeeman field $h_z$, and
time-dependent lead chemical potentials $\mu_L(t), \mu_R(t)$):

$$
H(t) = \sum_{ij,\sigma} h_{\mathrm{bath},ij}(t)\, c^\dagger_{i\sigma} c_{j\sigma}
+ \varepsilon_d n_d + U n_{d\uparrow} n_{d\downarrow} - h_z (n_{d\uparrow} - n_{d\downarrow})
+ \frac{\omega_b}{4}(x^2 + p^2) - \frac{\omega_b}{2} + g (n_0 - n_d) x
+ \sum_{a \in \{L,R\},\, \sigma} V_a \big(c^\dagger_{j_a,\sigma} d_\sigma + \mathrm{h.c.}\big).
$$

**Convention note:** The default $n_0 = 2$ matches `1904.00932` Eq. (1) verbatim
($g (2 - n_d) x$, so hole creation $n_d < 2$ drives negative phonon displacement
$\langle x \rangle < 0$ for $g > 0$). Pass `g -> -g` for the opposite coupling sign
$+g (n_d - n_0) x$, or `n_0 = 1.0` for the particle–hole symmetric model.

**Equations of motion:** Uses exact horizontal/vertical TDVP projection on the coupled
manifold $(\Delta_R, \Gamma_b, \Gamma_f, \boldsymbol{\lambda})$:

- **Real time:** symplectic/Lagrangian TDVP with exact horizontal pullback
  $f_\perp = \partial E / \partial \boldsymbol{\lambda} + L^*(\partial E / \partial \Delta_R,\, \partial E / \partial \Gamma_f)$,
  conserving total energy $dE/dt = 0$ identically for time-independent $H$ (both moving
  and static frames) and reducing exactly to the driven-oscillator solution at $V = 0$.
- **Imaginary time:** Riemannian gradient descent with exact positive-definite Gram metric
  $\operatorname{Re} G = \langle P_c^2 \rangle \Gamma_b + \langle P_h^2 \rangle \mathbf{r}_c \mathbf{r}_c^{\mathsf{T}}$
  along exact $\mathrm{Sp}(2,\mathbb{R})/U(1)$ geodesic and PH-preserving $\mathrm{SO}(2N)$
  Cayley retractions, guaranteeing strictly monotonic descent $dE/d\tau \le 0$.

Pure JAX + NumPy only (zero SciPy or third-party solver imports). Use
`with jax.enable_x64():` for dynamics and high-precision checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._compat import replace
from .. import driver, dynamics, lattice, minimizers
from ..gaussian import bosons, fermion_twist, fermions
from ..operator.schwinger import _dense_fermion_ops
from ..transformations.parity import AndersonParity
from ..vqs import BosonGaussian, FermionGaussian
from ..vqs._base import _EnergyState, fermion_field


# ---------------------------------------------------------------------------
# Internal Majorana / manifold helpers
# ---------------------------------------------------------------------------


def _mode_majorana_rows(
    n_modes: int, indices: tuple[int, ...], *, dagger: bool, dtype=jnp.complex128
) -> Array:
    r"""Build Majorana linear-form rows of shape `(m, 2 * n_modes)` for $c_a$ or $c_a^\dagger$."""
    idx = jnp.asarray(indices, dtype=jnp.int32)
    m = idx.shape[0]
    rows = jnp.zeros((m, 2 * n_modes), dtype=dtype)
    ar = jnp.arange(m, dtype=jnp.int32)
    rows = rows.at[ar, idx].set(0.5)
    rows = rows.at[ar, n_modes + idx].set(-0.5j if dagger else 0.5j)
    return rows


def _fermion_field_from_grad(grad_Gamma_f: Array) -> Array:
    r"""Hermitian particle–hole odd Nambu field $H_f$ from `jax.grad` w.r.t. $\Gamma_f$."""

    class _Box:
        __slots__ = ("Gamma_f",)

        def __init__(self, g: Array) -> None:
            self.Gamma_f = g

    return fermion_field(_Box(grad_Gamma_f))


def _project_pure_boson_cov(Gamma_b: Array) -> Array:
    r"""Project a $2 \times 2$ real symmetric matrix onto the pure SPD symplectic manifold ($\Gamma_b > 0$, $\det \Gamma_b = 1$)."""
    G = 0.5 * (Gamma_b + Gamma_b.T)
    w, V = jnp.linalg.eigh(G)
    w = jnp.maximum(w, jnp.asarray(1e-6, dtype=G.dtype))
    w = w / jnp.sqrt(w[0] * w[1])
    G_spd = (V * w[None, :]) @ V.T
    return 0.5 * (G_spd + G_spd.T)


def _project_pure_fermion_cov(Gamma_f: Array) -> Array:
    r"""Project Nambu covariance $\Gamma_f$ onto pure PH-symmetric projector $\Gamma_f^2 = \Gamma_f$."""
    return minimizers.project_pure_fermion(FermionGaussian(Gamma_f)).Gamma_f


def _cayley_step_fermion(Gamma_f: Array, dGamma_f: Array, step: Array) -> Array:
    r"""Connected $\mathrm{SO}(2N)$ Cayley-geodesic update preserving $\Gamma_f^2 = \Gamma_f$, PH symmetry, and parity.

    For tangent $d\Gamma_f = [\Omega, \Gamma_f]$ with anti-Hermitian, PH-even generator
    $\Omega = [d\Gamma_f, \Gamma_f]$ (projected onto $\mathfrak{so}(2N)$ via $\tau_x \Omega^* \tau_x = +\Omega$),
    $U = (I - \tfrac{\alpha}{2}\Omega)^{-1} (I + \tfrac{\alpha}{2}\Omega)$ is an exact
    Bogoliubov unitary with $\left.\frac{d}{d\alpha}(U \Gamma_f U^\dagger)\right|_0 = d\Gamma_f$
    and PH error $< 10^{-15}$.
    """
    n = Gamma_f.shape[-1] // 2
    Omega = dGamma_f @ Gamma_f - Gamma_f @ dGamma_f
    Omega = 0.5 * (Omega - Omega.conj().T)
    Omega = 0.5 * (Omega + jnp.roll(Omega.conj(), (n, n), axis=(-2, -1)))
    half_K = 0.5 * step * Omega
    eye = jnp.eye(2 * n, dtype=Gamma_f.dtype)
    U = jnp.linalg.solve(eye - half_K, eye + half_K)
    G_new = U @ Gamma_f @ U.conj().T
    G_new = 0.5 * (G_new + G_new.conj().T)
    G_new = 0.5 * (G_new + eye - jnp.roll(G_new.conj(), (n, n), axis=(-2, -1)))
    return G_new.real if not jnp.iscomplexobj(Gamma_f) else G_new


def _symplectic_step_boson(Gamma_b: Array, dGamma_b: Array, step: Array) -> Array:
    r"""Exact geodesic exponential retraction on the $2 \times 2$ pure SPD symplectic manifold $\mathrm{Sp}(2, \mathbb{R}) / \mathrm{U}(1)$.

    Uses the closed-form SPD square root $G^{1/2} = (G + I) / \sqrt{\operatorname{Tr}(G) + 2}$
    (exact for $2 \times 2$ SPD matrices with $\det G = 1$) and
    $G(\alpha) = G^{1/2} \exp(\alpha M_{\mathrm{tr}=0}) G^{1/2}$, guaranteeing strict
    positive-definiteness and $\det G(\alpha) = 1$ for every step size $\alpha$.
    """
    G = _project_pure_boson_cov(Gamma_b)
    eye = jnp.eye(2, dtype=G.dtype)
    tr = G[0, 0] + G[1, 1]
    s = jnp.sqrt(jnp.maximum(tr + 2.0, jnp.asarray(4.0, dtype=G.dtype)))
    G_half = (G + eye) / s
    G_inv = jnp.array([[G[1, 1], -G[0, 1]], [-G[1, 0], G[0, 0]]], dtype=G.dtype)
    G_mhalf = (G_inv + eye) / s

    dG_sym = 0.5 * (dGamma_b + dGamma_b.T)
    M = G_mhalf @ dG_sym @ G_mhalf
    M_tr0 = M - 0.5 * (M[0, 0] + M[1, 1]) * eye
    r = jnp.sqrt(M_tr0[0, 0] ** 2 + M_tr0[0, 1] ** 2)
    theta_raw = jnp.abs(step) * r
    theta = jnp.minimum(theta_raw, jnp.asarray(8.0, dtype=G.dtype))
    scale_cap = jnp.where(theta_raw > 8.0, 8.0 / jnp.maximum(theta_raw, 1e-15), 1.0)
    sinhc = jnp.where(
        theta > 1e-6,
        jnp.sinh(theta) / jnp.where(theta > 1e-6, theta, 1.0),
        1.0 + (theta * theta) / 6.0,
    )
    exp_M = jnp.cosh(theta) * eye + (sinhc * step * scale_cap) * M_tr0
    G_new = G_half @ exp_M @ G_half
    return _project_pure_boson_cov(G_new)


# ---------------------------------------------------------------------------
# Observable & trajectory containers
# ---------------------------------------------------------------------------


class AndersonHolsteinObservables(NamedTuple):
    """Physical laboratory-frame observables of `AndersonHolsteinState`."""

    energy: Array
    n_d: Array
    docc: Array
    m_z: Array
    x: Array
    p: Array
    n_b: Array
    I_L: Array
    I_R: Array
    N_L: Array
    N_R: Array
    N_tot: Array
    lam_x: Array
    lam_p: Array
    fc_factor: Array


class AndersonHolsteinTrajectory(NamedTuple):
    """Real-time evolution trajectory returned by `evolve_anderson_holstein`."""

    t: Array
    V_bias: Array
    energy: Array
    n_d: Array
    docc: Array
    m_z: Array
    x: Array
    p: Array
    n_b: Array
    I_L: Array
    I_R: Array
    I_avg: Array
    Q_L: Array
    Q_R: Array
    Q_avg: Array
    N_L: Array
    N_R: Array
    N_tot: Array
    lam_x: Array
    lam_p: Array
    fc_factor: Array
    final_state: AndersonHolsteinState


class FockEDResult(NamedTuple):
    """Exact small-system Fock-space ED ground state & optional dynamics."""

    t: Array | None
    energy: Array
    n_d: Array
    docc: Array
    m_z: Array
    x: Array
    p: Array
    n_b: Array
    I_L: Array | None
    I_R: Array | None
    Q_L: Array | None
    Q_R: Array | None
    N_L: Array | None
    N_R: Array | None
    N_tot: Array


# ---------------------------------------------------------------------------
# Variational State PyTree: AndersonHolsteinState
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonHolsteinState(_EnergyState):
    r"""Parity-decoupled Anderson–Holstein non-Gaussian variational state.

    Represents

    $$
    |\Psi_{\mathrm{NGS}}\rangle = \exp\!\big(i \mathbf{R}^{\mathsf{T}} \boldsymbol{\lambda}\,(n_0 - n_d)\big)\, U_A\, |\Psi_{\mathrm{GS}}\rangle_b\, |\Psi_{\mathrm{GS}}\rangle_f,
    $$

    with fields:

    - `Delta_R`: shape `(2,)` phonon quadrature means $(\Delta_x, \Delta_p)^{\mathsf{T}}$ in the
      polaron frame.
    - `Gamma_b`: shape `(2, 2)` phonon covariance matrix $\Gamma_b$ in the polaron frame.
    - `Gamma_f`: shape `(2 * n_modes, 2 * n_modes)` parity-reduced fermionic Nambu
      covariance $\Gamma_f = \langle C C^\dagger \rangle$ with $n_{\mathrm{modes}} = 1 + 2L$
      ordered $(f, \downarrow_0 \dots \downarrow_{L-1}, \uparrow_0 \dots \uparrow_{L-1})$.
    - `lam`: shape `(2,)` real conditional displacement vector $\boldsymbol{\lambda} = (\lambda_x, \lambda_p)^{\mathsf{T}}$.
    """

    Delta_R: Array
    Gamma_b: Array
    Gamma_f: Array
    lam: Array
    sector = "anderson_holstein"

    @classmethod
    def from_gaussian(
        cls,
        boson_state: BosonGaussian,
        fermion_state: FermionGaussian,
        lam: Array | None = None,
    ) -> AndersonHolsteinState:
        r"""Build from FlowNGS `BosonGaussian`, `FermionGaussian`, and optional $\boldsymbol{\lambda}$."""
        DR = jnp.asarray(boson_state.Delta_R)
        Gb = jnp.asarray(boson_state.Gamma_b)
        Gf = jnp.asarray(fermion_state.Gamma_f)
        lm = jnp.zeros(2, dtype=DR.dtype) if lam is None else jnp.asarray(lam, dtype=DR.dtype)
        return cls(Delta_R=DR, Gamma_b=Gb, Gamma_f=Gf, lam=lm)

    @classmethod
    def vacuum_phonon(
        cls, Gamma_f: Array, lam: Array | None = None
    ) -> AndersonHolsteinState:
        r"""Initialize with vacuum phonon ($\Delta_R = \mathbf{0}$, $\Gamma_b = I_2$) and given $\Gamma_f$."""
        Gf = jnp.asarray(Gamma_f)
        rdtype = jnp.finfo(Gf.dtype).dtype if jnp.issubdtype(Gf.dtype, jnp.complexfloating) else Gf.dtype
        DR = jnp.zeros(2, dtype=rdtype)
        Gb = jnp.eye(2, dtype=rdtype)
        lm = jnp.zeros(2, dtype=rdtype) if lam is None else jnp.asarray(lam, dtype=rdtype)
        return cls(Delta_R=DR, Gamma_b=Gb, Gamma_f=Gf, lam=lm)

    @property
    def n_modes(self) -> int:
        return int(self.Gamma_f.shape[-1] // 2)

    @property
    def n_bath(self) -> int:
        return (self.n_modes - 1) // 2

    @property
    def bosons(self) -> BosonGaussian:
        return BosonGaussian(self.Delta_R, self.Gamma_b)

    @property
    def fermions(self) -> FermionGaussian:
        return FermionGaussian(self.Gamma_f)

    def is_pure(self) -> Array:
        r"""Check purity of both bosonic ($\det \Gamma_b = 1$) and fermionic ($\Gamma_f^2 = \Gamma_f$) factors."""
        b_pure = bosons.purity_defect(self.Gamma_b) < 1e-6
        f_defect = jnp.max(jnp.abs(self.Gamma_f @ self.Gamma_f - self.Gamma_f))
        return b_pure & (f_defect < 1e-6)

    def retract(self) -> AndersonHolsteinState:
        r"""Project $(\Gamma_b, \Gamma_f)$ back onto the exact pure Gaussian manifold."""
        return AndersonHolsteinState(
            Delta_R=self.Delta_R,
            Gamma_b=_project_pure_boson_cov(self.Gamma_b),
            Gamma_f=_project_pure_fermion_cov(self.Gamma_f),
            lam=self.lam,
        )

    def evolution_state(self, H: AndersonHolsteinHamiltonian, *, real_time: bool) -> AndersonHolsteinState:
        r"""Promote $\Gamma_f$ to complex dtype when real-time or complex moving frame requires it."""
        need_complex = real_time or getattr(H, "complex_frame", True)
        if not need_complex or jnp.iscomplexobj(self.Gamma_f):
            return self
        cdtype = jnp.result_type(self.Gamma_f, 1j)
        return replace(self, Gamma_f=self.Gamma_f.astype(cdtype))

    def _project_tdvp(
        self, H: AndersonHolsteinHamiltonian, *, real_time: bool
    ) -> AndersonHolsteinState:
        r"""Exact coupled moving-frame (or static-frame) TDVP velocity on $(\Delta_R, \Gamma_b, \Gamma_f, \boldsymbol{\lambda})$."""
        state = self.evolution_state(H, real_time=real_time)
        DR, Gb, Gf, lm = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
        n_m = state.n_modes
        is_complex_f = jnp.iscomplexobj(Gf)

        if H.static_frame:
            grad = jax.grad(H._effective_energy)(state)
            g_DR, g_Gb, g_Gf = grad.Delta_R, grad.Gamma_b, grad.Gamma_f
            h_b = 2.0 * (g_Gb + g_Gb.T)
            h_f = _fermion_field_from_grad(g_Gf)
            if real_time:
                dDR = 2.0 * bosons._apply_sigma(g_DR, axis=0)
                dGb = bosons.real_time_rhs(Gb, h_b)
                dGf = fermions.real_time_rhs(Gf, h_f)
            else:
                dDR = -2.0 * (Gb @ g_DR)
                dGb = bosons.imaginary_time_rhs(Gb, h_b)
                dGf = fermions.imaginary_time_rhs(Gf, h_f)
                if not is_complex_f:
                    dGf = jnp.real(dGf)
            return AndersonHolsteinState(
                Delta_R=dDR, Gamma_b=dGb, Gamma_f=dGf, lam=jnp.zeros_like(lm)
            )

        # Single forward pass through `fermion_parity_2pt` via VJP for both E and <P_z f† f>:
        (_, p_f), vjp_fn = jax.vjp(H._effective_energy_and_pf, state)
        one = jnp.asarray(1.0, dtype=DR.dtype)
        zero = jnp.asarray(0.0, dtype=DR.dtype)
        (grad,) = vjp_fn((one, zero))
        (grad_pf_state,) = vjp_fn((zero, one))
        g_DR, g_Gb, g_Gf, g_lm = grad.Delta_R, grad.Gamma_b, grad.Gamma_f, grad.lam
        g_pf = grad_pf_state.Gamma_f

        h_b = 2.0 * (g_Gb + g_Gb.T)
        h_f = _fermion_field_from_grad(g_Gf)

        if real_time:
            dDR = 2.0 * bosons._apply_sigma(g_DR, axis=0)
            dGb = bosons.real_time_rhs(Gb, h_b)
            dGf = fermions.real_time_rhs(Gf, h_f)
        else:
            dDR = -2.0 * (Gb @ g_DR)
            dGb = bosons.imaginary_time_rhs(Gb, h_b)
            dGf = fermions.imaginary_time_rhs(Gf, h_f)
            if not is_complex_f:
                dGf = jnp.real(dGf)

        O_P = _fermion_field_from_grad(g_pf)
        n_f = jnp.real(Gf[n_m, n_m])
        pc2 = jnp.maximum(n_f - p_f * p_f, jnp.asarray(0.0, dtype=DR.dtype))

        c0 = H.n_0 - 1.0
        q0 = c0 - H.gamma * p_f
        r_c = DR - 2.0 * c0 * bosons._apply_sigma(lm, axis=0)

        # Horizontal lift L(dlm) = (+2 q0 sigma dlm, +i [K_conn(dlm), Gamma_f]):
        # When Gamma_f is purely real (equilibrium real_equilibrium=True with Delta_p=0, lam_x=0),
        # K_conn vanishes along the equilibrium subspace (lam_x = 0, Delta_p = 0, dlam_x = 0).
        if is_complex_f:
            sz_f = (
                jnp.zeros((2 * n_m, 2 * n_m), dtype=Gf.dtype)
                .at[0, 0]
                .set(1.0)
                .at[n_m, n_m]
                .set(-1.0)
            )

            def _lift(dlm: Array) -> tuple[Array, Array]:
                dDR_l = 2.0 * q0 * bosons._apply_sigma(dlm, axis=0)
                lam_sig_dlm = jnp.dot(lm, bosons._apply_sigma(dlm, axis=0))
                K_conn = -lam_sig_dlm * sz_f + H.gamma * jnp.dot(r_c, dlm) * O_P
                dGf_l = 1j * (K_conn @ Gf - Gf @ K_conn)
                return dDR_l, dGf_l

            e0 = jnp.array([1.0, 0.0], dtype=DR.dtype)
            e1 = jnp.array([0.0, 1.0], dtype=DR.dtype)
            l0_R, l0_G = _lift(e0)
            l1_R, l1_G = _lift(e1)
            f_perp = jnp.stack(
                [
                    g_lm[0] + jnp.dot(g_DR, l0_R) + jnp.real(jnp.sum(g_Gf * l0_G)),
                    g_lm[1] + jnp.dot(g_DR, l1_R) + jnp.real(jnp.sum(g_Gf * l1_G)),
                ]
            )
        else:
            # Real equilibrium frame: dGf_lift is identically zero on (Delta_p = 0, lam_x = 0).
            # Pullback of dDR_lift = +2 q0 sigma dlm is (-2 q0 sigma g_DR).
            f_perp = g_lm - 2.0 * q0 * bosons._apply_sigma(g_DR, axis=0)

        reg = H.reg
        if real_time:
            # Exact Lagrangian/symplectic projection: (-Im G) dlam/dt = f_perp / 2,
            # with Im G = <P_c^2> sigma -> dlam/dt = sigma f_perp / (2 <P_c^2>).
            # Smooth Tikhonov weight preserves exact energy conservation f_perp^T dlam/dt == 0!
            inv_2pc2 = pc2 / (2.0 * (pc2 * pc2 + reg * reg))
            dlm = inv_2pc2 * bosons._apply_sigma(f_perp, axis=0)
        else:
            # Exact Riemannian metric Re G = <P_c^2> Gamma_b + <P_h^2> r_c r_c^T:
            eye_f = jnp.eye(2 * n_m, dtype=Gf.dtype)
            quad_var = 0.5 * jnp.real(jnp.sum((O_P @ Gf) * ((eye_f - Gf) @ O_P).T))
            ph2 = jnp.maximum(pc2 - quad_var, jnp.asarray(0.0, dtype=DR.dtype))
            Re_G = pc2 * Gb + ph2 * jnp.outer(r_c, r_c) + reg * jnp.eye(2, dtype=DR.dtype)
            dlm = -jnp.linalg.solve(Re_G, 0.5 * f_perp)

        if is_complex_f:
            dDR_l, dGf_l = _lift(dlm)
            return AndersonHolsteinState(
                Delta_R=dDR + dDR_l, Gamma_b=dGb, Gamma_f=dGf + dGf_l, lam=dlm
            )

        # In real equilibrium mode, enforce time-reversal symmetry on (Delta_p, lam_x, Gamma_b_xp):
        dDR_l = 2.0 * q0 * bosons._apply_sigma(dlm, axis=0)
        dDR_tot = (dDR + dDR_l).at[1].set(0.0)
        dlm_tot = dlm.at[0].set(0.0)
        dGb_tot = dGb.at[0, 1].set(0.0).at[1, 0].set(0.0)
        return AndersonHolsteinState(
            Delta_R=dDR_tot, Gamma_b=dGb_tot, Gamma_f=dGf, lam=dlm_tot
        )

    def real_time_rhs(self, H: AndersonHolsteinHamiltonian) -> AndersonHolsteinState:
        """Exact coupled real-time TDVP velocity (energy-conserving for constant `H`)."""
        return self._project_tdvp(H, real_time=True)

    def imaginary_time_rhs(
        self, H: AndersonHolsteinHamiltonian, T=None
    ) -> AndersonHolsteinState:
        """Exact coupled imaginary-time TDVP descent velocity (strictly decreases energy)."""
        if T is not None:
            raise NotImplementedError(
                "AndersonHolsteinState currently supports pure-state T=0 imaginary-time TDVP."
            )
        return self._project_tdvp(H, real_time=False)


# ---------------------------------------------------------------------------
# Hamiltonian PyTree: AndersonHolsteinHamiltonian
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonHolsteinHamiltonian:
    r"""Parity-decoupled Anderson–Holstein Hamiltonian (`1904.00932` Eqs. 1–20).

    Mode ordering ($n_{\mathrm{modes}} = 1 + 2L$):

    - index `0`: effective impurity charge/spin fermion $f_\gamma$,
    - indices `1 .. L`: bath spin-down $c_{0 \dots L-1, \downarrow}$,
    - indices `1+L .. 2L`: bath spin-up $c_{0 \dots L-1, \uparrow}$.

    Supports both single-lead (`right_contact = -1`, $V_R = 0$) and two-lead
    junction (`n_left = L_lead`, `left_contact = L_lead - 1`, `right_contact = L_lead`)
    geometries, static-frame comparison (`static_frame = True`), and time-dependent
    lead biases $(\mu_L, \mu_R)$ via `H.with_bias(mu_L, mu_R)`.
    """

    h_bath: Array
    eps_d: Array
    U: Array
    V_L: Array
    V_R: Array
    omega_b: Array
    g: Array
    n_0: Array
    hz: Array
    gamma: Array
    reg: Array
    penalty_lambda: Array
    target_n_up: Array
    target_n_dn: Array
    left_contact: int = field(default=0, metadata={"static": True})
    right_contact: int = field(default=-1, metadata={"static": True})
    n_left: int = field(default=0, metadata={"static": True})
    static_frame: bool = field(default=False, metadata={"static": True})
    real_equilibrium: bool = field(default=False, metadata={"static": True})
    sector = "anderson_holstein"

    @classmethod
    def create(
        cls,
        h_bath: Array,
        *,
        eps_d: float | Array,
        U: float | Array,
        V_L: float | Array,
        V_R: float | Array = 0.0,
        omega_b: float | Array | None = None,
        omega_0: float | Array | None = None,
        g: float | Array = 0.0,
        n_0: float | Array = 2.0,
        hz: float | Array = 0.0,
        gamma: float | Array = 1.0,
        left_contact: int = 0,
        right_contact: int = -1,
        n_left: int = 0,
        static_frame: bool = False,
        real_equilibrium: bool = False,
        reg: float | Array = 1e-7,
        penalty_lambda: float | Array = 0.0,
        target_n_up: float | Array = 0.0,
        target_n_dn: float | Array = 0.0,
    ) -> AndersonHolsteinHamiltonian:
        """Construct an `AndersonHolsteinHamiltonian` with consistent JAX dtypes."""
        if omega_b is None and omega_0 is None:
            wb = 1.0
        elif omega_b is not None and omega_0 is not None:
            raise ValueError("Specify only one of `omega_b` or `omega_0`.")
        else:
            wb = omega_b if omega_b is not None else omega_0

        h = jnp.asarray(h_bath)
        dtype = jnp.result_type(h, eps_d, U, V_L, V_R, wb, g, n_0, hz, gamma, reg, penalty_lambda)
        rdtype = jnp.finfo(dtype).dtype if jnp.issubdtype(dtype, jnp.complexfloating) else dtype
        return cls(
            h_bath=h.astype(dtype),
            eps_d=jnp.asarray(eps_d, dtype=rdtype),
            U=jnp.asarray(U, dtype=rdtype),
            V_L=jnp.asarray(V_L, dtype=rdtype),
            V_R=jnp.asarray(V_R, dtype=rdtype),
            omega_b=jnp.asarray(wb, dtype=rdtype),
            g=jnp.asarray(g, dtype=rdtype),
            n_0=jnp.asarray(n_0, dtype=rdtype),
            hz=jnp.asarray(hz, dtype=rdtype),
            gamma=jnp.asarray(gamma, dtype=rdtype),
            reg=jnp.asarray(reg, dtype=rdtype),
            penalty_lambda=jnp.asarray(penalty_lambda, dtype=rdtype),
            target_n_up=jnp.asarray(target_n_up, dtype=rdtype),
            target_n_dn=jnp.asarray(target_n_dn, dtype=rdtype),
            left_contact=left_contact,
            right_contact=right_contact,
            n_left=n_left,
            static_frame=static_frame,
            real_equilibrium=real_equilibrium,
        )

    @property
    def omega_0(self) -> Array:
        r"""Alias for phonon frequency $\omega_b$ (`omega_b`)."""
        return self.omega_b

    @property
    def complex_frame(self) -> bool:
        return not self.real_equilibrium

    @property
    def n_bath(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def n_modes(self) -> int:
        return 1 + 2 * self.n_bath

    @property
    def has_right_lead(self) -> bool:
        return self.right_contact >= 0

    @property
    def unitary(self) -> AndersonParity:
        return AndersonParity(
            theta_f=jnp.asarray(math.pi, dtype=self.gamma.dtype),
            sector_sign=self.gamma,
        )

    def with_static_frame(self, static_frame: bool = True) -> AndersonHolsteinHamiltonian:
        """Return a copy with moving-frame polaron evolution disabled (`static_frame=True`) or enabled."""
        return replace(self, static_frame=static_frame)

    def with_real_equilibrium(self, real_equilibrium: bool = True) -> AndersonHolsteinHamiltonian:
        """Return a copy configured for fast real-frame equilibrium optimization."""
        return replace(self, real_equilibrium=real_equilibrium)

    def with_bias(
        self, mu_L: float | Array = 0.0, mu_R: float | Array = 0.0
    ) -> AndersonHolsteinHamiltonian:
        r"""JIT-safe copy shifting left-lead diagonal by $-\mu_L$ and right-lead diagonal by $-\mu_R$."""
        L = self.n_bath
        dtype = self.h_bath.dtype
        mu_l = jnp.asarray(mu_L, dtype=dtype)
        mu_r = jnp.asarray(mu_R, dtype=dtype)
        if self.n_left > 0:
            diag_shift = jnp.concatenate(
                [
                    jnp.full(self.n_left, -mu_l, dtype=dtype),
                    jnp.full(L - self.n_left, -mu_r, dtype=dtype),
                ]
            )
        else:
            diag_shift = jnp.full(L, -mu_l, dtype=dtype)
        return replace(self, h_bath=self.h_bath + jnp.diag(diag_shift))

    def with_number_penalty(
        self, state: AndersonHolsteinState, penalty_lambda: float | Array
    ) -> AndersonHolsteinHamiltonian:
        r"""Return a copy with soft restoring penalty around `state`'s exact $(N_\uparrow, N_\downarrow)$."""
        n_up, n_dn = self.spin_numbers(state)
        return replace(
            self,
            penalty_lambda=jnp.asarray(penalty_lambda, dtype=self.gamma.dtype),
            target_n_up=n_up,
            target_n_dn=n_dn,
        )

    def _bath_parity_2pt(
        self, Gamma_m: Array, rows_left: Array, rows_right: Array
    ) -> tuple[Array, Array]:
        L = self.n_bath
        up_idx = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        return fermion_twist.fermion_parity_2pt(
            Gamma_m, up_idx, rows_left, rows_right, is_majorana=True
        )

    def _pf_expect_from_gamma(self, Gamma_f: Array) -> Array:
        r"""Exact $\langle P_z f^\dagger f \rangle_{\mathrm{GS}}$ for horizontal tangent projection $O_P$."""
        n_m = self.n_modes
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        r_fd = _mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype)
        r_f = _mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype)
        _, M_p = self._bath_parity_2pt(Gamma_m, r_fd, r_f)
        return jnp.real(M_p[0, 0])

    def _core_expectations(self, state: AndersonHolsteinState):
        """Evaluate all parity-twisted contact contractions in ONE `fermion_parity_2pt` call."""
        DR, Gb, Gf, lm = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
        n_m = self.n_modes
        L = self.n_bath
        g_sec = self.gamma

        rho = Gf[n_m:, n_m:]
        E_bath = jnp.sum(self.h_bath * (rho[1 : 1 + L, 1 : 1 + L] + rho[1 + L :, 1 + L :]))
        n_f = jnp.real(rho[0, 0])

        cdtype = jnp.result_type(Gf, 1j)
        Gamma_m = fermions.majorana_covariance(Gf)
        j_L = self.left_contact
        i_dn_L = 1 + j_L
        i_up_L = 1 + L + j_L

        rows_r = jnp.concatenate(
            [
                _mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype),
                _mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype),
            ],
            axis=0,
        )

        if self.has_right_lead:
            j_R = self.right_contact
            i_dn_R = 1 + j_R
            i_up_R = 1 + L + j_R
            rows_l = _mode_majorana_rows(
                n_m, (0, i_dn_L, i_dn_R, i_up_L, i_up_R), dagger=True, dtype=cdtype
            )
            p_z, M_p = self._bath_parity_2pt(Gamma_m, rows_l, rows_r)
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
        else:
            rows_l = _mode_majorana_rows(n_m, (0, i_dn_L, i_up_L), dagger=True, dtype=cdtype)
            p_z, M_p = self._bath_parity_2pt(Gamma_m, rows_l, rows_r)
            p_z_nf = M_p[0, 0]

            Z_L = (
                (Gf[n_m + i_up_L, 0] + Gf[n_m + i_up_L, n_m])
                + g_sec * (Gf[n_m + i_dn_L, 0] - Gf[n_m + i_dn_L, n_m])
                - (g_sec * (M_p[2, 1] + M_p[2, 0]) + (M_p[1, 1] + M_p[1, 0]))
            )
            Z_R = jnp.zeros((), dtype=cdtype)

        # Polaron-renormalized molecular parameters (1904.00932 Eqs. 9 & 19, general n_0):
        kappa = self.omega_b * jnp.dot(lm, lm) - 2.0 * self.g * lm[1]
        G_lam = jnp.stack([self.g - self.omega_b * lm[1], self.omega_b * lm[0]])
        eps_tilde = self.eps_d - (2.0 * self.n_0 - 1.0) * kappa
        U_tilde = self.U + 2.0 * kappa

        p_f_re = jnp.real(p_z_nf)
        p_z_re = jnp.real(p_z)
        q0 = (self.n_0 - 1.0) - g_sec * p_f_re

        E_A = (
            self.n_0 * self.n_0 * kappa
            + eps_tilde
            + 0.5 * U_tilde * n_f
            + (eps_tilde + 0.5 * U_tilde) * g_sec * p_f_re
            - self.hz * g_sec * (p_z_re - p_f_re)
        )
        E_phon = (
            0.25 * self.omega_b * (jnp.dot(DR, DR) + jnp.trace(Gb))
            - 0.5 * self.omega_b
            + q0 * jnp.dot(DR, G_lam)
        )

        alpha_fc = 0.5 * jnp.dot(lm, Gb @ lm)
        phase_fc = jnp.dot(DR, lm)
        e_lam_conj = jnp.exp(-1j * phase_fc - alpha_fc)
        E_V = jnp.real(e_lam_conj * (self.V_L * Z_L + self.V_R * Z_R))
        E_tot = jnp.real(E_bath) + E_A + E_phon + E_V

        return E_tot, p_z_re, p_f_re, n_f, q0, e_lam_conj, Z_L, Z_R, rho, alpha_fc

    def energy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact physical variational energy $\langle \Psi_{\mathrm{NGS}} | H | \Psi_{\mathrm{NGS}} \rangle$."""
        E_tot, *_ = self._core_expectations(state)
        return E_tot

    def _effective_energy_and_pf(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Return $(E_{\mathrm{eff}}, \langle P_z f^\dagger f \rangle_{\mathrm{GS}})$ from one `fermion_parity_2pt` evaluation."""
        E_tot, p_z_re, p_f_re, _, _, _, _, _, rho, _ = self._core_expectations(state)
        L = self.n_bath
        n_bath_dn = jnp.real(jnp.trace(rho[1 : 1 + L, 1 : 1 + L]))
        n_bath_up = jnp.real(jnp.trace(rho[1 + L :, 1 + L :]))
        n_up = 0.5 * (1.0 + self.gamma * p_z_re) + n_bath_up
        n_dn = 0.5 * (1.0 - self.gamma * p_z_re) + self.gamma * p_f_re + n_bath_dn
        pen = 0.5 * self.penalty_lambda * (
            (n_up - self.target_n_up) ** 2 + (n_dn - self.target_n_dn) ** 2
        )
        return E_tot + pen, p_f_re

    def _effective_energy(self, state: AndersonHolsteinState) -> Array:
        """Physical energy plus optional soft spin-number restoring penalty."""
        return self._effective_energy_and_pf(state)[0]

    def impurity_occupancy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity electron number $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        return 1.0 + self.gamma * self._pf_expect_from_gamma(state.Gamma_f)

    def double_occupancy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity double occupancy $\langle n_{d\uparrow} n_{d\downarrow} \rangle = \frac{1}{2}\big(\langle f^\dagger f \rangle + \gamma \langle P_z f^\dagger f \rangle\big)$."""
        n_m = self.n_modes
        n_f = jnp.real(state.Gamma_f[n_m, n_m])
        p_f = self._pf_expect_from_gamma(state.Gamma_f)
        return 0.5 * (n_f + self.gamma * p_f)

    def impurity_mz(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity spin polarization $\langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        n_m = self.n_modes
        cdtype = jnp.result_type(state.Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(state.Gamma_f)
        r_fd = _mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype)
        r_f = _mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype)
        p_z, M_p = self._bath_parity_2pt(Gamma_m, r_fd, r_f)
        return self.gamma * jnp.real(p_z - M_p[0, 0])

    def phonon_quadratures(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame phonon quadratures $(\langle x \rangle, \langle p \rangle)^{\mathsf{T}} = \Delta_R - 2(n_0 - \langle n_d \rangle)\sigma\boldsymbol{\lambda}$."""
        p_f = self._pf_expect_from_gamma(state.Gamma_f)
        q0 = (self.n_0 - 1.0) - self.gamma * p_f
        return state.Delta_R - 2.0 * q0 * bosons._apply_sigma(state.lam, axis=0)

    def phonon_displacement(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame phonon displacement $\langle X \rangle = \langle b^\dagger + b \rangle$."""
        return self.phonon_quadratures(state)[0]

    def phonon_momentum(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame phonon momentum $\langle P \rangle = i\langle b^\dagger - b \rangle$."""
        return self.phonon_quadratures(state)[1]

    def phonon_number(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame phonon occupation $\langle b^\dagger b \rangle$ including polaron-cloud fluctuations."""
        n_m = self.n_modes
        p_f = self._pf_expect_from_gamma(state.Gamma_f)
        n_f = jnp.real(state.Gamma_f[n_m, n_m])
        pc2 = jnp.maximum(n_f - p_f * p_f, jnp.asarray(0.0, dtype=state.Delta_R.dtype))
        q0 = (self.n_0 - 1.0) - self.gamma * p_f
        R_lab = state.Delta_R - 2.0 * q0 * bosons._apply_sigma(state.lam, axis=0)
        return (
            0.25 * (jnp.dot(R_lab, R_lab) + jnp.trace(state.Gamma_b))
            - 0.5
            + pc2 * jnp.dot(state.lam, state.lam)
        )

    def lead_occupations(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Return $(\langle N_L \rangle, \langle N_R \rangle)$, the total electron numbers in the left and right leads."""
        n_m = self.n_modes
        L = self.n_bath
        rho = state.Gamma_f[n_m:, n_m:]
        n_site = jnp.real(jnp.diagonal(rho[1 : 1 + L, 1 : 1 + L]) + jnp.diagonal(rho[1 + L :, 1 + L :]))
        if self.n_left > 0:
            return jnp.sum(n_site[: self.n_left]), jnp.sum(n_site[self.n_left :])
        return jnp.sum(n_site), jnp.zeros((), dtype=n_site.dtype)

    def spin_numbers(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Exact total spin-resolved electron numbers $(\langle N_\uparrow \rangle, \langle N_\downarrow \rangle)$ (`1904.00932` Eq. 51)."""
        n_m = self.n_modes
        L = self.n_bath
        rho = state.Gamma_f[n_m:, n_m:]
        cdtype = jnp.result_type(state.Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(state.Gamma_f)
        r_fd = _mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype)
        r_f = _mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype)
        p_z, M_p = self._bath_parity_2pt(Gamma_m, r_fd, r_f)
        p_z_re, p_f_re = jnp.real(p_z), jnp.real(M_p[0, 0])
        n_bath_dn = jnp.real(jnp.trace(rho[1 : 1 + L, 1 : 1 + L]))
        n_bath_up = jnp.real(jnp.trace(rho[1 + L :, 1 + L :]))
        n_up = 0.5 * (1.0 + self.gamma * p_z_re) + n_bath_up
        n_dn = 0.5 * (1.0 - self.gamma * p_z_re) + self.gamma * p_f_re + n_bath_dn
        return n_up, n_dn

    def total_electron_number(self, state: AndersonHolsteinState) -> Array:
        r"""Exact total electron number $\langle N_{\mathrm{tot}} \rangle = \langle n_d \rangle + \langle N_L \rangle + \langle N_R \rangle$."""
        N_L, N_R = self.lead_occupations(state)
        return self.impurity_occupancy(state) + N_L + N_R

    def lead_currents(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Exact lab-frame particle currents $(I_L, I_R)$ flowing from left to right.

        Defined as $I_L = -d\langle N_L \rangle / dt$ (electrons per unit time leaving the left lead
        toward the molecule) and $I_R = +d\langle N_R \rangle / dt$ (electrons per unit time entering
        the right lead from the molecule), satisfying continuity $I_L - I_R = d\langle n_d \rangle / dt$.
        """
        _, _, _, _, _, e_lam_conj, Z_L, Z_R, _, _ = self._core_expectations(state)
        I_L = -self.V_L * jnp.imag(e_lam_conj * Z_L)
        I_R = +self.V_R * jnp.imag(e_lam_conj * Z_R)
        return I_L, I_R

    def current(self, state: AndersonHolsteinState) -> Array:
        r"""Symmetrized L $\to$ R particle current $\frac{1}{2}(I_L + I_R)$ (or $I_L$ for a single lead)."""
        I_L, I_R = self.lead_currents(state)
        return 0.5 * (I_L + I_R) if self.has_right_lead else I_L

    def effective_parameters(self, state: AndersonHolsteinState) -> dict[str, Array]:
        r"""Return polaron-renormalized $\tilde{\varepsilon}_d$, $\tilde{U}$, Franck–Condon factor, $\alpha$, and $V_{\mathrm{eff},L/R}$."""
        lm = state.lam
        kappa = self.omega_b * jnp.dot(lm, lm) - 2.0 * self.g * lm[1]
        alpha = jnp.dot(lm, state.Gamma_b @ lm)
        fc = jnp.exp(-0.5 * alpha)
        return {
            "eps_tilde": self.eps_d - (2.0 * self.n_0 - 1.0) * kappa,
            "U_tilde": self.U + 2.0 * kappa,
            "alpha": alpha,
            "fc_factor": fc,
            "V_eff_L": self.V_L * fc,
            "V_eff_R": self.V_R * fc,
        }

    def observables(self, state: AndersonHolsteinState) -> AndersonHolsteinObservables:
        """Compute all physical laboratory-frame observables in one parity-kernel pass."""
        E_tot, p_z_re, p_f_re, n_f, q0, e_lam_conj, Z_L, Z_R, rho, alpha_fc = (
            self._core_expectations(state)
        )
        L = self.n_bath
        n_d = 1.0 + self.gamma * p_f_re
        docc = 0.5 * (n_f + self.gamma * p_f_re)
        m_z = self.gamma * (p_z_re - p_f_re)
        R_lab = state.Delta_R - 2.0 * q0 * bosons._apply_sigma(state.lam, axis=0)
        pc2 = jnp.maximum(n_f - p_f_re * p_f_re, jnp.asarray(0.0, dtype=state.Delta_R.dtype))
        n_b = (
            0.25 * (jnp.dot(R_lab, R_lab) + jnp.trace(state.Gamma_b))
            - 0.5
            + pc2 * jnp.dot(state.lam, state.lam)
        )
        I_L = -self.V_L * jnp.imag(e_lam_conj * Z_L)
        I_R = +self.V_R * jnp.imag(e_lam_conj * Z_R)
        n_site = jnp.real(jnp.diagonal(rho[1 : 1 + L, 1 : 1 + L]) + jnp.diagonal(rho[1 + L :, 1 + L :]))
        if self.n_left > 0:
            N_L = jnp.sum(n_site[: self.n_left])
            N_R = jnp.sum(n_site[self.n_left :])
        else:
            N_L = jnp.sum(n_site)
            N_R = jnp.zeros((), dtype=n_site.dtype)
        return AndersonHolsteinObservables(
            energy=E_tot,
            n_d=n_d,
            docc=docc,
            m_z=m_z,
            x=R_lab[0],
            p=R_lab[1],
            n_b=n_b,
            I_L=I_L,
            I_R=I_R,
            N_L=N_L,
            N_R=N_R,
            N_tot=n_d + N_L + N_R,
            lam_x=state.lam[0],
            lam_p=state.lam[1],
            fc_factor=jnp.exp(-alpha_fc),
        )


# ---------------------------------------------------------------------------
# Lattice / Junction Builders & Pulse Profiles (`1904.00932`)
# ---------------------------------------------------------------------------


def anderson_holstein_chain(
    N_bath: int,
    eps_d: float,
    U: float,
    V: float,
    *,
    omega_b: float = 1.0,
    g: float = 0.0,
    t_0: float = 1.0,
    mu: float = 0.0,
    n_0: float = 2.0,
    hz: float = 0.0,
    gamma: float = 1.0,
    two_leads_folded: bool = False,
    static_frame: bool = False,
) -> AndersonHolsteinHamiltonian:
    r"""Single 1D OBC bath of `N_bath` sites coupled at site 0 to an Anderson–Holstein impurity.

    When `two_leads_folded=True`, maps two symmetric equilibrium leads ($\mu_L = \mu_R = \mu$)
    onto the single coupled even channel with $V_{\mathrm{eff}} = \sqrt{2}\,V$. At $g = 0$, matches
    `kondo_parity.anderson_chain` to machine precision.
    """
    h = lattice.open_chain_hopping(N_bath, t=t_0) - mu * jnp.eye(N_bath, dtype=jnp.float64)
    V_eff = math.sqrt(2.0) * V if two_leads_folded else V
    return AndersonHolsteinHamiltonian.create(
        h,
        eps_d=eps_d,
        U=U,
        V_L=V_eff,
        V_R=0.0,
        omega_b=omega_b,
        g=g,
        n_0=n_0,
        hz=hz,
        gamma=gamma,
        left_contact=0,
        right_contact=-1,
        n_left=0,
        static_frame=static_frame,
    )


def anderson_holstein_two_leads(
    L_lead: int,
    eps_d: float,
    U: float,
    V_L: float,
    V_R: float | None = None,
    *,
    omega_b: float = 1.0,
    g: float = 0.0,
    t_0: float = 1.0,
    mu_L: float = 0.0,
    mu_R: float = 0.0,
    n_0: float = 2.0,
    hz: float = 0.0,
    gamma: float = 1.0,
    static_frame: bool = False,
) -> AndersonHolsteinHamiltonian:
    """Two-lead 1D OBC Anderson–Holstein molecular junction (`1904.00932` Eqs. 1–4).

    Left lead occupies sites `0 .. L_lead - 1` (contact at `L_lead - 1`);
    right lead occupies sites `L_lead .. 2*L_lead - 1` (contact at `L_lead`).
    """
    if L_lead < 1:
        raise ValueError("L_lead must be >= 1.")
    v_right = V_L if V_R is None else V_R
    N = 2 * L_lead
    h = np.zeros((N, N), dtype=np.float64)
    for j in range(L_lead):
        h[j, j] = -mu_L
    for j in range(L_lead - 1):
        h[j, j + 1] = h[j + 1, j] = -t_0
    for j in range(L_lead, N):
        h[j, j] = -mu_R
    for j in range(L_lead, N - 1):
        h[j, j + 1] = h[j + 1, j] = -t_0
    return AndersonHolsteinHamiltonian.create(
        jnp.asarray(h),
        eps_d=eps_d,
        U=U,
        V_L=V_L,
        V_R=v_right,
        omega_b=omega_b,
        g=g,
        n_0=n_0,
        hz=hz,
        gamma=gamma,
        left_contact=L_lead - 1,
        right_contact=L_lead,
        n_left=L_lead,
        static_frame=static_frame,
    )


def thz_voltage_pulse(
    t: float | Array,
    *,
    V0: float,
    t_c: float = 5.0,
    alpha: float = 1.0,
    omega_d: float = 1.0,
) -> Array:
    r"""Single-cycle THz bias pulse $V_e(t) = -V_0 \exp\!\big(-\alpha^2 (t - t_c)^2\big) \sin\!\big(\omega_d (t - t_c)\big)$ (`1904.00932` Eq. 54)."""
    dt_c = jnp.asarray(t) - t_c
    return -V0 * jnp.exp(-(alpha * alpha) * (dt_c * dt_c)) * jnp.sin(omega_d * dt_c)


def anderson_holstein_seed(
    H: AndersonHolsteinHamiltonian,
    *,
    f_occ: float = 1.0,
    lam_init: Array | tuple[float, float] | None = None,
    mix_eps: float = 0.04,
    complex_state: bool = False,
) -> AndersonHolsteinState:
    r"""Clean pure `AndersonHolsteinState` initial seed in the physical spin-singlet parity sector.

    - For even-length leads (`n_left` even) or a single chain of even length, the
      doubly occupied ($n_d \approx 2$), empty ($n_d \approx 0$), and Kondo singlet ($n_d \approx 1$)
      branches share the odd reduced fermion parity ($n_f + N_{\mathrm{bath}}$ odd) and $\gamma = +1$.
    - For an odd-length single chain with `f_occ < 0.5`, populates the zero-energy
      Fermi-level bath mode in the exact spin singlet $(c^\dagger_{k_F\downarrow} - c^\dagger_{k_F\uparrow}) / \sqrt{2}$.
    - Phonon starts in vacuum $\Gamma_b = I_2$ with $\Delta_R = \mathbf{0}$ and polaron parameter
      `lam_init` (defaults to $(0, \frac{g}{2\omega_b})$ when the moving frame is active, or
      $(0, 0)$ when `H.static_frame=True`).
    """
    h_np = np.asarray(H.h_bath, dtype=np.float64)
    L = h_np.shape[0]
    n_m = 1 + 2 * L
    gamma = float(H.gamma)
    contacts = (H.left_contact, H.right_contact) if H.has_right_lead else (H.left_contact,)

    if f_occ < 0.5 and (not H.has_right_lead) and (L % 2 == 1):
        _, U_b = np.linalg.eigh(0.5 * (h_np + h_np.T))
        n_pair = L // 2
        C_pair = U_b[:, :n_pair] @ U_b[:, :n_pair].T
        v_f = U_b[:, n_pair]
        P_f = np.outer(v_f, v_f)
        C_full = np.zeros((n_m, n_m), dtype=np.float64)
        C_full[1 : 1 + L, 1 : 1 + L] = C_pair + 0.5 * P_f
        C_full[1 + L :, 1 + L :] = C_pair + 0.5 * P_f
        C_full[1 : 1 + L, 1 + L :] = -0.5 * P_f
        C_full[1 + L :, 1 : 1 + L] = -0.5 * P_f
        G_f = np.asarray(fermions.normal_covariance(jnp.asarray(C_full)))
        K = np.zeros((2 * n_m, 2 * n_m), dtype=np.float64)
        j0 = H.left_contact
        K[0, 1 + L + j0] = mix_eps
        K[1 + L + j0, 0] = -mix_eps
        K[n_m, n_m + 1 + L + j0] = -mix_eps
        K[n_m + 1 + L + j0, n_m] = mix_eps
        K[0, n_m + 1 + j0] = gamma * mix_eps
        K[n_m + 1 + j0, 0] = -gamma * mix_eps
        K[n_m, 1 + j0] = -gamma * mix_eps
        K[1 + j0, n_m] = gamma * mix_eps
        I2 = np.eye(2 * n_m, dtype=np.float64)
        U_rot = np.linalg.solve(I2 - 0.5 * K, I2 + 0.5 * K)
        Gamma_f = jnp.asarray(U_rot @ G_f @ U_rot.T)
    else:
        H_sp = np.zeros((n_m, n_m), dtype=np.float64)
        H_sp[0, 0] = -0.5 if f_occ >= 0.5 else 0.5
        H_sp[1 : 1 + L, 1 : 1 + L] = h_np
        H_sp[1 + L :, 1 + L :] = h_np
        D = np.zeros((n_m, n_m), dtype=np.float64)
        for j_c in contacts:
            H_sp[0, 1 + L + j_c] = H_sp[1 + L + j_c, 0] = mix_eps
            H_sp[0, 1 + j_c] = H_sp[1 + j_c, 0] = -gamma * mix_eps
            D[0, 1 + L + j_c] = mix_eps
            D[1 + L + j_c, 0] = -mix_eps
            D[0, 1 + j_c] = gamma * mix_eps
            D[1 + j_c, 0] = -gamma * mix_eps
        # Break any exact zero-energy bath degeneracy symmetrically across leads for odd L_lead:
        if H.has_right_lead and (H.n_left % 2 == 1):
            # Tiny symmetric bath-even/odd splitting keeps L-R symmetry exact while fixing parity
            j_l, j_r = H.left_contact, H.right_contact
            H_sp[1 + j_l, 1 + j_r] = H_sp[1 + j_r, 1 + j_l] = -1e-3
            H_sp[1 + L + j_l, 1 + L + j_r] = H_sp[1 + L + j_r, 1 + L + j_l] = -1e-3
        h_f = np.block([[H_sp, D], [D.T, -H_sp.T]])
        Gamma_f = FermionGaussian.ground_state_bdg(jnp.asarray(h_f)).Gamma_f

    if complex_state:
        Gamma_f = Gamma_f.astype(jnp.complex128)

    if lam_init is None:
        lam_p0 = 0.0 if H.static_frame else 0.5 * float(H.g) / max(float(H.omega_b), 1e-12)
        lam = jnp.array([0.0, lam_p0], dtype=jnp.float64)
    else:
        lam = jnp.asarray(lam_init, dtype=jnp.float64)

    return AndersonHolsteinState(
        Delta_R=jnp.zeros(2, dtype=jnp.float64),
        Gamma_b=jnp.eye(2, dtype=jnp.float64),
        Gamma_f=Gamma_f,
        lam=lam,
    )


def anderson_holstein_empty_seed(
    H: AndersonHolsteinHamiltonian,
    *,
    lam_init: Array | tuple[float, float] | None = None,
    mix_eps: float = 0.04,
    complex_state: bool = False,
) -> AndersonHolsteinState:
    r"""Build an empty-dot ($n_d \approx 0$) pure seed in the same odd-reduced-parity $\gamma = +1$ sector.

    Shifts bath filling by one spin-degenerate level so $P_z = -1$ with $n_f = 1$
    (giving $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle \approx 0$),
    and initializes the polaron-frame phonon displacement at
    $\Delta_x = -2 n_0 (g / \omega_b - \lambda_p)$ with $\Gamma_b = I_2$.
    """
    h_np = np.asarray(H.h_bath, dtype=np.float64)
    L = h_np.shape[0]
    n_m = 1 + 2 * L
    gamma = float(H.gamma)

    evals = np.linalg.eigvalsh(0.5 * (h_np + h_np.T))
    pos = evals[evals > 1e-12]
    shift = (
        float(pos[0] + 0.5 * (pos[1] - pos[0]))
        if len(pos) >= 2
        else (float(pos[0]) + 0.1 if len(pos) == 1 else 0.1)
    )

    H_sp = np.zeros((n_m, n_m), dtype=np.float64)
    H_sp[0, 0] = -0.5  # f occupied (n_f = 1)
    # Shift bath spin-up by -shift so N_{up,bath} increases by +1 (flipping P_z = -1 -> n_d = 0)
    H_sp[1 : 1 + L, 1 : 1 + L] = h_np - shift * np.eye(L)
    H_sp[1 + L :, 1 + L :] = h_np - shift * np.eye(L)
    D = np.zeros((n_m, n_m), dtype=np.float64)
    contacts = (H.left_contact, H.right_contact) if H.has_right_lead else (H.left_contact,)
    for j_c in contacts:
        H_sp[0, 1 + L + j_c] = H_sp[1 + L + j_c, 0] = mix_eps
        H_sp[0, 1 + j_c] = H_sp[1 + j_c, 0] = -gamma * mix_eps
        D[0, 1 + L + j_c] = mix_eps
        D[1 + L + j_c, 0] = -mix_eps
        D[0, 1 + j_c] = gamma * mix_eps
        D[1 + j_c, 0] = -gamma * mix_eps
    h_f = np.block([[H_sp, D], [D.T, -H_sp.T]])
    Gamma_f = FermionGaussian.ground_state_bdg(jnp.asarray(h_f)).Gamma_f
    if complex_state:
        Gamma_f = Gamma_f.astype(jnp.complex128)

    g_val, wb = float(H.g), float(H.omega_b)
    if lam_init is None:
        lam_p0 = 0.0 if H.static_frame else 0.4 * g_val / max(wb, 1e-12)
        lam = jnp.array([0.0, lam_p0], dtype=jnp.float64)
    else:
        lam = jnp.asarray(lam_init, dtype=jnp.float64)
    q0_est = float(H.n_0)
    dx_init = -2.0 * q0_est * (g_val / max(wb, 1e-12) - float(lam[1]))
    return AndersonHolsteinState(
        Delta_R=jnp.array([dx_init, 0.0], dtype=jnp.float64),
        Gamma_b=jnp.eye(2, dtype=jnp.float64),
        Gamma_f=Gamma_f,
        lam=lam,
    )


# ---------------------------------------------------------------------------
# Ground-State Optimization (Riemannian Cayley-BB & RK4 Imaginary-Time TDVP)
# ---------------------------------------------------------------------------


def _state_retract_step(
    state: AndersonHolsteinState, tangent: AndersonHolsteinState, alpha: Array
) -> AndersonHolsteinState:
    r"""Exact manifold-preserving retraction step along `tangent` by step size $\alpha$."""
    return AndersonHolsteinState(
        Delta_R=state.Delta_R + alpha * tangent.Delta_R,
        Gamma_b=_symplectic_step_boson(state.Gamma_b, tangent.Gamma_b, alpha),
        Gamma_f=_cayley_step_fermion(state.Gamma_f, tangent.Gamma_f, alpha),
        lam=state.lam + alpha * tangent.lam,
    )


def _state_inner(a: AndersonHolsteinState, b: AndersonHolsteinState) -> Array:
    """Real Frobenius inner product on tangent PyTrees."""
    return (
        jnp.dot(a.Delta_R, b.Delta_R)
        + jnp.sum(a.Gamma_b * b.Gamma_b)
        + jnp.real(jnp.sum(a.Gamma_f.conj() * b.Gamma_f))
        + jnp.dot(a.lam, b.lam)
    )


@jax.jit(static_argnames=("history_window",))
def _solve_riemannian_bb_jit(
    H: AndersonHolsteinHamiltonian,
    state0: AndersonHolsteinState,
    tol: float,
    max_steps: int,
    alpha0: float,
    *,
    history_window: int = 8,
) -> tuple[AndersonHolsteinState, Array, Array]:
    """Compiled non-monotone Barzilai–Borwein Riemannian imaginary-time descent."""
    dtype = state0.Delta_R.dtype
    E0 = H._effective_energy(state0)
    v0 = state0.imaginary_time_rhs(H)
    res0 = dynamics.max_abs(v0)
    hist0 = jnp.full((history_window,), E0, dtype=dtype)

    def cond(carry):
        _, _, _, _, step, res, _ = carry
        return (step < max_steps) & (res > tol)

    def body(carry):
        st, E_cur, v_cur, alpha, step, _, hist = carry
        E_ref = jnp.max(hist)
        v_norm2 = _state_inner(v_cur, v_cur)

        # Armijo backtracking along exact manifold retraction (reject non-finite trials):
        def ls_cond(ls_carry):
            _, E_try, a_try, tries = ls_carry
            bad = (~jnp.isfinite(E_try)) | (E_try > E_ref - 1e-4 * a_try * v_norm2)
            return (tries < 14) & bad & (a_try > 1e-6)

        def ls_body(ls_carry):
            _, _, a_try, tries = ls_carry
            a_next = 0.5 * a_try
            st_next = _state_retract_step(st, v_cur, a_next)
            return st_next, H._effective_energy(st_next), a_next, tries + 1

        st_try = _state_retract_step(st, v_cur, alpha)
        E_try = H._effective_energy(st_try)
        st_new, E_new, a_acc, _ = jax.lax.while_loop(
            ls_cond, ls_body, (st_try, E_try, alpha, jnp.asarray(0, dtype=jnp.int32))
        )

        v_new = st_new.imaginary_time_rhs(H)
        res_new = dynamics.max_abs(v_new)

        # Barzilai–Borwein step size estimate from s = st_new - st, y = -(v_new - v_cur):
        s = jax.tree.map(lambda a, b: a - b, st_new, st)
        y = jax.tree.map(lambda a, b: b - a, v_new, v_cur)
        sy = _state_inner(s, y)
        ss = _state_inner(s, s)
        yy = _state_inner(y, y)
        a_bb1 = ss / jnp.maximum(sy, jnp.asarray(1e-16, dtype=dtype))
        a_bb2 = sy / jnp.maximum(yy, jnp.asarray(1e-16, dtype=dtype))
        a_bb = jnp.where((step % 2) == 0, a_bb1, a_bb2)
        a_next = jnp.where(
            sy > 1e-14,
            jnp.clip(a_bb, jnp.asarray(1e-3, dtype=dtype), jnp.asarray(12.0, dtype=dtype)),
            jnp.clip(1.5 * a_acc, jnp.asarray(1e-3, dtype=dtype), jnp.asarray(4.0, dtype=dtype)),
        )
        hist_new = jnp.roll(hist, -1).at[-1].set(E_new)
        return (st_new, E_new, v_new, a_next, step + 1, res_new, hist_new)

    init_carry = (
        state0,
        E0,
        v0,
        jnp.asarray(alpha0, dtype=dtype),
        jnp.asarray(0, dtype=jnp.int32),
        res0,
        hist0,
    )
    st_f, _, _, _, steps_f, res_f, _ = jax.lax.while_loop(cond, body, init_carry)
    return st_f.retract(), steps_f, res_f


@jax.jit
def _solve_rk4_it_jit(
    H: AndersonHolsteinHamiltonian,
    state0: AndersonHolsteinState,
    dt: float,
    tol: float,
    max_steps: int,
    retract_every: int,
) -> tuple[AndersonHolsteinState, Array, Array]:
    """Compiled RK4 imaginary-time TDVP flow with periodic manifold retraction."""
    rhs = AndersonHolsteinState.imaginary_time_rhs
    k0 = rhs(state0, H)
    res0 = dynamics.max_abs(k0)

    def cond(carry):
        _, _, step, res = carry
        return (step < max_steps) & (res > tol)

    def body(carry):
        st, k1, step, _ = carry
        st_new = dynamics.rk4_step(rhs, st, dt, H, k1=k1)
        next_step = step + 1
        do_retract = (retract_every > 0) & ((next_step % retract_every) == 0)
        st_new = jax.lax.cond(do_retract, lambda x: x.retract(), lambda x: x, st_new)
        k_next = rhs(st_new, H)
        return (st_new, k_next, next_step, dynamics.max_abs(k_next))

    st_f, _, steps_f, res_f = jax.lax.while_loop(
        cond, body, (state0, k0, jnp.asarray(0, dtype=jnp.int32), res0)
    )
    return st_f.retract(), steps_f, res_f


def solve_anderson_holstein_ground(
    H: AndersonHolsteinHamiltonian,
    init: AndersonHolsteinState,
    *,
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 1200,
    method: str = "riemannian_bb",
    retract_every: int = 50,
    real_equilibrium: bool | None = None,
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint[AndersonHolsteinState]:
    r"""Relax `init` to a variational ground state of `H` via coupled imaginary-time TDVP.

    **Methods:**

    - `"riemannian_bb"` (default): Barzilai–Borwein adaptive descent along exact
      manifold retractions (Cayley on $\Gamma_f$, symplectic on $\Gamma_b$) using the
      exact coupled `imaginary_time_rhs` vector field.
    - `"rk4"`: fixed-step RK4 imaginary-time TDVP flow with periodic retraction.

    When `H` and `init` are real time-reversal symmetric ($\Delta_p = 0$, $\lambda_x = 0$,
    $(\Gamma_b)_{xp} = 0$, real $\Gamma_f$), automatically uses `real_equilibrium=True` to
    unlock the $O(m^3)$ real SVD fast path in `fermion_parity_2pt`.
    """
    if real_equilibrium is None:
        is_real = (
            not jnp.iscomplexobj(init.Gamma_f)
            and not any(jnp.iscomplexobj(x) for x in jax.tree.leaves(H))
            and abs(float(init.Delta_R[1])) < 1e-14
            and abs(float(init.lam[0])) < 1e-14
            and abs(float(init.Gamma_b[0, 1])) < 1e-14
        )
    else:
        is_real = real_equilibrium

    H_run = H.with_real_equilibrium(is_real)
    state0 = init.evolution_state(H_run, real_time=False)

    if method == "riemannian_bb":
        st_f, steps_f, res_f = _solve_riemannian_bb_jit(
            H_run, state0, tol, max_steps, max(dt, 0.25)
        )
    elif method == "rk4":
        st_f, steps_f, res_f = _solve_rk4_it_jit(
            H_run, state0, dt, tol, max_steps, retract_every
        )
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'riemannian_bb' or 'rk4'.")

    steps_i, res_val = jax.device_get((steps_f, res_f))
    if raise_on_unconverged and float(res_val) > tol:
        raise RuntimeError(
            f"solve_anderson_holstein_ground({method}) did not reach tol={tol:.3g} "
            f"in {int(steps_i)} steps (residual={float(res_val):.3g})."
        )
    return driver.StationaryPoint(st_f, int(steps_i), float(res_val))


def solve_anderson_holstein_best_ground(
    H: AndersonHolsteinHamiltonian,
    *,
    lam_init: Array | tuple[float, float] | None = None,
    branch: str = "occ",
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 600,
    method: str = "riemannian_bb",
    mix_eps: float = 0.04,
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint[AndersonHolsteinState]:
    r"""Relax occupied (`'occ'`), empty (`'empty'`), or `'both'` charge branches and return the lowest-energy state.

    Across the first-order Anderson–Holstein polaron crossover ($n_d \approx 2 \leftrightarrow n_d \approx 0$),
    both branches coexist as local variational minima in the same parity sector;
    `branch="both"` relaxes both seeds and selects the lower variational energy.
    """
    if branch not in ("occ", "empty", "both"):
        raise ValueError(f"Unknown branch {branch!r}; expected 'occ', 'empty', or 'both'.")
    if branch == "occ":
        seed = anderson_holstein_seed(H, f_occ=1.0, lam_init=lam_init, mix_eps=mix_eps)
        return solve_anderson_holstein_ground(
            H,
            seed,
            dt=dt,
            tol=tol,
            max_steps=max_steps,
            method=method,
            raise_on_unconverged=raise_on_unconverged,
        )
    if branch == "empty":
        seed = anderson_holstein_empty_seed(H, lam_init=lam_init, mix_eps=mix_eps)
        return solve_anderson_holstein_ground(
            H,
            seed,
            dt=dt,
            tol=tol,
            max_steps=max_steps,
            method=method,
            raise_on_unconverged=raise_on_unconverged,
        )
    res_occ = solve_anderson_holstein_ground(
        H,
        anderson_holstein_seed(H, f_occ=1.0, lam_init=lam_init, mix_eps=mix_eps),
        dt=dt,
        tol=tol,
        max_steps=max_steps,
        method=method,
        raise_on_unconverged=raise_on_unconverged,
    )
    res_emp = solve_anderson_holstein_ground(
        H,
        anderson_holstein_empty_seed(H, lam_init=lam_init, mix_eps=mix_eps),
        dt=dt,
        tol=tol,
        max_steps=max_steps,
        method=method,
        raise_on_unconverged=raise_on_unconverged,
    )
    return res_emp if float(H.energy(res_emp.state)) < float(H.energy(res_occ.state)) else res_occ


# ---------------------------------------------------------------------------
# Real-Time Evolution (Constant Bias & Time-Dependent Voltage Cycles)
# ---------------------------------------------------------------------------


def _cumulative_trapezoid(y: Array, dt: float) -> Array:
    r"""Exact cumulative trapezoidal integral $Q(t_k) = \int_0^{t_k} y(t)\,dt$."""
    if y.shape[0] <= 1:
        return jnp.zeros_like(y)
    increments = 0.5 * dt * (y[:-1] + y[1:])
    return jnp.concatenate([jnp.zeros((1,), dtype=y.dtype), jnp.cumsum(increments)])


@jax.jit(static_argnames=("n_samples", "stride", "retract_every", "integrator"))
def _evolve_autonomous_scan(
    H_rt: AndersonHolsteinHamiltonian,
    st0: AndersonHolsteinState,
    dt: float,
    *,
    n_samples: int,
    stride: int,
    retract_every: int,
    integrator: str,
):
    rhs = AndersonHolsteinState.real_time_rhs
    zero = jnp.zeros((), dtype=st0.Delta_R.dtype)

    def _step(st: AndersonHolsteinState) -> AndersonHolsteinState:
        if integrator == "rk4":
            return dynamics.rk4_step(rhs, st, dt, H_rt)
        if integrator == "midpoint":
            return dynamics.midpoint_step(rhs, st, dt, H_rt)
        return dynamics.gl4_step(rhs, st, dt, H_rt)

    def _outer(st: AndersonHolsteinState, sample_idx: Array):
        t_s = sample_idx * (stride * dt)
        obs_s = H_rt.observables(st)
        st_next = jax.lax.fori_loop(0, stride, lambda _i, cur: _step(cur), st)
        if retract_every > 0:
            do_ret = ((sample_idx + 1) % retract_every) == 0
            st_next = jax.lax.cond(do_ret, lambda x: x.retract(), lambda x: x, st_next)
        return st_next, (t_s, zero, obs_s)

    st_end, (t_arr, vb_arr, obs_arr) = jax.lax.scan(
        _outer, st0, jnp.arange(n_samples, dtype=jnp.int32)
    )
    t_last = jnp.asarray(n_samples * stride * dt, dtype=st0.Delta_R.dtype)
    obs_last = H_rt.observables(st_end)
    t_full = jnp.concatenate([t_arr, t_last[None]])
    vb_full = jnp.concatenate([vb_arr, zero[None]])
    obs_full = jax.tree.map(lambda seq, last: jnp.concatenate([seq, last[None]]), obs_arr, obs_last)
    return st_end, t_full, vb_full, obs_full


@jax.jit(static_argnames=("n_samples", "stride", "retract_every", "bias_mode", "V_bias_fn"))
def _evolve_driven_scan(
    H_rt: AndersonHolsteinHamiltonian,
    st0: AndersonHolsteinState,
    dt: float,
    *,
    n_samples: int,
    stride: int,
    retract_every: int,
    bias_mode: str,
    V_bias_fn: Callable[[Array], Array],
):
    dtype = st0.Delta_R.dtype

    def _H_at(t: Array) -> tuple[AndersonHolsteinHamiltonian, Array]:
        vb = jnp.asarray(V_bias_fn(t), dtype=dtype)
        if bias_mode == "right":
            return H_rt.with_bias(0.0, vb), vb
        return H_rt.with_bias(-0.5 * vb, 0.5 * vb), vb

    def _rk4_nonauto(st: AndersonHolsteinState, t: Array) -> AndersonHolsteinState:
        H1, _ = _H_at(t)
        k1 = st.real_time_rhs(H1)
        H2, _ = _H_at(t + 0.5 * dt)
        k2 = jax.tree.map(lambda y, d: y + 0.5 * dt * d, st, k1).real_time_rhs(H2)
        k3 = jax.tree.map(lambda y, d: y + 0.5 * dt * d, st, k2).real_time_rhs(H2)
        H4, _ = _H_at(t + dt)
        k4 = jax.tree.map(lambda y, d: y + dt * d, st, k3).real_time_rhs(H4)
        return jax.tree.map(
            lambda y, a, b, c, d: y + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d),
            st,
            k1,
            k2,
            k3,
            k4,
        )

    def _outer(st: AndersonHolsteinState, sample_idx: Array):
        t_s = sample_idx * (stride * dt)
        H_s, vb_s = _H_at(t_s)
        obs_s = H_s.observables(st)
        st_next = jax.lax.fori_loop(0, stride, lambda i, cur: _rk4_nonauto(cur, t_s + i * dt), st)
        if retract_every > 0:
            do_ret = ((sample_idx + 1) % retract_every) == 0
            st_next = jax.lax.cond(do_ret, lambda x: x.retract(), lambda x: x, st_next)
        return st_next, (t_s, vb_s, obs_s)

    st_end, (t_arr, vb_arr, obs_arr) = jax.lax.scan(
        _outer, st0, jnp.arange(n_samples, dtype=jnp.int32)
    )
    t_last = jnp.asarray(n_samples * stride * dt, dtype=dtype)
    H_last, vb_last = _H_at(t_last)
    obs_last = H_last.observables(st_end)
    t_full = jnp.concatenate([t_arr, t_last[None]])
    vb_full = jnp.concatenate([vb_arr, vb_last[None]])
    obs_full = jax.tree.map(lambda seq, last: jnp.concatenate([seq, last[None]]), obs_arr, obs_last)
    return st_end, t_full, vb_full, obs_full


def evolve_anderson_holstein(
    H0: AndersonHolsteinHamiltonian,
    state0: AndersonHolsteinState,
    *,
    dt: float,
    n_steps: int,
    V_bias_fn: Callable[[Array], Array] | None = None,
    bias_mode: str = "right",
    stride: int = 1,
    retract_every: int = 0,
    integrator: str = "rk4",
) -> AndersonHolsteinTrajectory:
    r"""Real-time TDVP evolution under constant or time-dependent lead bias $V_{\mathrm{bias}}(t)$.

    Parameters
    ----------
    H0 : AndersonHolsteinHamiltonian
        Base Hamiltonian at $V_{\mathrm{bias}} = 0$.
    state0 : AndersonHolsteinState
        Initial variational state (automatically promoted to `complex128`).
    dt : float
        Real-time integration step $\Delta t$.
    n_steps : int
        Total number of integration steps ($t_{\max} = n_{\mathrm{steps}}\,\Delta t$).
    V_bias_fn : callable or None, optional
        Pure-JAX callable $t \mapsto V_{\mathrm{bias}}(t)$. Pass a stable callable
        (e.g. `functools.partial(thz_voltage_pulse, ...)`) to reuse compiled XLA kernels
        across parameter sweeps. If `None`, evolves under constant `H0`.
    bias_mode : str, optional
        `"right"` applies $\mu_L = 0, \mu_R = V_{\mathrm{bias}}(t)$ (`1904.00932` Eq. 4);
        `"symmetric"` applies $\mu_L = -\tfrac{1}{2} V_{\mathrm{bias}}(t), \mu_R = +\tfrac{1}{2} V_{\mathrm{bias}}(t)$.
    stride : int, optional
        Record observables every `stride` steps (`n_steps` must be divisible by `stride`).
    retract_every : int, optional
        Optional manifold re-projection period in macro-steps (`0` disables).
    integrator : str, optional
        `"rk4"` (supports both autonomous and time-dependent `V_bias_fn`), or
        `"midpoint"` / `"gl4"` (symplectic integrators for constant `H0`).
    """
    if stride < 1 or n_steps < 0 or (n_steps % stride) != 0:
        raise ValueError("n_steps must be a nonnegative multiple of positive stride.")
    if bias_mode not in ("right", "symmetric"):
        raise ValueError(f"Unknown bias_mode {bias_mode!r}; expected 'right' or 'symmetric'.")
    if V_bias_fn is not None and integrator != "rk4":
        raise ValueError("Time-dependent V_bias_fn currently requires integrator='rk4'.")
    if integrator not in ("rk4", "midpoint", "gl4"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'rk4', 'midpoint', or 'gl4'.")

    H_rt = H0.with_real_equilibrium(False)
    st0 = state0.evolution_state(H_rt, real_time=True)
    n_samples = n_steps // stride

    if V_bias_fn is None:
        st_end, t_full, vb_full, obs = _evolve_autonomous_scan(
            H_rt,
            st0,
            dt,
            n_samples=n_samples,
            stride=stride,
            retract_every=retract_every,
            integrator=integrator,
        )
    else:
        st_end, t_full, vb_full, obs = _evolve_driven_scan(
            H_rt,
            st0,
            dt,
            n_samples=n_samples,
            stride=stride,
            retract_every=retract_every,
            bias_mode=bias_mode,
            V_bias_fn=V_bias_fn,
        )

    dt_sample = stride * dt
    I_avg = 0.5 * (obs.I_L + obs.I_R) if H0.has_right_lead else obs.I_L
    Q_L = _cumulative_trapezoid(obs.I_L, dt_sample)
    Q_R = _cumulative_trapezoid(obs.I_R, dt_sample)
    Q_avg = 0.5 * (Q_L + Q_R) if H0.has_right_lead else Q_L

    return AndersonHolsteinTrajectory(
        t=t_full,
        V_bias=vb_full,
        energy=obs.energy,
        n_d=obs.n_d,
        docc=obs.docc,
        m_z=obs.m_z,
        x=obs.x,
        p=obs.p,
        n_b=obs.n_b,
        I_L=obs.I_L,
        I_R=obs.I_R,
        I_avg=I_avg,
        Q_L=Q_L,
        Q_R=Q_R,
        Q_avg=Q_avg,
        N_L=obs.N_L,
        N_R=obs.N_R,
        N_tot=obs.N_tot,
        lam_x=obs.lam_x,
        lam_p=obs.lam_p,
        fc_factor=obs.fc_factor,
        final_state=st_end,
    )


# ---------------------------------------------------------------------------
# Exact Small-System Fock-Space ED Reference (Pure NumPy, Zero SciPy)
# ---------------------------------------------------------------------------


def exact_anderson_holstein_fock_ed(
    *,
    L_lead: int = 1,
    eps_d: float = -0.5,
    U: float = 0.05,
    V_L: float = 0.2,
    V_R: float | None = None,
    omega_b: float = 1.0,
    g: float = 0.0,
    t_0: float = 1.0,
    mu_L: float = 0.0,
    mu_R: float = 0.0,
    n_0: float = 2.0,
    hz: float = 0.0,
    n_ph_max: int = 12,
    V_bias_fn: Callable[[float], float] | None = None,
    bias_mode: str = "right",
    dt: float = 0.02,
    n_steps: int = 0,
    stride: int = 1,
    sector_N_up: int | None = None,
    sector_N_dn: int | None = None,
) -> FockEDResult:
    r"""Exact full Fock-space ED ground state & optional real-time dynamics ($L_{\mathrm{lead}} = 1$ or $2$).

    Truncates the phonon Hilbert space to Fock states $|0\rangle, \dots, |n_{\mathrm{ph},\max} - 1\rangle$
    and optionally restricts to fixed $(N_\uparrow, N_\downarrow)$ spin sectors for fast, exact
    benchmarking of `AndersonHolsteinState` (both ground state and driven dynamics).
    Pure NumPy (zero SciPy imports).
    """
    if L_lead > 2:
        raise ValueError("Dense Fock ED is intended for small systems L_lead <= 2.")
    v_right = V_L if V_R is None else V_R
    L = 2 * L_lead
    n_full = 2 + 2 * L  # (d_dn, d_up, c_{0..L-1,dn}, c_{0..L-1,up})
    cf, cfd = _dense_fermion_ops(n_full)
    d_dn, dd_dn, d_up, dd_up = cf[0], cfd[0], cf[1], cfd[1]
    c_dn, cd_dn = cf[2 : 2 + L], cfd[2 : 2 + L]
    c_up, cd_up = cf[2 + L :], cfd[2 + L :]
    dim_f = 1 << n_full

    # Build fermion number operators
    n_d_dn = dd_dn @ d_dn
    n_d_up = dd_up @ d_up
    n_d_op = n_d_up + n_d_dn
    docc_op = n_d_up @ n_d_dn
    mz_op = n_d_up - n_d_dn
    N_L_op = sum(cd_dn[j] @ c_dn[j] + cd_up[j] @ c_up[j] for j in range(L_lead))
    N_R_op = sum(cd_dn[j] @ c_dn[j] + cd_up[j] @ c_up[j] for j in range(L_lead, L))
    N_up_op = n_d_up + sum(cd_up[j] @ c_up[j] for j in range(L))
    N_dn_op = n_d_dn + sum(cd_dn[j] @ c_dn[j] for j in range(L))

    j_L, j_R = L_lead - 1, L_lead
    H_f = (
        eps_d * n_d_op
        + U * docc_op
        - hz * mz_op
        - mu_L * N_L_op
        - mu_R * N_R_op
        + V_L * (cd_dn[j_L] @ d_dn + dd_dn @ c_dn[j_L] + cd_up[j_L] @ d_up + dd_up @ c_up[j_L])
        + v_right * (cd_dn[j_R] @ d_dn + dd_dn @ c_dn[j_R] + cd_up[j_R] @ d_up + dd_up @ c_up[j_R])
    )
    for j in range(L_lead - 1):
        H_f -= t_0 * (cd_dn[j] @ c_dn[j + 1] + cd_dn[j + 1] @ c_dn[j])
        H_f -= t_0 * (cd_up[j] @ c_up[j + 1] + cd_up[j + 1] @ c_up[j])
    for j in range(L_lead, L - 1):
        H_f -= t_0 * (cd_dn[j] @ c_dn[j + 1] + cd_dn[j + 1] @ c_dn[j])
        H_f -= t_0 * (cd_up[j] @ c_up[j + 1] + cd_up[j + 1] @ c_up[j])

    # Optionally project fermion space onto fixed (N_up, N_dn) sector
    if sector_N_up is not None or sector_N_dn is not None:
        nup_diag = np.rint(np.real(np.diag(N_up_op))).astype(int)
        ndn_diag = np.rint(np.real(np.diag(N_dn_op))).astype(int)
        mask = np.ones(dim_f, dtype=bool)
        if sector_N_up is not None:
            mask &= nup_diag == sector_N_up
        if sector_N_dn is not None:
            mask &= ndn_diag == sector_N_dn
        idx = np.nonzero(mask)[0]
        H_f = H_f[np.ix_(idx, idx)]
        n_d_op = n_d_op[np.ix_(idx, idx)]
        docc_op = docc_op[np.ix_(idx, idx)]
        mz_op = mz_op[np.ix_(idx, idx)]
        N_L_op = N_L_op[np.ix_(idx, idx)]
        N_R_op = N_R_op[np.ix_(idx, idx)]
        dim_f = len(idx)

    I_f = np.eye(dim_f, dtype=np.complex128)
    b_mat = np.diag(np.sqrt(np.arange(1, n_ph_max, dtype=np.float64)), 1).astype(np.complex128)
    bd_mat = b_mat.conj().T
    x_mat = bd_mat + b_mat
    p_mat = 1j * (bd_mat - b_mat)
    nb_mat = bd_mat @ b_mat
    I_ph = np.eye(n_ph_max, dtype=np.complex128)

    H0 = (
        np.kron(H_f, I_ph)
        + np.kron(I_f, omega_b * nb_mat)
        + g * np.kron(n_0 * I_f - n_d_op, x_mat)
    )
    evals, evecs = np.linalg.eigh(0.5 * (H0 + H0.conj().T))
    psi = evecs[:, 0]

    # Operators in tensor space (avoid building full Kronecker products for fast matvecs)
    def _exp_f(op_f: np.ndarray, ket: np.ndarray) -> float:
        M = ket.reshape(dim_f, n_ph_max)
        return float(np.real(np.vdot(M, op_f @ M)))

    def _exp_b(op_b: np.ndarray, ket: np.ndarray) -> float:
        M = ket.reshape(dim_f, n_ph_max)
        return float(np.real(np.vdot(M, M @ op_b.T)))

    if n_steps <= 0:
        E0 = float(evals[0])
        nd0 = _exp_f(n_d_op, psi)
        NL0 = _exp_f(N_L_op, psi)
        NR0 = _exp_f(N_R_op, psi)
        return FockEDResult(
            t=None,
            energy=jnp.asarray(E0),
            n_d=jnp.asarray(nd0),
            docc=jnp.asarray(_exp_f(docc_op, psi)),
            m_z=jnp.asarray(_exp_f(mz_op, psi)),
            x=jnp.asarray(_exp_b(x_mat, psi)),
            p=jnp.asarray(_exp_b(p_mat, psi)),
            n_b=jnp.asarray(_exp_b(nb_mat, psi)),
            I_L=None,
            I_R=None,
            Q_L=None,
            Q_R=None,
            N_L=jnp.asarray(NL0),
            N_R=jnp.asarray(NR0),
            N_tot=jnp.asarray(nd0 + NL0 + NR0),
        )

    # Exact current operators I_L = -i [H, N_L], I_R = +i [H, N_R] (only H_f enters!)
    IL_op_f = -1j * (H_f @ N_L_op - N_L_op @ H_f)
    IR_op_f = +1j * (H_f @ N_R_op - N_R_op @ H_f)
    n_d_diag_f = np.real(np.diag(n_d_op))
    Q_f = n_0 - n_d_diag_f  # n_d_op is diagonal in occupation basis!
    NL_diag_f = np.real(np.diag(N_L_op))
    NR_diag_f = np.real(np.diag(N_R_op))
    wb_nb_diag = omega_b * np.arange(n_ph_max, dtype=np.float64)

    def _apply_H(ket: np.ndarray, vb: float) -> np.ndarray:
        M = ket.reshape(dim_f, n_ph_max)
        if bias_mode == "right":
            bias_diag = -vb * NR_diag_f
        else:
            bias_diag = 0.5 * vb * (NL_diag_f - NR_diag_f)
        out = (H_f @ M) + bias_diag[:, None] * M + M * wb_nb_diag[None, :] + g * (Q_f[:, None] * (M @ x_mat.T))
        return out.ravel()

    n_samples = n_steps // stride
    t_arr = np.zeros(n_samples + 1)
    E_arr = np.zeros(n_samples + 1)
    nd_arr = np.zeros(n_samples + 1)
    docc_arr = np.zeros(n_samples + 1)
    mz_arr = np.zeros(n_samples + 1)
    x_arr = np.zeros(n_samples + 1)
    p_arr = np.zeros(n_samples + 1)
    nb_arr = np.zeros(n_samples + 1)
    IL_arr = np.zeros(n_samples + 1)
    IR_arr = np.zeros(n_samples + 1)
    NL_arr = np.zeros(n_samples + 1)
    NR_arr = np.zeros(n_samples + 1)

    def _vb(tv: float) -> float:
        return 0.0 if V_bias_fn is None else float(V_bias_fn(tv))

    def _record(idx_s: int, tv: float, ket: np.ndarray) -> None:
        vb = _vb(tv)
        t_arr[idx_s] = tv
        E_arr[idx_s] = float(np.real(np.vdot(ket, _apply_H(ket, vb))))
        nd_arr[idx_s] = _exp_f(n_d_op, ket)
        docc_arr[idx_s] = _exp_f(docc_op, ket)
        mz_arr[idx_s] = _exp_f(mz_op, ket)
        x_arr[idx_s] = _exp_b(x_mat, ket)
        p_arr[idx_s] = _exp_b(p_mat, ket)
        nb_arr[idx_s] = _exp_b(nb_mat, ket)
        IL_arr[idx_s] = _exp_f(IL_op_f, ket)
        IR_arr[idx_s] = _exp_f(IR_op_f, ket)
        NL_arr[idx_s] = _exp_f(N_L_op, ket)
        NR_arr[idx_s] = _exp_f(N_R_op, ket)

    _record(0, 0.0, psi)
    for s in range(n_samples):
        for i in range(stride):
            tk = (s * stride + i) * dt
            k1 = -1j * _apply_H(psi, _vb(tk))
            k2 = -1j * _apply_H(psi + 0.5 * dt * k1, _vb(tk + 0.5 * dt))
            k3 = -1j * _apply_H(psi + 0.5 * dt * k2, _vb(tk + 0.5 * dt))
            k4 = -1j * _apply_H(psi + dt * k3, _vb(tk + dt))
            psi = psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        _record(s + 1, (s + 1) * stride * dt, psi)

    dt_s = stride * dt
    QL_arr = np.asarray(_cumulative_trapezoid(jnp.asarray(IL_arr), dt_s))
    QR_arr = np.asarray(_cumulative_trapezoid(jnp.asarray(IR_arr), dt_s))
    return FockEDResult(
        t=jnp.asarray(t_arr),
        energy=jnp.asarray(E_arr),
        n_d=jnp.asarray(nd_arr),
        docc=jnp.asarray(docc_arr),
        m_z=jnp.asarray(mz_arr),
        x=jnp.asarray(x_arr),
        p=jnp.asarray(p_arr),
        n_b=jnp.asarray(nb_arr),
        I_L=jnp.asarray(IL_arr),
        I_R=jnp.asarray(IR_arr),
        Q_L=jnp.asarray(QL_arr),
        Q_R=jnp.asarray(QR_arr),
        N_L=jnp.asarray(NL_arr),
        N_R=jnp.asarray(NR_arr),
        N_tot=jnp.asarray(nd_arr + NL_arr + NR_arr),
    )


__all__ = [
    "AndersonHolsteinHamiltonian",
    "AndersonHolsteinObservables",
    "AndersonHolsteinState",
    "AndersonHolsteinTrajectory",
    "FockEDResult",
    "anderson_holstein_chain",
    "anderson_holstein_empty_seed",
    "anderson_holstein_seed",
    "anderson_holstein_two_leads",
    "evolve_anderson_holstein",
    "exact_anderson_holstein_fock_ed",
    "solve_anderson_holstein_best_ground",
    "solve_anderson_holstein_ground",
    "thz_voltage_pulse",
]
