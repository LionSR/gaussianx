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
  $n_{\mathrm{modes}} = 1 + 2L$ modes in gaussianx ordering $(f, \downarrow_0 \dots \downarrow_{L-1}, \uparrow_0 \dots \uparrow_{L-1})$.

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
  $\mathrm{Re}\, G = \langle P_c^2 \rangle \Gamma_b + \langle P_h^2 \rangle \mathbf{r}_c \mathbf{r}_c^{\mathsf{T}}$
  along exact $\mathrm{Sp}(2,\mathbb{R})/U(1)$ geodesic and PH-preserving $\mathrm{SO}(2N)$
  Cayley retractions, guaranteeing strictly monotonic descent $dE/d\tau \le 0$.

Use `with jax.enable_x64():` for dynamics and high-precision checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._compat import replace
from .. import driver, dynamics, fock, lattice, minimizers
from ..gaussian import bosons, fermion_twist, fermions
from ..observable import spectra
from ..operator.terms import (
    OperatorSum,
    OperatorWord,
    bose_fermi_density_word,
    boson_linear_word,
    boson_quadratic_word,
    factor_word,
    fermion_quadratic_word,
)
from ..transformations.parity import AndersonParity
from ..vqs import BosonGaussian, FermionGaussian
from ..vqs._base import _EnergyState, fermion_field
from .kondo_parity import SpinCorrelations, anderson_seed
from .kondo_parity._common import _eval_g4_l4_block, _eval_g4_l4_gen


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
        r"""Build from gaussianx `BosonGaussian`, `FermionGaussian`, and optional $\boldsymbol{\lambda}$."""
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
            Gamma_b=bosons.retract_pure_covariance(self.Gamma_b),
            Gamma_f=fermions.project_pure(self.Gamma_f),
            lam=self.lam,
        )

    def retract_step(
        self, tangent: AndersonHolsteinState, step: float | Array
    ) -> AndersonHolsteinState:
        r"""Exact manifold-preserving retraction step along `tangent` by step size `step`."""
        return AndersonHolsteinState(
            Delta_R=(self.Delta_R + step * tangent.Delta_R).astype(self.Delta_R.dtype),
            Gamma_b=bosons.symplectic_geodesic_retract(
                self.Gamma_b, tangent.Gamma_b, step
            ).astype(self.Gamma_b.dtype),
            Gamma_f=fermions.paired_cayley_retract(
                self.Gamma_f, tangent.Gamma_f, step
            ).astype(self.Gamma_f.dtype),
            lam=(self.lam + step * tangent.lam).astype(self.lam.dtype),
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
            p_f = g_pf = None
        else:
            # Single forward pass through `fermion_parity_2pt` via VJP for both E and <P_z f† f>:
            (_, p_f), vjp_fn = jax.vjp(H._effective_energy_and_pf, state)
            one = jnp.asarray(1.0, dtype=DR.dtype)
            zero = jnp.asarray(0.0, dtype=DR.dtype)
            (grad,) = vjp_fn((one, zero))
            (grad_pf_state,) = vjp_fn((zero, one))
            g_pf = grad_pf_state.Gamma_f

        g_DR, g_Gb, g_Gf, g_lm = grad.Delta_R, grad.Gamma_b, grad.Gamma_f, grad.lam
        h_b = 2.0 * (g_Gb + g_Gb.T)
        h_f = fermion_field(FermionGaussian(g_Gf))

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

        if H.static_frame:
            return AndersonHolsteinState(
                Delta_R=dDR, Gamma_b=dGb, Gamma_f=dGf, lam=jnp.zeros_like(lm)
            )

        O_P = fermion_field(FermionGaussian(g_pf))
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

            (lift_pullback,) = jax.linear_transpose(_lift, jnp.zeros_like(lm))((g_DR, g_Gf))
            f_perp = g_lm + lift_pullback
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
        self,
        state: AndersonHolsteinState,
        penalty_lambda: float | Array,
        *,
        target_n_up: float | Array | None = None,
        target_n_dn: float | Array | None = None,
    ) -> AndersonHolsteinHamiltonian:
        r"""Return a copy with Appendix D (`1904.00932`) operator-variance penalty $\Lambda\big[\langle(\hat{N}_\uparrow - \bar{N}_\uparrow)^2\rangle + \langle(\hat{N}_\downarrow - \bar{N}_\downarrow)^2\rangle\big]$."""
        if target_n_up is None or target_n_dn is None:
            n_up_s, n_dn_s = self.spin_numbers(state)
            t_up = n_up_s if target_n_up is None else jnp.asarray(target_n_up, dtype=self.gamma.dtype)
            t_dn = n_dn_s if target_n_dn is None else jnp.asarray(target_n_dn, dtype=self.gamma.dtype)
        else:
            t_up = jnp.asarray(target_n_up, dtype=self.gamma.dtype)
            t_dn = jnp.asarray(target_n_dn, dtype=self.gamma.dtype)
        return replace(
            self,
            penalty_lambda=jnp.asarray(penalty_lambda, dtype=self.gamma.dtype),
            target_n_up=t_up,
            target_n_dn=t_dn,
        )

    def _bath_parity_2pt(
        self, Gamma_m: Array, rows_left: Array, rows_right: Array
    ) -> tuple[Array, Array]:
        L = self.n_bath
        return self.unitary.parity_moments_rows(
            Gamma_m, jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32), rows_left, rows_right, is_majorana=True
        )

    def _pf_expect_from_gamma(self, Gamma_f: Array) -> Array:
        r"""Exact $\langle P_z f^\dagger f \rangle_{\mathrm{GS}}$ for horizontal tangent projection $O_P$."""
        return self.unitary.impurity_parity_moments(Gamma_f)[1]

    def _core_expectations_full(self, state: AndersonHolsteinState):
        """Evaluate contact parity contractions, returning `(pf_S, G_S, sign_S, Gamma_m)` for zero-extra-Pfaffian penalty reuse."""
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

        idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        idx_2 = jnp.concatenate([idx_up, idx_up + n_m])
        A_S = Gamma_m[idx_2][:, idx_2]
        pf_S, G_S = fermion_twist._fast_pf_and_adjugate(A_S)
        sign_S = -1.0 if ((L * (L + 1)) // 2) % 2 else 1.0
        p_z = sign_S * pf_S

        rows_r = jnp.concatenate(
            [
                fermion_twist.mode_majorana_rows(n_m, (0,), dagger=False, dtype=cdtype),
                fermion_twist.mode_majorana_rows(n_m, (0,), dagger=True, dtype=cdtype),
            ],
            axis=0,
        )
        I_m_iG = jnp.eye(2 * n_m, dtype=cdtype) - 1j * jnp.asarray(Gamma_m, dtype=cdtype)
        P2 = (I_m_iG @ rows_r.T)[idx_2, :]

        if self.has_right_lead:
            j_R = self.right_contact
            i_dn_R = 1 + j_R
            i_up_R = 1 + L + j_R
            rows_l = fermion_twist.mode_majorana_rows(
                n_m, (0, i_dn_L, i_dn_R, i_up_L, i_up_R), dagger=True, dtype=cdtype
            )
            P1 = (I_m_iG @ rows_l.T)[idx_2, :]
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
        else:
            rows_l = fermion_twist.mode_majorana_rows(n_m, (0, i_dn_L, i_up_L), dagger=True, dtype=cdtype)
            P1 = (I_m_iG @ rows_l.T)[idx_2, :]
            M_p = sign_S * ((rows_l @ I_m_iG @ rows_r.T) * pf_S + 1j * (P1.T @ G_S.astype(cdtype) @ P2))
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

        return E_tot, p_z_re, p_f_re, n_f, q0, e_lam_conj, Z_L, Z_R, rho, alpha_fc, G_S, sign_S, Gamma_m

    def _core_expectations(self, state: AndersonHolsteinState):
        """Evaluate all parity-twisted contact contractions in a single `fermion_parity_2pt` pass."""
        return self._core_expectations_full(state)[:10]

    def energy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact physical variational energy $\langle \Psi_{\mathrm{NGS}} | H | \Psi_{\mathrm{NGS}} \rangle$."""
        E_tot, *_ = self._core_expectations_full(state)
        return E_tot

    def _operator_number_penalty(
        self,
        Gf: Array,
        rho: Array,
        p_z_re: Array,
        p_f_re: Array,
        G_S: Array,
        sign_S: float,
        Gamma_m: Array,
    ) -> Array:
        r"""Exact Appendix D (`1904.00932`) operator-variance penalty $\Lambda\big[\langle(\hat{N}_\uparrow - \bar{N}_\uparrow)^2\rangle + \langle(\hat{N}_\downarrow - \bar{N}_\downarrow)^2\rangle\big]$."""
        n_m = self.n_modes
        L = self.n_bath
        g_sec = self.gamma
        rho_dn = rho[1 : 1 + L, 1 : 1 + L]
        rho_up = rho[1 + L :, 1 + L :]
        Nb_dn = jnp.real(jnp.trace(rho_dn))
        Nb_up = jnp.real(jnp.trace(rho_up))
        kap_dn = Gf[1 : 1 + L, n_m + 1 : n_m + 1 + L]
        kap_up = Gf[1 + L : n_m, n_m + 1 + L : 2 * n_m]
        eye_L = jnp.eye(L, dtype=Gf.dtype)
        if jnp.iscomplexobj(Gf):
            kap_dn_sq = kap_dn.real * kap_dn.real + kap_dn.imag * kap_dn.imag
            kap_up_sq = kap_up.real * kap_up.real + kap_up.imag * kap_up.imag
        else:
            kap_dn_sq = kap_dn * kap_dn
            kap_up_sq = kap_up * kap_up
        Nb_dn_sq = Nb_dn * Nb_dn + jnp.real(jnp.sum(rho_dn * (eye_L - rho_dn).T)) + jnp.sum(kap_dn_sq)
        Nb_up_sq = Nb_up * Nb_up + jnp.real(jnp.sum(rho_up * (eye_L - rho_up).T)) + jnp.sum(kap_up_sq)

        # Zero-extra-Pfaffian exact trace <P_z N_{b,up}> = (L/2)<P_z> - (1/2) sign_S Tr(G_S[:L, L:])
        pz_Nb_up = 0.5 * L * p_z_re - 0.5 * sign_S * jnp.trace(G_S[:L, L:])

        # Exact operator identity P_z - 2 P_z f^\dagger f = P_{zf}, pure-real contraction <P_{zf} N_{b,dn}>
        idx_dn = jnp.arange(1, 1 + L, dtype=jnp.int32)
        idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        idx_up_f = jnp.concatenate([jnp.array([0], dtype=jnp.int32), idx_up])
        idx_2f = jnp.concatenate([idx_up_f, idx_up_f + n_m])
        A_Sf = Gamma_m[idx_2f][:, idx_2f]
        pf_Sf, G_Sf = fermion_twist._fast_pf_and_adjugate(A_Sf)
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

        return self.penalty_lambda * (
            (N_up_sq - 2.0 * self.target_n_up * N_up + self.target_n_up * self.target_n_up)
            + (N_dn_sq - 2.0 * self.target_n_dn * N_dn + self.target_n_dn * self.target_n_dn)
        )

    def _effective_energy_and_pf(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Return $(E_{\mathrm{eff}}, \langle P_z f^\dagger f \rangle_{\mathrm{GS}})$ with Appendix D operator-variance penalty."""
        (
            E_tot,
            p_z_re,
            p_f_re,
            _,
            _,
            _,
            _,
            _,
            rho,
            _,
            G_S,
            sign_S,
            Gamma_m,
        ) = self._core_expectations_full(state)
        pen = jax.lax.cond(
            self.penalty_lambda != 0.0,
            lambda args: self._operator_number_penalty(*args),
            lambda _: jnp.zeros((), dtype=E_tot.dtype),
            (state.Gamma_f, rho, p_z_re, p_f_re, G_S, sign_S, Gamma_m),
        )
        return E_tot + pen, p_f_re

    def _effective_energy(self, state: AndersonHolsteinState) -> Array:
        """Physical energy plus optional Appendix D operator-variance spin-number penalty."""
        return self._effective_energy_and_pf(state)[0]

    def impurity_occupancy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity electron number $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        return self.unitary.impurity_charge(state.Gamma_f)

    def double_occupancy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity double occupancy $\langle n_{d\uparrow} n_{d\downarrow} \rangle = \frac{1}{2}\big(\langle f^\dagger f \rangle + \gamma \langle P_z f^\dagger f \rangle\big)$."""
        n_m = self.n_modes
        n_f = jnp.real(state.Gamma_f[n_m, n_m])
        p_f = self._pf_expect_from_gamma(state.Gamma_f)
        return 0.5 * (n_f + self.gamma * p_f)

    def impurity_mz(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity spin polarization $\langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        return self.unitary.impurity_mz(state.Gamma_f)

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
        p_z_re, p_f_re = self.unitary.impurity_parity_moments(state.Gamma_f)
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

    def spin_correlations(self, state: AndersonHolsteinState) -> SpinCorrelations:
        r"""Exact lab-frame impurity–bath spin correlations $C_\alpha(j) = \langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$.

        Because the polaron unitary $U_{\mathrm{ph}}(\boldsymbol{\lambda}) = \exp(i\mathbf{R}^{\mathsf{T}}\boldsymbol{\lambda}(n_0 - n_d))$
        commutes with both $\mathbf{S}_d$ and $\mathbf{s}_j$, the correlations depend only on
        `state.Gamma_f` and `self.gamma` via the exact identity $P_z (1 - f^\dagger f) = (P_z + P_{zf})/2$.
        """
        Gamma_f = state.Gamma_f
        n_modes = Gamma_f.shape[-1] // 2
        L = (n_modes - 1) // 2
        g = self.gamma

        rho = Gamma_f[n_modes:, n_modes:]
        ff_dag = Gamma_f[0, 0]

        def _wick_ffdag_cdag_c(a_idx: Array, b_idx: Array) -> Array:
            return (
                ff_dag * rho[a_idx, b_idx]
                - Gamma_f[0, a_idx] * rho[0, b_idx]
                + Gamma_f[0, n_modes + b_idx] * Gamma_f[n_modes, a_idx]
            )

        idx_dn = jnp.arange(1, 1 + L, dtype=jnp.int32)
        idx_up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        chi_x = 0.25 * g * jnp.real(_wick_ffdag_cdag_c(idx_up, idx_dn) + _wick_ffdag_cdag_c(idx_dn, idx_up))

        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        bath_idx = jnp.arange(1, n_modes, dtype=jnp.int32)
        rows_cdag = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, bath_idx, dagger=False, dtype=cdtype)
        up_f_subset = jnp.concatenate([jnp.array([0], dtype=jnp.int32), idx_up])

        _, M_pz = fermion_twist.fermion_parity_2pt(
            Gamma_m, idx_up, rows_cdag, rows_c, is_majorana=True
        )
        _, M_pzf = fermion_twist.fermion_parity_2pt(
            Gamma_m, up_f_subset, rows_cdag, rows_c, is_majorana=True
        )
        M_ps = 0.5 * (M_pz + M_pzf)

        chi_y = 0.25 * jnp.real(-jnp.diagonal(M_ps[L:, :L]) + jnp.diagonal(M_ps[:L, L:]))
        chi_z = 0.25 * g * jnp.real(jnp.diagonal(M_ps[L:, L:]) - jnp.diagonal(M_ps[:L, :L]))
        chi = chi_x + chi_y + chi_z
        return SpinCorrelations(
            chi_x=chi_x, chi_y=chi_y, chi_z=chi_z, chi=chi, sum_chi=jnp.sum(chi)
        )

    def spectral_function(
        self,
        state: AndersonHolsteinState,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 300.0,
        n_t: int = 3000,
        n_ph_max: int = 24,
        return_phonon_params: bool = False,
    ) -> Array | tuple[Array, float, float]:
        r"""Phonon-dressed impurity spectral function $\mathcal{A}(\omega)$ (`1904.00932` Eqs. 31–33 & App. C).

        Convolves the mean-field fermionic particle/hole spectral functions $\mathcal{A}_f^>(\omega)$
        and $\mathcal{A}_f^<(\omega)$ with exact Poisson phonon shake-off weights
        $w_n = e^{-\alpha} \alpha^n / n!$ at renormalized phonon frequency
        $\omega_{\mathrm{re}} = \sqrt{\det \Omega_{\mathrm{re}}}$ and Huang–Rhys factor
        $\alpha = \boldsymbol{\lambda}^{\mathsf{T}} \Gamma_b \boldsymbol{\lambda}$:

        $$
        \mathcal{A}(\omega) = \sum_{n=0}^{n_{\mathrm{ph},\max}-1} \frac{e^{-\alpha}\alpha^n}{n!}
        \Big[\mathcal{A}_f^>(\omega - n\omega_{\mathrm{re}}) + \mathcal{A}_f^<(\omega + n\omega_{\mathrm{re}})\Big].
        $$

        Reduces identically to `AndersonParityHamiltonian.spectral_function` when $\boldsymbol{\lambda} = \mathbf{0}$.
        """
        H_c = self.with_real_equilibrium(False)
        st_c = state.evolution_state(H_c, real_time=True)
        grad = jax.grad(H_c.energy)(st_c)
        H_f = np.asarray(fermion_field(FermionGaussian(grad.Gamma_f)), dtype=np.complex128)
        H_f = 0.5 * (H_f + H_f.conj().T)
        Omega_re = np.asarray(2.0 * (grad.Gamma_b + grad.Gamma_b.T), dtype=np.float64)
        omega_re = math.sqrt(max(float(np.linalg.det(Omega_re)), 1e-12))
        lam = np.asarray(state.lam, dtype=np.float64)
        Gb = np.asarray(state.Gamma_b, dtype=np.float64)
        alpha = max(float(lam @ Gb @ lam), 0.0)

        Gamma_f = np.asarray(st_c.Gamma_f, dtype=np.complex128)
        n_modes = Gamma_f.shape[0] // 2
        L = (n_modes - 1) // 2
        g_sec = float(self.gamma)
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
        _, GP_j = self._bath_parity_2pt(jnp.asarray(Gm), rows_C, jnp.conj(rows_C))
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
            g4_arr, l4_arr = _eval_g4_l4_block(
                jnp.asarray(Gm_bar_rot[:n_modes, n_modes:]), eps_j, t_j
            )
        else:
            g4_arr, l4_arr = _eval_g4_l4_gen(jnp.asarray(Gm_bar_rot), eps_j, t_j)

        A_tot = np.zeros_like(w_grid)
        for n_ph in range(n_ph_max):
            wt = math.exp(-alpha) * (alpha**n_ph) / math.factorial(n_ph)
            if n_ph > 0 and wt < 1e-12:
                break
            w_gt = w_grid - n_ph * omega_re
            w_lt = w_grid + n_ph * omega_re
            G123_gt = np.sum(c_gt[None, :] / (w_gt[:, None] + 1j * delta - w_f[None, :]), axis=1)
            G123_lt = np.sum(c_lt[None, :] / (w_lt[:, None] + 1j * delta + w_f[None, :]), axis=1)
            _, A4_gt = spectra.absorption(0.25 * g4_arr, dt, eta=delta, omega_grid=w_gt, pi_norm=True)
            _, A4_lt = spectra.absorption(0.25 * l4_arr, dt, eta=delta, omega_grid=w_lt, pi_norm=True)
            A_tot += wt * (-np.imag(G123_gt + G123_lt) / math.pi + np.asarray(A4_gt) + np.asarray(A4_lt))

        A_arr = jnp.asarray(A_tot)
        if return_phonon_params:
            return A_arr, omega_re, alpha
        return A_arr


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
    v_right = V_L if V_R is None else V_R
    h = lattice.two_lead_hopping(L_lead, t=t_0, mu_L=mu_L, mu_R=mu_R, dtype=jnp.float64)
    return AndersonHolsteinHamiltonian.create(
        h,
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
    r"""Construct a pure `AndersonHolsteinState` initial seed in the physical spin-singlet parity sector.

    - For even-length leads (`n_left` even) or a single chain of even length, the
      doubly occupied ($n_d \approx 2$), empty ($n_d \approx 0$), and Kondo singlet ($n_d \approx 1$)
      branches share the odd reduced fermion parity ($n_f + N_{\mathrm{bath}}$ odd) and $\gamma = +1$.
    - For an odd-length single chain with `f_occ < 0.5`, populates the zero-energy
      Fermi-level bath mode in the exact spin singlet $(c^\dagger_{k_F\downarrow} - c^\dagger_{k_F\uparrow}) / \sqrt{2}$.
    - Phonon starts in vacuum $\Gamma_b = I_2$ with $\Delta_R = \mathbf{0}$ and polaron parameter
      `lam_init` (defaults to $(0, \frac{g}{2\omega_b})$ when the moving frame is active, or
      $(0, 0)$ when `H.static_frame=True`).
    """
    gamma = float(H.gamma)
    contacts = (H.left_contact, H.right_contact) if H.has_right_lead else (H.left_contact,)
    split_eps = 1e-3 if (H.has_right_lead and (H.n_left % 2 == 1)) else 0.0
    Gamma_f = anderson_seed(
        H.h_bath,
        f_occ=f_occ,
        gamma=gamma,
        mix_eps=mix_eps,
        contacts=contacts,
        split_leads_eps=split_eps,
    ).Gamma_f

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
    evals = np.linalg.eigvalsh(0.5 * (h_np + h_np.T))
    pos = evals[evals > 1e-12]
    shift = (
        float(pos[0] + 0.5 * (pos[1] - pos[0]))
        if len(pos) >= 2
        else (float(pos[0]) + 0.1 if len(pos) == 1 else 0.1)
    )
    contacts = (H.left_contact, H.right_contact) if H.has_right_lead else (H.left_contact,)
    Gamma_f = anderson_seed(
        jnp.asarray(h_np - shift * np.eye(L)),
        f_occ=1.0,
        gamma=float(H.gamma),
        mix_eps=mix_eps,
        contacts=contacts,
    ).Gamma_f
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


def even_channel_kondo_seed(
    L_lead: int,
    *,
    t_0: float = 1.0,
    gamma: float = 1.0,
    mix_eps: float = 0.04,
) -> Array:
    r"""Build an exact $m_z = 0$ spin-singlet Nambu covariance $\Gamma_f$ on a single 1D OBC chain of length `L_lead`.

    Works for both odd `L_lead` (occupying the exact zero mode in a spin singlet) and
    even `L_lead` (occupying the $L_{\mathrm{lead}} / 2$ negative levels in pairs plus one
    spin-singlet electron in the lowest positive level, matching `1904.00932`'s Kondo ground state).
    """
    h = np.asarray(lattice.open_chain_hopping(L_lead, t=t_0, dtype=jnp.float64))
    _, U = np.linalg.eigh(0.5 * (h + h.T))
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
    U_rot = fermions.cayley_unitary(jnp.asarray(K, dtype=jnp.float64), 1.0)
    G_f_j = jnp.asarray(G_f, dtype=jnp.float64)
    return U_rot @ G_f_j @ U_rot.T


def unfold_even_to_two_leads(
    state_even: AndersonHolsteinState,
    L_lead: int | None = None,
    gamma_even: float = 1.0,
    *,
    t_0: float = 1.0,
) -> tuple[AndersonHolsteinState, float]:
    r"""Exactly unfold a single-chain even-channel equilibrium state onto two symmetric leads of length `L_lead`.

    Requires even `L_lead` so the decoupled odd channel has a unique gapped half-filled
    Fermi sea with definite spin-up parity $P_{z,\mathrm{odd}} = (-1)^{L_{\mathrm{lead}} / 2}$.
    Returns `(state_two_leads, gamma_two_leads)` with $\gamma_{2L} = \gamma_{\mathrm{even}} (-1)^{L_{\mathrm{lead}}/2}$.
    """
    L_eff = state_even.n_bath if L_lead is None else int(L_lead)
    if L_eff != state_even.n_bath:
        raise ValueError(
            f"L_lead ({L_eff}) must match state_even.n_bath ({state_even.n_bath})."
        )
    if L_eff % 2 != 0:
        raise ValueError(f"Exact even-to-two-lead unfolding requires even L_lead, got {L_eff}.")
    h1 = np.asarray(lattice.open_chain_hopping(L_eff, t=t_0, dtype=jnp.float64))
    _, U = np.linalg.eigh(0.5 * (h1 + h1.T))
    n_occ_odd = L_eff // 2
    C_odd = U[:, :n_occ_odd] @ U[:, :n_occ_odd].T
    G_odd_1 = np.asarray(fermions.normal_covariance(jnp.asarray(C_odd)))
    p_odd = 1.0 if (n_occ_odd % 2 == 0) else -1.0
    gamma_2L = float(gamma_even) * p_odd

    Gf_e = np.asarray(state_even.Gamma_f)
    n_e = 1 + 2 * L_eff
    L2 = 2 * L_eff
    n_2 = 1 + 2 * L2
    G_eo = np.zeros((2 * n_2, 2 * n_2), dtype=Gf_e.dtype)
    idx_e = list(range(0, n_e)) + list(range(n_2, n_2 + n_e))
    G_eo[np.ix_(idx_e, idx_e)] = Gf_e
    for spin_off in (0, L_eff):
        s0 = n_e + spin_off
        idx_o = list(range(s0, s0 + L_eff)) + list(range(n_2 + s0, n_2 + s0 + L_eff))
        G_eo[np.ix_(idx_o, idx_o)] = G_odd_1

    M = np.zeros((n_2, n_2), dtype=np.float64)
    M[0, 0] = 1.0
    inv_s2 = 1.0 / math.sqrt(2.0)
    for r in range(L_eff):
        jL = L_eff - 1 - r
        jR = L_eff + r
        M[1 + jL, 1 + r] = inv_s2
        M[1 + jL, n_e + r] = inv_s2
        M[1 + jR, 1 + r] = inv_s2
        M[1 + jR, n_e + r] = -inv_s2
        M[1 + L2 + jL, 1 + L_eff + r] = inv_s2
        M[1 + L2 + jL, n_e + L_eff + r] = inv_s2
        M[1 + L2 + jR, 1 + L_eff + r] = inv_s2
        M[1 + L2 + jR, n_e + L_eff + r] = -inv_s2

    M_nambu = np.block([[M, np.zeros_like(M)], [np.zeros_like(M), M]])
    Gf_2L = M_nambu @ G_eo @ M_nambu.T
    st_2L = AndersonHolsteinState(
        Delta_R=state_even.Delta_R,
        Gamma_b=state_even.Gamma_b,
        Gamma_f=jnp.asarray(Gf_2L),
        lam=state_even.lam,
    )
    return st_2L, gamma_2L


# ---------------------------------------------------------------------------
# Ground-State Optimization (Riemannian Cayley-BB & RK4 Imaginary-Time TDVP)
# ---------------------------------------------------------------------------


@jax.jit
def _run_riemannian_bb(
    H: AndersonHolsteinHamiltonian,
    state0: AndersonHolsteinState,
    tol: float,
    max_steps: int,
    alpha0: float,
) -> minimizers.Minimum:
    """Compiled non-monotone Riemannian BB descent delegating to `minimizers.riemannian_bb`."""

    def _tangent_and_slope(st: AndersonHolsteinState) -> tuple[AndersonHolsteinState, Array]:
        v = st.imaginary_time_rhs(H)
        return v, -st.tangent_inner(v, v)

    sol = minimizers.riemannian_bb(
        H._effective_energy,
        _tangent_and_slope,
        AndersonHolsteinState.retract_step,
        state0,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        alpha_min=1.0e-3,
        alpha_max=12.0,
        history=8,
    )
    return sol._replace(x=sol.x.retract())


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
    auto_static: bool = True,
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint[AndersonHolsteinState]:
    r"""Relax `init` to a variational ground state of `H` via coupled imaginary-time TDVP.

    **Methods:**

    - `"riemannian_bb"` (default): Barzilai–Borwein adaptive descent along exact
      manifold retractions (Cayley on $\Gamma_f$, symplectic on $\Gamma_b$) using the
      exact coupled `imaginary_time_rhs` vector field.
    - `"rk4"`: fixed-step RK4 imaginary-time TDVP flow with periodic retraction.

    When `H` and `init` are real time-reversal symmetric ($\Delta_p = 0$, $\lambda_x = 0$,
    $(\Gamma_b)_{xp} = 0$, real $\Gamma_f$), automatically sets `real_equilibrium=True` to
    use the $O(m^3)$ real SVD fast path in `fermion_parity_2pt`. When `auto_static=True`
    and $g = 0, \boldsymbol{\lambda} = \mathbf{0}$, automatically uses `static_frame=True`
    to skip the redundant moving-frame connection pass.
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
    if (
        auto_static
        and not H_run.static_frame
        and not isinstance(H_run.g, jax.core.Tracer)
        and not isinstance(init.lam, jax.core.Tracer)
        and abs(float(H_run.g)) == 0.0
        and float(jnp.max(jnp.abs(init.lam))) == 0.0
    ):
        H_run = H_run.with_static_frame(True)
    state0 = init.evolution_state(H_run, real_time=False)

    if method == "riemannian_bb":
        sol_bb = _run_riemannian_bb(H_run, state0, tol, max_steps, max(dt, 0.25))
        st_f, steps_f, res_f = sol_bb.x, sol_bb.steps, sol_bb.gradient
    elif method == "rk4":
        st_f, steps_f, res_f = driver.relax_stationary(
            AndersonHolsteinState.imaginary_time_rhs,
            state0,
            H_run,
            dt,
            tol,
            max_steps,
            retract_every=retract_every,
        )
        if retract_every <= 0:
            st_f = st_f.retract()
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


def _observe_autonomous(
    st: AndersonHolsteinState, H_rt: AndersonHolsteinHamiltonian, _init: AndersonHolsteinState
) -> AndersonHolsteinObservables:
    return H_rt.observables(st)


@functools.lru_cache(maxsize=64)
def _driven_callbacks(V_bias_fn: Callable, bias_mode: str, has_params: bool = False):
    """Build cached JAX-traceable `(rhs_t, observe_t)` callbacks for `driver.sample_path_t`."""

    def _H_at(H_bundle, t: Array, dtype):
        if has_params:
            H_rt, b_params = H_bundle
            vb = jnp.asarray(V_bias_fn(t, b_params), dtype=dtype)
        else:
            H_rt = H_bundle
            vb = jnp.asarray(V_bias_fn(t), dtype=dtype)
        if bias_mode == "right":
            return H_rt.with_bias(0.0, vb), vb
        return H_rt.with_bias(-0.5 * vb, 0.5 * vb), vb

    def _rhs_t(
        st: AndersonHolsteinState, t: Array, H_bundle
    ) -> AndersonHolsteinState:
        H_t, _ = _H_at(H_bundle, t, st.Delta_R.dtype)
        return st.real_time_rhs(H_t)

    def _obs_t(
        st: AndersonHolsteinState,
        t: Array,
        H_bundle,
        _init: AndersonHolsteinState,
    ):
        H_t, vb = _H_at(H_bundle, t, st.Delta_R.dtype)
        return t, vb, H_t.observables(st)

    return _rhs_t, _obs_t


def evolve_anderson_holstein(
    H0: AndersonHolsteinHamiltonian,
    state0: AndersonHolsteinState,
    *,
    dt: float,
    n_steps: int,
    V_bias_fn: Callable | None = None,
    bias_params: Any = None,
    bias_mode: str = "right",
    stride: int = 1,
    retract_every: int = 0,
    integrator: str = "rk4",
    auto_static: bool = True,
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
        JAX-traceable callable $t \mapsto V_{\mathrm{bias}}(t)$ (when `bias_params is None`)
        or $(t, \text{bias\_params}) \mapsto V_{\mathrm{bias}}(t)$ (when `bias_params` is provided).
        Passing a module-level `V_bias_fn` with dynamic `bias_params` PyTree reuses one
        compiled XLA executable across entire pulse/bias parameter sweeps.
        If `None`, evolves under constant `H0`.
    bias_params : PyTree or None, optional
        Optional dynamic JAX PyTree passed as the second argument to `V_bias_fn(t, bias_params)`.
    bias_mode : str, optional
        `"right"` applies $\mu_L = 0, \mu_R = V_{\mathrm{bias}}(t)$ (`1904.00932` Eq. 4);
        `"symmetric"` applies $\mu_L = -\tfrac{1}{2} V_{\mathrm{bias}}(t), \mu_R = +\tfrac{1}{2} V_{\mathrm{bias}}(t)$.
    stride : int, optional
        Record observables every `stride` steps (`n_steps` must be divisible by `stride`).
    retract_every : int, optional
        Optional manifold re-projection period in macro-steps (`0` disables).
    integrator : str, optional
        `"rk4"`, `"midpoint"`, or `"gl4"` (both autonomous and driven).
    auto_static : bool, optional
        When `True` (default) and $g = 0, \boldsymbol{\lambda} = \mathbf{0}$, automatically
        enables `static_frame=True` (exact and ~2x faster when electron–phonon coupling vanishes).
    """
    if stride < 1 or n_steps < 0 or (n_steps % stride) != 0:
        raise ValueError("n_steps must be a nonnegative multiple of positive stride.")
    if bias_mode not in ("right", "symmetric"):
        raise ValueError(f"Unknown bias_mode {bias_mode!r}; expected 'right' or 'symmetric'.")
    if integrator not in ("rk4", "midpoint", "gl4"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'rk4', 'midpoint', or 'gl4'.")

    H_rt = H0.with_real_equilibrium(False)
    if (
        auto_static
        and not H_rt.static_frame
        and not isinstance(H_rt.g, jax.core.Tracer)
        and not isinstance(state0.lam, jax.core.Tracer)
        and abs(float(H_rt.g)) == 0.0
        and float(jnp.max(jnp.abs(state0.lam))) == 0.0
    ):
        H_rt = H_rt.with_static_frame(True)
    st0 = state0.evolution_state(H_rt, real_time=True)
    n_samples = n_steps // stride

    if V_bias_fn is None:
        st_end, obs = driver.RealTime(H_rt, st0, dt=dt, integrator=integrator).trajectory(
            n_steps, _observe_autonomous, stride=stride, retract_every=retract_every
        )
        t_full = jnp.arange(n_samples + 1, dtype=st0.Delta_R.dtype) * (stride * dt)
        vb_full = jnp.zeros_like(t_full)
    else:
        has_params = bias_params is not None
        rhs_t, obs_t = _driven_callbacks(V_bias_fn, bias_mode, has_params)
        H_bundle = (H_rt, bias_params) if has_params else H_rt
        st_end, (t_full, vb_full, obs) = driver.sample_path_t(
            rhs_t,
            st0,
            H_bundle,
            dt,
            n_steps,
            obs_t,
            stride=stride,
            integrator=integrator,
            retract_every=retract_every,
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
# Exact Small-System Fock-Space ED Reference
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
    and optionally restricts to fixed $(N_\uparrow, N_\downarrow)$ spin sectors via `gaussianx.fock`
    (`ProductSpace((FermionFock(...), BosonFock(1, n_ph_max)))`) for exact benchmarking of
    `AndersonHolsteinState` (both ground state and driven dynamics).
    """
    if L_lead > 2:
        raise ValueError("Dense Fock ED is intended for small systems L_lead <= 2.")
    v_right = V_L if V_R is None else V_R
    L = 2 * L_lead
    n_sites = 1 + L  # site 0 = impurity d; 1..L_lead = left lead; 1+L_lead..L = right lead
    n_full = 2 * n_sites  # canonical down-then-up: (d_dn, c_dn..., d_up, c_up...)
    j_L_site, j_R_site = L_lead, 1 + L_lead

    # Build spin-resolved one-body hopping matrix via `lattice.open_chain_hopping`
    h_lead = lattice.open_chain_hopping(L_lead, t=t_0, dtype=jnp.float64)
    eye_lead = jnp.eye(L_lead, dtype=jnp.float64)
    h_base = (
        jnp.zeros((n_sites, n_sites), dtype=jnp.float64)
        .at[1 : 1 + L_lead, 1 : 1 + L_lead]
        .set(h_lead - mu_L * eye_lead)
        .at[1 + L_lead :, 1 + L_lead :]
        .set(h_lead - mu_R * eye_lead)
        .at[0, j_L_site]
        .set(V_L)
        .at[j_L_site, 0]
        .set(V_L)
        .at[0, j_R_site]
        .set(v_right)
        .at[j_R_site, 0]
        .set(v_right)
    )
    z_sites = jnp.zeros_like(h_base)
    h_full = jnp.block([[h_base.at[0, 0].set(eps_d + hz), z_sites], [z_sites, h_base.at[0, 0].set(eps_d - hz)]])
    u_vec = jnp.zeros((n_sites,), dtype=jnp.float64).at[0].set(U)
    H_f_sum = OperatorSum(
        (
            fermion_quadratic_word(h_full, kind="fermion_hopping", sector="fermion"),
            OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=u_vec),
        ),
        constant=0.0,
        sector="fermion",
    )
    b_space = fock.BosonFock(1, n_ph_max)
    H_b_sum = boson_quadratic_word(
        jnp.asarray([[omega_b]], dtype=jnp.float64), kind="boson_hopping"
    ) + boson_linear_word(
        jnp.asarray([g * n_0, 0.0], dtype=jnp.float64), kind="boson_quadrature_linear"
    )
    G_ep = jnp.zeros((1, n_sites), dtype=jnp.float64).at[0, 0].set(-g)

    def _compile_and_solve(f_sp: fock.FermionFock):
        p_sp = fock.ProductSpace((f_sp, b_space))
        H0_sum = (
            factor_word(0, H_f_sum, sector=p_sp.sector)
            + factor_word(1, H_b_sum, sector=p_sp.sector)
            + bose_fermi_density_word(G_ep)
        )
        H0_compiled = fock.compile_operator(H0_sum, p_sp, mode="auto")
        e_val, ket = fock.ground_state(H0_compiled)
        return f_sp, p_sp, H0_compiled, e_val, ket.astype(jnp.complex128)

    if sector_N_dn is not None and sector_N_up is not None:
        f_space, prod_space, H0_op, E0, psi0 = _compile_and_solve(
            fock.FermionFock(n_full, (int(sector_N_dn), int(sector_N_up)))
        )
    elif sector_N_dn is None and sector_N_up is None:
        f_space, prod_space, H0_op, E0, psi0 = _compile_and_solve(
            fock.FermionFock(n_full, spinful=True)
        )
    else:
        # Both H0 and H_bias(t) conserve (N_dn, N_up) identically: search over the unfixed spin count.
        nd_vals = (int(sector_N_dn),) if sector_N_dn is not None else range(n_sites + 1)
        nu_vals = (int(sector_N_up),) if sector_N_up is not None else range(n_sites + 1)
        f_space, prod_space, H0_op, E0, psi0 = min(
            (_compile_and_solve(fock.FermionFock(n_full, (nd, nu))) for nd in nd_vals for nu in nu_vals),
            key=lambda item: float(item[3]),
        )

    dim_f = f_space.dim
    occ_f = f_space.occupations
    n_d_dn, n_d_up = occ_f[:, 0], occ_f[:, n_sites]
    n_d_f = n_d_up + n_d_dn
    NL_f = jnp.sum(occ_f[:, 1 : 1 + L_lead] + occ_f[:, n_sites + 1 : n_sites + 1 + L_lead], axis=1)
    NR_f = jnp.sum(occ_f[:, 1 + L_lead : n_sites] + occ_f[:, n_sites + 1 + L_lead :], axis=1)
    diag_f_table = jnp.stack((n_d_f, n_d_up * n_d_dn, n_d_up - n_d_dn, NL_f, NR_f), axis=0)

    def _factor_op(idx: int, word: OperatorWord | OperatorSum) -> fock.FockOperator:
        return fock.compile_operator(
            factor_word(idx, word, sector=prod_space.sector), prod_space, mode="matvec"
        )

    x_op = _factor_op(1, boson_linear_word(jnp.array([1.0, 0.0]), kind="boson_quadrature_linear"))
    p_op = _factor_op(1, boson_linear_word(jnp.array([0.0, 1.0]), kind="boson_quadrature_linear"))
    nb_op = _factor_op(1, boson_quadratic_word(jnp.array([[1.0]]), kind="boson_hopping"))

    if n_steps <= 0:
        p_f0 = jnp.sum(jnp.abs(psi0.reshape(dim_f, n_ph_max)) ** 2, axis=1)
        nd0, docc0, mz0, NL0, NR0 = diag_f_table @ (p_f0 / jnp.sum(p_f0))
        return FockEDResult(
            t=None,
            energy=jnp.asarray(E0),
            n_d=nd0,
            docc=docc0,
            m_z=mz0,
            x=jnp.real(fock.expect(x_op, psi0)),
            p=jnp.real(fock.expect(p_op, psi0)),
            n_b=jnp.real(fock.expect(nb_op, psi0)),
            I_L=None,
            I_R=None,
            Q_L=None,
            Q_R=None,
            N_L=NL0,
            N_R=NR0,
            N_tot=nd0 + NL0 + NR0,
        )

    # Exact one-body current operators I_L = -i [H, N_L], I_R = +i [H, N_R] compiled via `fock`
    def _current_op(contact: int, amp: complex) -> fock.FockOperator:
        h_c = (
            jnp.zeros((n_sites, n_sites), dtype=jnp.complex128)
            .at[0, contact]
            .set(amp)
            .at[contact, 0]
            .set(amp.conjugate())
        )
        return _factor_op(0, fermion_quadratic_word(h_c, kind="fermion_hopping", sector="fermion"))

    IL_op, IR_op = _current_op(j_L_site, -1j * V_L), _current_op(j_R_site, 1j * v_right)

    bias_f = -NR_f if bias_mode == "right" else 0.5 * (NL_f - NR_f)
    bias_diag = jnp.repeat(bias_f, n_ph_max)
    n_samples = n_steps // stride
    n_eff = n_samples * stride
    vb_half = (
        jnp.zeros((2 * n_eff + 1,), dtype=jnp.float64)
        if V_bias_fn is None
        else jnp.asarray([float(V_bias_fn(0.5 * k * dt)) for k in range(2 * n_eff + 1)], dtype=jnp.float64)
    )
    idx_steps = jnp.arange(n_eff, dtype=jnp.int32)
    vb_triples = jnp.stack(
        (vb_half[2 * idx_steps], vb_half[2 * idx_steps + 1], vb_half[2 * idx_steps + 2]), axis=-1
    ).reshape(n_samples, stride, 3)
    vb_samples = vb_half[0 :: 2 * stride]

    @jax.jit
    def _evolve(ket0: Array, triples: Array, vbs: Array) -> tuple[Array, ...]:
        def _measure(ket: Array, vb: Array) -> tuple[Array, ...]:
            p_f = jnp.sum(jnp.abs(ket.reshape(dim_f, n_ph_max)) ** 2, axis=1)
            p_f = p_f / jnp.sum(p_f)
            nd, docc, mz, NL, NR = diag_f_table @ p_f
            E_val = jnp.real(fock.expect(H0_op, ket)) + vb * jnp.dot(p_f, bias_f)
            return (
                E_val, nd, docc, mz,
                jnp.real(fock.expect(x_op, ket)),
                jnp.real(fock.expect(p_op, ket)),
                jnp.real(fock.expect(nb_op, ket)),
                jnp.real(fock.expect(IL_op, ket)),
                jnp.real(fock.expect(IR_op, ket)),
                NL, NR,
            )

        def _rhs(ket: Array, tau: Array, vb3: Array) -> Array:
            slot = jnp.rint(2.0 * tau / dt).astype(jnp.int32)
            return -1j * (H0_op(ket) + vb3[slot] * (bias_diag * ket))

        def _rk4_one(ket: Array, vb3: Array) -> tuple[Array, None]:
            nxt = dynamics.rk4_step_t(_rhs, ket, jnp.asarray(0.0, dtype=jnp.float64), dt, vb3)
            return nxt / jnp.linalg.norm(nxt), None

        def _block(ket: Array, pair: tuple[Array, Array]) -> tuple[Array, tuple[Array, ...]]:
            blk_triples, vb_end = pair
            ket_next, _ = jax.lax.scan(_rk4_one, ket, blk_triples)
            return ket_next, _measure(ket_next, vb_end)

        obs0 = _measure(ket0, vbs[0])
        _, obs_rest = jax.lax.scan(_block, ket0, (triples, vbs[1:]))
        return jax.tree.map(lambda a, b: jnp.concatenate((a[None], b), axis=0), obs0, obs_rest)

    E_arr, nd_arr, docc_arr, mz_arr, x_arr, p_arr, nb_arr, IL_arr, IR_arr, NL_arr, NR_arr = _evolve(
        psi0, vb_triples, vb_samples
    )
    dt_s = stride * dt
    return FockEDResult(
        t=jnp.arange(n_samples + 1, dtype=jnp.float64) * dt_s,
        energy=E_arr, n_d=nd_arr, docc=docc_arr, m_z=mz_arr,
        x=x_arr, p=p_arr, n_b=nb_arr,
        I_L=IL_arr, I_R=IR_arr,
        Q_L=_cumulative_trapezoid(IL_arr, dt_s),
        Q_R=_cumulative_trapezoid(IR_arr, dt_s),
        N_L=NL_arr, N_R=NR_arr, N_tot=nd_arr + NL_arr + NR_arr,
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
    "even_channel_kondo_seed",
    "evolve_anderson_holstein",
    "exact_anderson_holstein_fock_ed",
    "solve_anderson_holstein_best_ground",
    "solve_anderson_holstein_ground",
    "thz_voltage_pulse",
    "unfold_even_to_two_leads",
]
