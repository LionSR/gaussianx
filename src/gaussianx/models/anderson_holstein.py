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
from copy import replace
from dataclasses import dataclass, field
from functools import partial
import itertools
import math
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import block_diag
import numpy as np

from .. import driver, dynamics, fock, lattice, minimizers
from ..gaussian import bosons, fermion_twist, fermions
from ..geometry.tangent import lowest_projector
from ..results import SolveResult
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
from ..vqs import BosonGaussian, EnergyState, FermionGaussian, fermion_field
from .kondo_parity import SpinCorrelations, anderson_seed
from .kondo_parity.anderson import (
    _ContactContractions,
    _contact_parity_contractions,
    _mean_field_spectrum,
    _spin_correlations,
)
from .kondo_parity.seeds import _paired_sea_spinor_density, _tilted_anderson_slater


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
    """Exact expectation values of a small junction, with a leading time axis in every field for an evolution."""

    t: Array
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


# ---------------------------------------------------------------------------
# Variational State PyTree: AndersonHolsteinState
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonHolsteinState(EnergyState):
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
        real = Gf.real.dtype
        lam = jnp.zeros(2, dtype=real) if lam is None else jnp.asarray(lam, dtype=real)
        return cls(Delta_R=jnp.zeros(2, dtype=real), Gamma_b=jnp.eye(2, dtype=real), Gamma_f=Gf, lam=lam)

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
        r"""Check purity of the bosonic ($\det \Gamma_b = 1$) and fermionic factors.

        A pure fermionic factor is a projector, $\Gamma_f^2 = \Gamma_f$, that is
        particle–hole symmetric, $\Gamma_f + \tau_x \Gamma_f^* \tau_x = I$.
        """
        b_pure = bosons.purity_defect(self.Gamma_b) < 1e-6
        G = self.Gamma_f
        n = G.shape[-1] // 2
        ph = G + jnp.roll(G.conj(), (n, n), axis=(-2, -1)) - jnp.eye(2 * n, dtype=G.dtype)
        f_defect = jnp.maximum(jnp.max(jnp.abs(G @ G - G)), jnp.max(jnp.abs(ph)))
        return b_pure & (f_defect < 1e-6)

    def retract(self) -> AndersonHolsteinState:
        r"""Project $(\Gamma_b, \Gamma_f)$ back onto the exact pure Gaussian manifold."""
        return replace(
            self,
            Gamma_b=bosons.retract_pure_covariance(self.Gamma_b),
            Gamma_f=fermions.project_pure(self.Gamma_f),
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

    def _even_under_time_reversal(self) -> AndersonHolsteinState:
        r"""Drop the components of a tangent vector that are odd under time reversal, $p \to -p$."""
        return replace(
            self,
            Delta_R=self.Delta_R.at[1].set(0.0),
            Gamma_b=jnp.diag(jnp.diag(self.Gamma_b)),
            lam=self.lam.at[0].set(0.0),
        )

    def _project_tdvp(
        self, H: AndersonHolsteinHamiltonian, *, real_time: bool
    ) -> AndersonHolsteinState:
        r"""Exact coupled moving-frame (or static-frame) TDVP velocity on $(\Delta_R, \Gamma_b, \Gamma_f, \boldsymbol{\lambda})$."""
        state = self.evolution_state(H, real_time=real_time)
        DR, Gb, Gf, lam = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
        n_m = state.n_modes
        real_frame = not jnp.iscomplexobj(Gf)

        if H.static_frame:
            grad = jax.grad(H._effective_energy)(state)
        else:
            # One forward pass through `fermion_parity_2pt` gives the derivatives of both E and <P_z f† f>.
            (_, p_f), vjp = jax.vjp(H._effective_energy_and_pf, state)
            one, zero = jnp.ones((), dtype=DR.dtype), jnp.zeros((), dtype=DR.dtype)
            (grad,), (grad_pf,) = vjp((one, zero)), vjp((zero, one))

        h_b = 2.0 * (grad.Gamma_b + grad.Gamma_b.T)
        h_f = fermion_field(FermionGaussian(grad.Gamma_f))
        if real_time:
            dDR = 2.0 * bosons.apply_sigma(grad.Delta_R, axis=0)
            dGb, dGf = bosons.real_time_rhs(Gb, h_b), fermions.real_time_rhs(Gf, h_f)
        else:
            dDR = -2.0 * (Gb @ grad.Delta_R)
            dGb, dGf = bosons.imaginary_time_rhs(Gb, h_b), fermions.imaginary_time_rhs(Gf, h_f)
            dGf = jnp.real(dGf) if real_frame else dGf
        if H.static_frame:
            return AndersonHolsteinState(dDR, dGb, dGf, jnp.zeros_like(lam))

        O_P = fermion_field(FermionGaussian(grad_pf.Gamma_f))
        pc2 = jnp.maximum(jnp.real(Gf[n_m, n_m]) - p_f * p_f, 0.0)
        c0 = H.n_0 - 1.0
        q0 = c0 - H.gamma * p_f
        r_c = DR - 2.0 * c0 * bosons.apply_sigma(lam, axis=0)
        sz_f = jnp.zeros(2 * n_m, dtype=DR.dtype).at[0].set(1.0).at[n_m].set(-1.0)

        def lift(dlam: Array) -> tuple[Array, Array]:
            r"""Horizontal lift $(2 q_0 \sigma\, d\lambda,\, i [K, \Gamma_f])$ of a change of the polaron frame."""
            turn = bosons.apply_sigma(dlam, axis=0)
            if real_frame:  # K vanishes for lam_x = Delta_p = dlam_x = 0.
                return 2.0 * q0 * turn, jnp.zeros_like(Gf)
            K = H.gamma * jnp.dot(r_c, dlam) * O_P - jnp.diag(jnp.dot(lam, turn) * sz_f)
            return 2.0 * q0 * turn, 1j * (K @ Gf - Gf @ K)

        _, pullback = jax.vjp(lift, jnp.zeros_like(lam))
        f_perp = grad.lam + pullback((grad.Delta_R, grad.Gamma_f))[0]
        if real_time:
            # Exact Lagrangian/symplectic projection: (-Im G) dlam/dt = f_perp / 2,
            # with Im G = <P_c^2> sigma -> dlam/dt = sigma f_perp / (2 <P_c^2>).
            # Smooth Tikhonov weight preserves exact energy conservation f_perp^T dlam/dt == 0
            dlam = pc2 / (2.0 * (pc2 * pc2 + H.reg * H.reg)) * bosons.apply_sigma(f_perp, axis=0)
        else:
            # Exact Riemannian metric Re G = <P_c^2> Gamma_b + <P_h^2> r_c r_c^T:
            holes = jnp.eye(2 * n_m, dtype=Gf.dtype) - Gf
            ph2 = jnp.maximum(pc2 - 0.5 * jnp.real(jnp.sum((O_P @ Gf) * (holes @ O_P).T)), 0.0)
            metric = pc2 * Gb + ph2 * jnp.outer(r_c, r_c) + H.reg * jnp.eye(2, dtype=DR.dtype)
            dlam = -jnp.linalg.solve(metric, 0.5 * f_perp)

        shift, rotation = lift(dlam)
        velocity = AndersonHolsteinState(dDR + shift, dGb, dGf + rotation, dlam)
        return velocity._even_under_time_reversal() if real_frame else velocity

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
        omega_b: float | Array = 1.0,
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
        h = jnp.asarray(h_bath)
        couplings = dict(
            eps_d=eps_d, U=U, V_L=V_L, V_R=V_R, omega_b=omega_b, g=g, n_0=n_0, hz=hz, gamma=gamma,
            reg=reg, penalty_lambda=penalty_lambda,
        )
        targets = dict(target_n_up=target_n_up, target_n_dn=target_n_dn)
        dtype = jnp.result_type(h, *couplings.values())
        real = jnp.finfo(dtype).dtype
        return cls(
            h_bath=h.astype(dtype),
            **{name: jnp.asarray(value, dtype=real) for name, value in (couplings | targets).items()},
            left_contact=left_contact,
            right_contact=right_contact,
            n_left=n_left,
            static_frame=static_frame,
            real_equilibrium=real_equilibrium,
        )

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
    def contacts(self) -> tuple[int, ...]:
        """Bath sites coupled to the dot: the contact of the left lead and, if there is one, that of the right lead."""
        return (self.left_contact, self.right_contact) if self.has_right_lead else (self.left_contact,)

    @property
    def in_left_lead(self) -> np.ndarray:
        """Mask of the bath sites in the left lead, which has all sites if `n_left` is zero."""
        return np.arange(self.n_bath) < (self.n_left or self.n_bath)

    @property
    def unitary(self) -> AndersonParity:
        return AndersonParity(sector_sign=self.gamma)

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
        mu_L, mu_R = (jnp.asarray(mu, dtype=self.h_bath.dtype) for mu in (mu_L, mu_R))
        return replace(self, h_bath=self.h_bath - jnp.diag(jnp.where(self.in_left_lead, mu_L, mu_R)))

    def with_number_penalty(
        self,
        state: AndersonHolsteinState,
        penalty_lambda: float | Array,
        *,
        target_n_up: float | Array | None = None,
        target_n_dn: float | Array | None = None,
    ) -> AndersonHolsteinHamiltonian:
        r"""Return a copy with Appendix D (`1904.00932`) operator-variance penalty $\Lambda\big[\langle(\hat{N}_\uparrow - \bar{N}_\uparrow)^2\rangle + \langle(\hat{N}_\downarrow - \bar{N}_\downarrow)^2\rangle\big]$."""
        numbers = self.spin_numbers(state)
        targets = (n if target is None else target for n, target in zip(numbers, (target_n_up, target_n_dn)))
        penalty, n_up, n_dn = (jnp.asarray(x, dtype=self.gamma.dtype) for x in (penalty_lambda, *targets))
        return replace(self, penalty_lambda=penalty, target_n_up=n_up, target_n_dn=n_dn)

    def _expectations(
        self, state: AndersonHolsteinState
    ) -> tuple[Array, tuple[Array, Array], _ContactContractions]:
        r"""Energy, links of the left and of the right lead, and values of the impurity, from one parity pass.

        The link of a lead is $2 V_a \sum_\sigma \langle c^\dagger_{a\sigma} d_\sigma \rangle$ in the laboratory frame. Its
        real part is the hybridization energy, and its imaginary part is the current of electrons into the lead.
        """
        DR, Gb, Gf, lam = state.Delta_R, state.Gamma_b, state.Gamma_f, state.lam
        L, omega = self.n_bath, self.omega_b
        rho = Gf[self.n_modes :, self.n_modes :]
        contact = _contact_parity_contractions(Gf, self.gamma, self.contacts)

        # Polaron-renormalized molecular parameters (1904.00932 Eqs. 9 & 19, general n_0):
        kappa = omega * jnp.dot(lam, lam) - 2.0 * self.g * lam[1]
        eps = self.eps_d - (2.0 * self.n_0 - 1.0) * kappa
        U = self.U + 2.0 * kappa
        force = jnp.stack([self.g - omega * lam[1], omega * lam[0]])
        E_bath = jnp.real(jnp.sum(self.h_bath * (rho[1 : 1 + L, 1 : 1 + L] + rho[1 + L :, 1 + L :])))
        E_dot = self.n_0 * self.n_0 * kappa + eps * contact.n_d + U * contact.docc - self.hz * contact.m_z
        E_phonon = 0.25 * omega * (jnp.dot(DR, DR) + jnp.trace(Gb)) - 0.5 * omega
        E_phonon += (self.n_0 - contact.n_d) * jnp.dot(DR, force)

        dressing = jnp.exp(-1j * jnp.dot(DR, lam) - 0.5 * jnp.dot(lam, Gb @ lam))
        left = self.V_L * dressing * contact.links[0]
        right = self.V_R * dressing * contact.links[1] if self.has_right_lead else jnp.zeros_like(left)
        return E_bath + E_dot + E_phonon + jnp.real(left + right), (left, right), contact

    def energy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact physical variational energy $\langle \Psi_{\mathrm{NGS}} | H | \Psi_{\mathrm{NGS}} \rangle$."""
        return self._expectations(state)[0]

    def _number_penalty(self, Gamma_f: Array, contact: _ContactContractions) -> Array:
        r"""Exact Appendix D (`1904.00932`) operator-variance penalty $\Lambda\big[\langle(\hat{N}_\uparrow - \bar{N}_\uparrow)^2\rangle + \langle(\hat{N}_\downarrow - \bar{N}_\downarrow)^2\rangle\big]$."""
        n_m, L = self.n_modes, self.n_bath
        down, up = slice(1, 1 + L), slice(1 + L, n_m)
        density, fluctuations = fermions.density_correlations(Gamma_f)
        bath_dn, bath_up = jnp.sum(density[down]), jnp.sum(density[up])
        bath_dn_sq = bath_dn * bath_dn + jnp.sum(fluctuations[down, down])
        bath_up_sq = bath_up * bath_up + jnp.sum(fluctuations[up, up])

        # <P_z N> of the spin-up bath electrons follows from the adjugate of the Pfaffian of P_z.
        pz_up = 0.5 * L * contact.p_z - 0.5 * contact.sign * jnp.trace(contact.adjugate[:L, L:])

        # P_z - 2 P_z f^† f is the parity P_zf of the spin-up bath electrons and f; <P_zf N> of the spin-down bath.
        subset = jnp.concatenate([jnp.arange(1, dtype=jnp.int32), jnp.arange(1 + L, n_m, dtype=jnp.int32)])
        no_rows = jnp.zeros((0, 2 * n_m), dtype=contact.Gamma_m.dtype)
        p_zf, _, adjugate, sign = fermion_twist.fermion_parity_2pt(
            contact.Gamma_m, subset, no_rows, no_rows, return_adjugate=True
        )
        columns = contact.Gamma_m[:, bosons.blocked_indices(n_m, subset)]
        first, second = columns[down], columns[n_m:][down]
        pzf_dn = p_zf * bath_dn + 0.5 * sign * jnp.sum((first @ adjugate) * second)

        n_up, n_dn = 0.5 * (contact.n_d + contact.m_z) + bath_up, 0.5 * (contact.n_d - contact.m_z) + bath_dn
        moments = (
            (n_up, n_up + self.gamma * pz_up + bath_up_sq, self.target_n_up),
            (n_dn, n_dn - self.gamma * pzf_dn + bath_dn_sq, self.target_n_dn),
        )
        return self.penalty_lambda * sum(
            square - 2.0 * target * n + target * target for n, square, target in moments
        )

    def _effective_energy_and_pf(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Return $(E_{\mathrm{eff}}, \langle P_z f^\dagger f \rangle_{\mathrm{GS}})$ with Appendix D operator-variance penalty."""
        energy, _, contact = self._expectations(state)
        penalty = jax.lax.cond(
            self.penalty_lambda != 0.0,
            self._number_penalty,
            lambda *_: jnp.zeros((), dtype=energy.dtype),
            state.Gamma_f,
            contact,
        )
        return energy + penalty, contact.p_f

    def _effective_energy(self, state: AndersonHolsteinState) -> Array:
        """Physical energy plus optional Appendix D operator-variance spin-number penalty."""
        return self._effective_energy_and_pf(state)[0]

    def impurity_occupancy(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity electron number $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        return self.unitary.impurity_charge(state.Gamma_f)

    def impurity_mz(self, state: AndersonHolsteinState) -> Array:
        r"""Exact lab-frame impurity spin polarization $\langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        return self.unitary.impurity_mz(state.Gamma_f)

    def spin_numbers(self, state: AndersonHolsteinState) -> tuple[Array, Array]:
        r"""Exact total spin-resolved electron numbers $(\langle N_\uparrow \rangle, \langle N_\downarrow \rangle)$ (`1904.00932` Eq. 51)."""
        obs = self.observables(state)
        down, up = jnp.split(jnp.real(jnp.diagonal(state.Gamma_f)[self.n_modes + 1 :]), 2)
        return 0.5 * (obs.n_d + obs.m_z) + jnp.sum(up), 0.5 * (obs.n_d - obs.m_z) + jnp.sum(down)

    def observables(self, state: AndersonHolsteinState) -> AndersonHolsteinObservables:
        r"""Compute all physical laboratory-frame observables in one parity-kernel pass.

        The particle currents flow from left to right: $I_L = -d\langle N_L \rangle / dt$ leaves the left lead, and
        $I_R = +d\langle N_R \rangle / dt$ enters the right lead, so that $I_L - I_R = d\langle n_d \rangle / dt$.
        """
        energy, (left_link, right_link), contact = self._expectations(state)
        n_d, docc, lam = contact.n_d, contact.docc, state.lam
        x, p = state.Delta_R - 2.0 * (self.n_0 - n_d) * bosons.apply_sigma(lam, axis=0)
        charge_variance = jnp.maximum(n_d + 2.0 * docc - n_d * n_d, 0.0)
        down, up = jnp.split(jnp.real(jnp.diagonal(state.Gamma_f)[self.n_modes + 1 :]), 2)
        left = self.in_left_lead
        N_L, N_R = jnp.sum(down + up, where=left), jnp.sum(down + up, where=~left)
        return AndersonHolsteinObservables(
            energy=energy,
            n_d=n_d,
            docc=docc,
            m_z=contact.m_z,
            x=x,
            p=p,
            n_b=0.25 * (x * x + p * p + jnp.trace(state.Gamma_b))
            - 0.5
            + charge_variance * jnp.dot(lam, lam),
            I_L=-jnp.imag(left_link),
            I_R=jnp.imag(right_link),
            N_L=N_L,
            N_R=N_R,
            N_tot=n_d + N_L + N_R,
            lam_x=lam[0],
            lam_p=lam[1],
            fc_factor=jnp.exp(-0.5 * jnp.dot(lam, state.Gamma_b @ lam)),
        )

    def spin_correlations(self, state: AndersonHolsteinState) -> SpinCorrelations:
        r"""Exact lab-frame impurity–bath spin correlations $C_\alpha(j) = \langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$.

        Because the polaron unitary $U_{\mathrm{ph}}(\boldsymbol{\lambda}) = \exp(i\mathbf{R}^{\mathsf{T}}\boldsymbol{\lambda}(n_0 - n_d))$
        commutes with both $\mathbf{S}_d$ and $\mathbf{s}_j$, the correlations depend only on
        `state.Gamma_f` and `self.gamma` via the exact identity $P_z (1 - f^\dagger f) = (P_z + P_{zf})/2$.
        """
        return _spin_correlations(state.Gamma_f, self.gamma)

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
        H_f = fermion_field(FermionGaussian(grad.Gamma_f))
        Omega_re = np.asarray(2.0 * (grad.Gamma_b + grad.Gamma_b.T), dtype=np.float64)
        omega_re = math.sqrt(max(float(np.linalg.det(Omega_re)), 1e-12))
        lam = np.asarray(state.lam, dtype=np.float64)
        Gb = np.asarray(state.Gamma_b, dtype=np.float64)
        alpha = max(float(lam @ Gb @ lam), 0.0)

        spectrum = _mean_field_spectrum(st_c.Gamma_f, H_f, self.unitary, delta=delta, t_max=t_max, n_t=n_t)

        w = np.asarray(omega, dtype=np.float64)
        total = np.zeros_like(w)
        for n in range(n_ph_max):
            weight = math.exp(-alpha) * alpha**n / math.factorial(n)
            if n > 0 and weight < 1e-12:
                break
            total += weight * spectrum(w - n * omega_re, w + n * omega_re)
        return (jnp.asarray(total), omega_re, alpha) if return_phonon_params else jnp.asarray(total)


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


def _initial_displacement(
    H: AndersonHolsteinHamiltonian, lam_init: Array | tuple[float, float] | None, fraction: float
) -> Array:
    r"""Polaron parameter `lam_init`, or by default `fraction` times $(0, g / \omega_b)$, zero for a static frame."""
    if lam_init is None:
        lam_init = (0.0, 0.0 if H.static_frame else fraction * float(H.g) / max(float(H.omega_b), 1e-12))
    return jnp.asarray(lam_init, dtype=jnp.float64)


def anderson_holstein_seed(
    H: AndersonHolsteinHamiltonian,
    *,
    f_occ: float = 1.0,
    lam_init: Array | tuple[float, float] | None = None,
    mix_eps: float = 0.04,
) -> AndersonHolsteinState:
    r"""Construct a pure `AndersonHolsteinState` initial seed in the physical spin-singlet parity sector.

    - For even-length leads (`n_left` even) or a single chain of even length, the
      doubly occupied ($n_d \approx 2$), empty ($n_d \approx 0$), and Kondo singlet ($n_d \approx 1$)
      branches share the odd reduced fermion parity ($n_f + N_{\mathrm{bath}}$ odd) and $\gamma = +1$.
    - For an odd-length single chain with `f_occ < 0.5`, populates the zero-energy
      Fermi-level bath mode in the exact spin singlet $(c^\dagger_{k_F\downarrow} - \gamma c^\dagger_{k_F\uparrow}) / \sqrt{2}$.
    - Phonon starts in vacuum $\Gamma_b = I_2$ with $\Delta_R = \mathbf{0}$ and polaron parameter
      `lam_init` (defaults to $(0, \frac{g}{2\omega_b})$ when the moving frame is active, or
      $(0, 0)$ when `H.static_frame=True`).
    """
    split_eps = 1e-3 if (H.has_right_lead and (H.n_left % 2 == 1)) else 0.0
    fermion = anderson_seed(
        H.h_bath,
        f_occ=f_occ,
        gamma=float(H.gamma),
        mix_eps=mix_eps,
        contacts=H.contacts,
        split_leads_eps=split_eps,
    )
    return AndersonHolsteinState.vacuum_phonon(fermion.Gamma_f, _initial_displacement(H, lam_init, 0.5))


def anderson_holstein_empty_seed(
    H: AndersonHolsteinHamiltonian,
    *,
    lam_init: Array | tuple[float, float] | None = None,
    mix_eps: float = 0.04,
) -> AndersonHolsteinState:
    r"""Build an empty-dot ($n_d \approx 0$) pure seed in the same odd-reduced-parity $\gamma = +1$ sector.

    Fills one more bath orbital per spin so $P_z = -1$ with $n_f = 1$
    (giving $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle \approx 0$),
    and initializes the polaron-frame phonon displacement at
    $\Delta_x = -2 n_0 (g / \omega_b - \lambda_p)$ with $\Gamma_b = I_2$.
    Identical leads make the lowest empty bath level degenerate. The orbital
    filled is then its component along the hybridization vector
    $V_L |j_L\rangle + V_R |j_R\rangle$, and the other members of the level stay
    empty, so the BdG seed has no zero mode and keeps particle–hole symmetry.
    """
    h_np = np.asarray(H.h_bath, dtype=np.float64)
    L = h_np.shape[0]
    evals, U = np.linalg.eigh(0.5 * (h_np + h_np.T))
    n_occ = int(np.sum(evals <= 1e-12))
    h_seed = h_np - 0.1 * np.eye(L)
    if n_occ < L:
        level = evals[n_occ]
        in_level = np.abs(evals - level) <= 1e-9 * max(1.0, abs(level))
        above = evals[~in_level & (evals > level)]
        gap = float(above[0] - level) if len(above) else 0.2
        P = U[:, in_level] @ U[:, in_level].T
        hyb = np.zeros(L)
        hyb[H.left_contact] = float(H.V_L)
        if H.has_right_lead:
            hyb[H.right_contact] += float(H.V_R)
        w = P @ hyb
        w = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-12 else U[:, n_occ]
        # Without degeneracy P = w w^T and this is a midpoint shift of the spectrum.
        h_seed = h_np - (level + 0.5 * gap) * np.eye(L) + gap * (P - np.outer(w, w))
    fermion = anderson_seed(
        jnp.asarray(h_seed), f_occ=1.0, gamma=float(H.gamma), mix_eps=mix_eps, contacts=H.contacts
    )
    lam = _initial_displacement(H, lam_init, 0.4)
    shift = -2.0 * float(H.n_0) * (float(H.g) / max(float(H.omega_b), 1e-12) - lam[1])
    seed = AndersonHolsteinState.vacuum_phonon(fermion.Gamma_f, lam)
    return replace(seed, Delta_R=jnp.stack([shift, jnp.zeros_like(shift)]))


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
    The state is a singlet with the impurity for $\gamma = (-1)^{\lfloor L_{\mathrm{lead}} / 2 \rfloor}$
    and a triplet for the opposite `gamma`.
    """
    h = np.asarray(lattice.open_chain_hopping(L_lead, t=t_0, dtype=jnp.float64))
    _, U = np.linalg.eigh(0.5 * (h + h.T))
    n_pair = L_lead // 2
    C_pair = U[:, :n_pair] @ U[:, :n_pair].T
    C_bath = _paired_sea_spinor_density(C_pair, U[:, n_pair], gamma)
    return _tilted_anderson_slater(C_bath, 0.0, 0, gamma, mix_eps)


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
    # Both channels as orbitals of the two leads, whose contacts are in the middle.
    eye = np.eye(L_eff)
    even, odd = (np.concatenate((eye[::-1], sign * eye)) / math.sqrt(2.0) for sign in (1.0, -1.0))
    sea = lowest_projector(lattice.open_chain_hopping(L_eff, t=t_0, dtype=jnp.float64), L_eff // 2)
    filled, empty = odd @ sea @ odd.T, odd @ (eye - sea) @ odd.T
    embedding = block_diag(1.0, even, even, 1.0, even, even)
    Gamma_f = embedding @ state_even.Gamma_f @ embedding.T + block_diag(0.0, empty, empty, 0.0, filled, filled)
    return replace(state_even, Gamma_f=Gamma_f), float(gamma_even) * (-1.0) ** (L_eff // 2)


# ---------------------------------------------------------------------------
# Ground-State Optimization (L-BFGS or imaginary-time flow)
# ---------------------------------------------------------------------------


@jax.jit
def _minimize_equilibrium(H, state0, solver):
    r"""Minimize with `solver`, using the coupled imaginary-time velocity as flow and stationarity test.

    The conditional Weyl displacement is $2\sigma\,d\lambda$. In the real
    equilibrium subspace its horizontal lift changes the phonon mean by
    $2(n_0-\langle n_d\rangle)\sigma\,d\lambda$ and leaves the fermions fixed.
    """
    def chart(state):
        boson = state.bosons.tangent_chart()
        fermion = state.fermions.tangent_chart()
        if H.real_equilibrium and not H.static_frame:
            charge = H.n_0 - H.impurity_occupancy(state)

        def point(v):
            if H.static_frame:
                v = replace(v, lam=jnp.zeros_like(v.lam))
            if H.real_equilibrium:
                v = v._even_under_time_reversal()
            dl = 0.5 * v.lam
            b = boson(v.bosons)
            if H.real_equilibrium and not H.static_frame:
                shift = 2.0 * charge * bosons.apply_sigma(dl, axis=0)
                b = replace(b, Delta_R=b.Delta_R + shift)
            return AndersonHolsteinState.from_gaussian(b, fermion(v.fermions), state.lam + dl)

        return point

    def prepare(state):
        # The chart conjugates Gamma_f, so it can never repair a start off the
        # physical manifold, where the energy is not variational.
        return eqx.error_if(
            state, ~state.is_pure(),
            "The Anderson–Holstein minimizer needs a pure start: a pure phonon "
            "covariance and a particle–hole symmetric projector Gamma_f.",
        )

    problem = minimizers.ManifoldProblem(
        H._effective_energy,
        chart,
        lambda st, grad: dynamics.max_abs(st.imaginary_time_rhs(H)),
        prepare,
        lambda st: st.imaginary_time_rhs(H),
    )
    return minimizers.minimize(problem, state0, solver)


def _maybe_static(
    H: AndersonHolsteinHamiltonian,
    state: AndersonHolsteinState,
    *,
    auto_static: bool,
) -> AndersonHolsteinHamiltonian:
    r"""Enable `static_frame=True` when `auto_static=True` and $g = 0, \boldsymbol{\lambda} = \mathbf{0}$."""
    if (
        auto_static
        and not H.static_frame
        and not isinstance(H.g, jax.core.Tracer)
        and not isinstance(state.lam, jax.core.Tracer)
        and abs(float(H.g)) == 0.0
        and float(jnp.max(jnp.abs(state.lam))) == 0.0
    ):
        return H.with_static_frame(True)
    return H


def solve_anderson_holstein_ground(
    H: AndersonHolsteinHamiltonian,
    init: AndersonHolsteinState,
    *,
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 1200,
    method: str = "lbfgs",
    retract_every: int = 50,
    real_equilibrium: bool | None = None,
    auto_static: bool = True,
) -> SolveResult:
    r"""Relax `init` to a variational ground state of `H` via coupled imaginary-time TDVP.

    The default `"lbfgs"` minimizes the effective energy in local Cayley and
    symplectic coordinates, with the frame held fixed if `H.static_frame`.
    The alternative `"rk4"` integrates the coupled imaginary-time equations
    with step `dt` and periodic retraction.

    When `H` and `init` are real time-reversal symmetric ($\Delta_p = 0$, $\lambda_x = 0$,
    $(\Gamma_b)_{xp} = 0$, real $\Gamma_f$), automatically sets `real_equilibrium=True` to
    use the $O(m^3)$ real SVD fast path in `fermion_parity_2pt`. When `auto_static=True`
    and $g = 0, \boldsymbol{\lambda} = \mathbf{0}$, automatically uses `static_frame=True`
    to skip the redundant moving-frame connection pass.

    Returns an unchecked `SolveResult` whose `value` is the relaxed state and whose
    `objective` is the energy; call `checked()` to raise unless it converged.
    """
    if method not in ("lbfgs", "rk4"):
        raise ValueError(f"Unknown method {method!r}; expected 'lbfgs' or 'rk4'.")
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

    H_run = _maybe_static(H.with_real_equilibrium(is_real), init, auto_static=auto_static)
    state0 = init.evolution_state(H_run, real_time=False)

    solver = (
        minimizers.LBFGS(gtol=tol, max_steps=max_steps)
        if method == "lbfgs"
        else minimizers.ImaginaryTimeFlow(dt, tol, max_steps, retract_every=max(retract_every, 0))
    )
    sol = _minimize_equilibrium(H_run, state0, solver)
    if method == "rk4" and retract_every <= 0:
        sol = replace(sol, value=sol.value.retract())
    return sol.to_host()


def solve_anderson_holstein_best_ground(
    H: AndersonHolsteinHamiltonian,
    *,
    lam_init: Array | tuple[float, float] | None = None,
    branch: str = "occ",
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 600,
    method: str = "lbfgs",
    mix_eps: float = 0.04,
) -> SolveResult:
    r"""Relax occupied (`'occ'`), empty (`'empty'`), or `'both'` charge branches and return the lowest-energy state.

    Across the first-order Anderson–Holstein polaron crossover ($n_d \approx 2 \leftrightarrow n_d \approx 0$),
    both branches coexist as local variational minima in the same parity sector;
    `branch="both"` relaxes both seeds and selects the lower variational energy,
    which it records as `objective`; its `converged` flag then requires both branches
    to converge. Returns an unchecked `SolveResult`.
    """
    if branch not in ("occ", "empty", "both"):
        raise ValueError(f"Unknown branch {branch!r}; expected 'occ', 'empty', or 'both'.")

    def _solve_branch(br: str) -> SolveResult:
        seed = (
            anderson_holstein_seed(H, f_occ=1.0, lam_init=lam_init, mix_eps=mix_eps)
            if br == "occ"
            else anderson_holstein_empty_seed(H, lam_init=lam_init, mix_eps=mix_eps)
        )
        return solve_anderson_holstein_ground(
            H, seed, dt=dt, tol=tol, max_steps=max_steps, method=method
        )

    if branch in ("occ", "empty"):
        return _solve_branch(branch)
    res_occ = _solve_branch("occ")
    res_emp = _solve_branch("empty")
    E_occ, E_emp = H.energy(res_occ.value), H.energy(res_emp.value)
    best, E = (res_emp, E_emp) if float(E_emp) < float(E_occ) else (res_occ, E_occ)
    return replace(best, objective=E, converged=res_occ.converged and res_emp.converged)


# ---------------------------------------------------------------------------
# Real-Time Evolution (Constant Bias & Time-Dependent Voltage Cycles)
# ---------------------------------------------------------------------------


def _cumulative_trapezoid(y: Array, dt: float) -> Array:
    r"""Exact cumulative trapezoidal integral $Q(t_k) = \int_0^{t_k} y(t)\,dt$."""
    return jnp.concatenate([jnp.zeros(1, dtype=y.dtype), jnp.cumsum(0.5 * dt * (y[:-1] + y[1:]))])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _BiasSchedule:
    r"""Time-dependent Hamiltonian $t \mapsto H(V_{\mathrm{bias}}(t))$ for `driver.RealTime`."""

    H: AndersonHolsteinHamiltonian
    params: Any
    V_bias_fn: Callable = field(metadata={"static": True})
    bias_mode: str = field(metadata={"static": True})

    def bias(self, t: Array) -> Array:
        vb = self.V_bias_fn(t) if self.params is None else self.V_bias_fn(t, self.params)
        return jnp.asarray(vb, dtype=self.H.h_bath.dtype)

    def __call__(self, t: Array) -> AndersonHolsteinHamiltonian:
        vb = self.bias(t)
        if self.bias_mode == "right":
            return self.H.with_bias(0.0, vb)
        if self.bias_mode == "symmetric":
            return self.H.with_bias(-0.5 * vb, 0.5 * vb)
        raise ValueError(f"Unknown bias_mode {self.bias_mode!r}; expected 'right' or 'symmetric'.")


def _observe_biased(
    st: AndersonHolsteinState, t: Array, H_t: AndersonHolsteinHamiltonian, _init: AndersonHolsteinState
):
    return t, H_t.observables(st)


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
        Integrator of `dynamics.STEPPERS`, for example `"rk4"`, `"midpoint"`, or `"gl4"`.
    auto_static : bool, optional
        When `True` (default) and $g = 0, \boldsymbol{\lambda} = \mathbf{0}$, automatically
        enables `static_frame=True` (exact and ~2x faster when electron–phonon coupling vanishes).
    """
    if stride < 1 or n_steps < 0 or (n_steps % stride) != 0:
        raise ValueError("n_steps must be a nonnegative multiple of positive stride.")

    H_rt = _maybe_static(H0.with_real_equilibrium(False), state0, auto_static=auto_static)
    if V_bias_fn is None:
        V_bias_fn, bias_params = jnp.zeros_like, None
    schedule = _BiasSchedule(H_rt, bias_params, V_bias_fn, bias_mode)
    st_end, (t, obs) = driver.RealTime(
        schedule, state0.evolution_state(H_rt, real_time=True), dt=dt, integrator=integrator
    ).trajectory(n_steps, _observe_biased, stride=stride, retract_every=retract_every)

    Q_L, Q_R = (_cumulative_trapezoid(current, stride * dt) for current in (obs.I_L, obs.I_R))
    two_leads = H0.has_right_lead
    return AndersonHolsteinTrajectory(
        t=t,
        V_bias=jax.vmap(schedule.bias)(t),
        **obs._asdict(),
        I_avg=0.5 * (obs.I_L + obs.I_R) if two_leads else obs.I_L,
        Q_L=Q_L,
        Q_R=Q_R,
        Q_avg=0.5 * (Q_L + Q_R) if two_leads else Q_L,
        final_state=st_end,
    )


# ---------------------------------------------------------------------------
# Exact solution of small junctions in Fock space
# ---------------------------------------------------------------------------


def _junction_space(H: AndersonHolsteinHamiltonian, n_particles: tuple[int, int], n_ph_max: int) -> fock.ProductSpace:
    r"""Electrons of the dot and the bath with $(N_\downarrow, N_\uparrow)$ = `n_particles`, times the phonon."""
    return fock.ProductSpace((fock.FermionFock(2 * (1 + H.n_bath), n_particles), fock.BosonFock(1, n_ph_max)))


def _junction_matrix(H: AndersonHolsteinHamiltonian, level: Array, couplings: Array, bath: Array) -> Array:
    r"""One-body matrix `(1 + L, 1 + L)` of the dot, the first orbital, coupled to the contacts of `bath`."""
    row = jnp.zeros((1, H.n_bath), dtype=couplings.dtype).at[0, np.asarray(H.contacts)].add(couplings)
    return jnp.block([[jnp.reshape(level, (1, 1)), row], [row.conj().T, bath]])


def _fock_hamiltonian(H: AndersonHolsteinHamiltonian, space: fock.ProductSpace) -> OperatorSum:
    r"""Laboratory-frame Hamiltonian on fermions, with the dot at site 0, times the phonon."""
    couplings = jnp.stack([H.V_L, H.V_R])[: len(H.contacts)]
    down, up = (_junction_matrix(H, level, couplings, H.h_bath) for level in (H.eps_d + H.hz, H.eps_d - H.hz))
    dot = jnp.zeros(1 + H.n_bath, dtype=H.U.dtype).at[0]
    electrons = OperatorSum(
        (
            fermion_quadratic_word(block_diag(down, up), kind="fermion_hopping", sector="fermion"),
            OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=dot.set(H.U)),
        ),
        constant=0.0,
        sector="fermion",
    )
    phonon = boson_quadratic_word(H.omega_b[None, None], kind="boson_hopping") + boson_linear_word(
        jnp.stack([H.g * H.n_0, jnp.zeros_like(H.g)]), kind="boson_quadrature_linear"
    )
    return (
        factor_word(0, electrons, sector=space.sector)
        + factor_word(1, phonon, sector=space.sector)
        + bose_fermi_density_word(dot.set(-H.g)[None])
    )


def _fock_operators(H: AndersonHolsteinHamiltonian, space: fock.ProductSpace) -> list[fock.FockOperator]:
    r"""The phonon operators $x$, $p$, $b^\dagger b$ and the currents $I_L$, $I_R$ of `observables`."""
    currents = 1j * jnp.diag(jnp.stack([-H.V_L, H.V_R]))[:, : len(H.contacts)]
    words = [
        (1, boson_linear_word(jnp.array([1.0, 0.0]), kind="boson_quadrature_linear")),
        (1, boson_linear_word(jnp.array([0.0, 1.0]), kind="boson_quadrature_linear")),
        (1, boson_quadratic_word(jnp.array([[1.0]]), kind="boson_hopping")),
    ]
    for current in currents:
        matrix = _junction_matrix(H, jnp.zeros(()), current, jnp.zeros_like(H.h_bath))
        words.append((0, fermion_quadratic_word(matrix, kind="fermion_hopping", sector="fermion")))
    return [fock.compile_operator(factor_word(i, w, sector=space.sector), space, mode="matvec") for i, w in words]


# A `ProductSpace` compares by identity, so the static arguments are the numbers that define it.
@partial(jax.jit, static_argnames=("n_particles", "n_ph_max", "n_steps", "stride"))
def _fock_trajectory(
    schedule: _BiasSchedule,
    ket: Array,
    dt: Array,
    *,
    n_particles: tuple[int, int],
    n_ph_max: int,
    n_steps: int,
    stride: int,
) -> FockEDResult:
    """Expectation values of `ket` and, if `n_steps` is positive, of its evolution."""
    H = schedule.H
    space = _junction_space(H, n_particles, n_ph_max)
    operators = _fock_operators(H, space)
    electrons, phonon = space.factors
    down, up = jnp.split(electrons.occupations, 2, axis=1)

    def hamiltonian(t: Array) -> fock.FockOperator:
        return fock.compile_operator(_fock_hamiltonian(schedule(t), space), space, mode="matvec")

    def measure(ket: Array, t: Array) -> FockEDResult:
        probability = jnp.sum(jnp.abs(ket.reshape(-1, phonon.dim)) ** 2, axis=1)
        sites = probability @ (down + up)
        N_L, N_R = (jnp.sum(sites[1:], where=lead) for lead in (H.in_left_lead, ~H.in_left_lead))
        x, p, n_b, I_L, I_R = (jnp.real(fock.expect(operator, ket)) for operator in operators)
        return FockEDResult(
            t=t,
            energy=jnp.real(fock.expect(hamiltonian(t), ket)),
            n_d=sites[0],
            docc=probability @ (up[:, 0] * down[:, 0]),
            m_z=probability @ (up[:, 0] - down[:, 0]),
            x=x,
            p=p,
            n_b=n_b,
            I_L=I_L,
            I_R=I_R,
            N_L=N_L,
            N_R=N_R,
            N_tot=jnp.sum(sites),
        )

    def step(carry: tuple[Array, Array], k: Array) -> tuple[Array, Array]:
        ket = dynamics.rk4_step_t(lambda psi, t: -1j * hamiltonian(t)(psi), carry[0], k * dt, dt, scan_stages=True)
        return ket / jnp.linalg.norm(ket), (k + 1) * dt

    start = (ket / jnp.linalg.norm(ket), jnp.zeros_like(dt))
    if n_steps == 0:
        return measure(*start)
    steps, _ = dynamics.strided(n_steps, stride)
    return dynamics.record_steps(step, start, steps, lambda carry: measure(*carry))[1]


def exact_anderson_holstein_fock_ed(
    H: AndersonHolsteinHamiltonian,
    *,
    n_ph_max: int = 12,
    sector_N_up: int | None = None,
    sector_N_dn: int | None = None,
    V_bias_fn: Callable[[Array], Array] | None = None,
    bias_mode: str = "right",
    dt: float = 0.02,
    n_steps: int = 0,
    stride: int = 1,
) -> FockEDResult:
    r"""Exact ground state of a junction with at most four bath sites, and its evolution if `n_steps` is positive.

    The phonon has the states $|0\rangle, \dots, |n_{\mathrm{ph},\max} - 1\rangle$. The ground state is that of `H` in
    the sector of $N_\uparrow$ and $N_\downarrow$ electrons, dot included, or the lowest one over the numbers that
    are not given. The evolution follows the bias `V_bias_fn`, a JAX-traceable function of time as in
    `evolve_anderson_holstein`, with fourth-order Runge–Kutta steps, and is recorded every `stride` steps. The
    polaron frame and the number penalty of `H` have no influence.
    """
    if H.n_bath > 4:
        raise ValueError(f"The exact solution is limited to four bath sites, got {H.n_bath}.")
    counts = [range(H.n_bath + 2) if n is None else (n,) for n in (sector_N_dn, sector_N_up)]
    solutions = []
    for n_particles in itertools.product(*counts):
        space = _junction_space(H, n_particles, n_ph_max)
        energy, ket = fock.ground_state(fock.compile_operator(_fock_hamiltonian(H, space), space))
        solutions.append((float(energy), n_particles, ket))
    _, n_particles, ket = min(solutions, key=lambda solution: solution[0])
    return _fock_trajectory(
        _BiasSchedule(H, None, V_bias_fn or jnp.zeros_like, bias_mode),
        ket.astype(jnp.complex128),
        jnp.asarray(dt),
        n_particles=n_particles,
        n_ph_max=n_ph_max,
        n_steps=n_steps,
        stride=stride,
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
