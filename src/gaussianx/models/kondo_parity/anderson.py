"""Parity-decoupled Anderson impurity Hamiltonian, lattice builder, and spectral function."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import lattice
from ...gaussian import fermion_twist, fermions
from ...observable import spectra
from ...transformations.parity import AndersonParity
from ...vqs import FermionGaussian, fermion_field, state_gradient
from ._common import (
    SpinCorrelations,
    _mode_evolution_expect,
    _mode_evolution_expect_block,
    _parity_spin_yz,
    _symmetrize_anderson_spin,
)


class _ContactContractions(NamedTuple):
    r"""Expectation values of the impurity and its contacts from one parity pass.

    `n_d`, `docc` and `m_z` are the electron number, double occupancy and $\langle n_\uparrow - n_\downarrow \rangle$
    of the impurity, and `links` holds $2 \sum_\sigma \langle c^\dagger_{c\sigma} d_\sigma \rangle$ for every contact
    $c$. `p_z` and `p_f` are $\langle P_z \rangle$ and $\langle P_z f^\dagger f \rangle$. The adjugate and the sign of
    the reduced Pfaffian, and the Majorana covariance, give further traces with $P_z$.
    """

    n_d: Array
    docc: Array
    m_z: Array
    links: Array
    p_z: Array
    p_f: Array
    adjugate: Array
    sign: float
    Gamma_m: Array


def _contact_parity_contractions(
    Gamma_f: Array, gamma: Array, contacts: tuple[int, ...]
) -> _ContactContractions:
    r"""Evaluate the parity of the spin-up bath electrons with the impurity and the bath sites `contacts`."""
    n_m = Gamma_f.shape[-1] // 2
    L = (n_m - 1) // 2
    down, up = 1 + np.asarray(contacts), 1 + L + np.asarray(contacts)
    cdtype = jnp.result_type(Gamma_f, 1j)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    rows_l = fermion_twist.mode_majorana_rows(n_m, (0, *down, *up), dagger=True, dtype=cdtype)
    rows_r = jnp.concatenate(
        [fermion_twist.mode_majorana_rows(n_m, (0,), dagger=dagger, dtype=cdtype) for dagger in (False, True)]
    )
    p_z, table, adjugate, sign = fermion_twist.fermion_parity_2pt(
        Gamma_m, jnp.arange(1 + L, n_m, dtype=jnp.int32), rows_l, rows_r, return_adjugate=True
    )
    twisted_down, twisted_up = jnp.split(jnp.sum(table[1:], axis=1), 2)
    links = (
        (Gamma_f[n_m + up, 0] + Gamma_f[n_m + up, n_m])
        + gamma * (Gamma_f[n_m + down, 0] - Gamma_f[n_m + down, n_m])
        - (gamma * twisted_up + twisted_down)
    )
    p_z, p_f, n_f = jnp.real(p_z), jnp.real(table[0, 0]), jnp.real(Gamma_f[n_m, n_m])
    n_d, docc, m_z = 1.0 + gamma * p_f, 0.5 * (n_f + gamma * p_f), gamma * (p_z - p_f)
    return _ContactContractions(n_d, docc, m_z, links, p_z, p_f, adjugate, sign, Gamma_m)


def _spin_correlations(Gamma_f: Array, gamma: Array) -> SpinCorrelations:
    r"""Impurity–bath spin correlations $C_\alpha(j)$ in the `AndersonParity` frame of sector `gamma`.

    Depends only on the fermionic covariance `Gamma_f` in mode order
    $(f, c_\downarrow, c_\uparrow)$. Shared by `AndersonParityHamiltonian` and
    `AndersonHolsteinHamiltonian`, whose polaron unitary commutes with both spins.
    """
    n_modes = Gamma_f.shape[-1] // 2
    L = (n_modes - 1) // 2

    # C_x(j) = (gamma / 4) <f f† (c†_{j,up} c_{j,dn} + c†_{j,dn} c_{j,up})> via exact Wick:
    # <f f† c†_a c_b> = Gamma_f[0, 0] rho_{ab} - Gamma_f[0, a] rho_{0, b} + Gamma_f[0, n+b] Gamma_f[n, a]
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
    cx_up_dn = _wick_ffdag_cdag_c(idx_up, idx_dn)
    cx_dn_up = _wick_ffdag_cdag_c(idx_dn, idx_up)
    chi_x = 0.25 * gamma * jnp.real(cx_up_dn + cx_dn_up)

    # C_y, C_z via P_z (1 - f† f) = (P_z + P_{zf}) / 2:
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
    M_ps = 0.5 * (M_pz + M_pzf)  # <P_z (1 - f† f) c†_a c_b> on bath modes (dn, up)

    return SpinCorrelations.from_components(chi_x, *_parity_spin_yz(M_ps, gamma))


def _mean_field_spectrum(
    Gamma_f: Array,
    H_f: Array,
    unitary: AndersonParity,
    *,
    delta: float,
    t_max: float,
    n_t: int,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    r"""Particle and hole parts of the mean-field impurity spectral function (`1904.00932` App. C).

    The electron operator of the impurity is a sum of two Majorana operators of $f$, one of them times $P_z$, so its
    Green's function has four terms for particles and four for holes. For the mean-field Nambu matrix `H_f` and the
    covariance `Gamma_f` in the frame `unitary`, returns the function
    $(\omega_>, \omega_<) \mapsto \mathcal{A}^>(\omega_>) + \mathcal{A}^<(\omega_<)$ with the Lorentzian broadening
    `delta`:

    - Three terms are sums over the eigenvalues $w_k$ of `H_f`: $\sum_k c^>_k / (\omega - w_k + i\delta)$ for
      particles and $\sum_k c^<_k / (\omega + w_k + i\delta)$ for holes.
    - The term with two factors $P_z$ is the expectation of the time evolution of all modes. It is sampled at the
      times $j\,t_{\max} / n_t$ and transformed.
    """
    Gamma_f, H_f = (np.asarray(x, dtype=np.complex128) for x in (Gamma_f, H_f))
    n = len(Gamma_f) // 2
    L = (n - 1) // 2
    gamma = float(unitary.sector_sign)
    H_f = 0.5 * (H_f + H_f.conj().T)
    levels, V = np.linalg.eigh(H_f)

    # The contractions <P_z C C†> and <C P_z C†>: P_z changes the sign of the spin-up bath modes.
    Gamma_m = fermions.majorana_covariance(jnp.asarray(Gamma_f))
    rows = fermion_twist.nambu_majorana_rows(n, doubled=True)
    bath_up = jnp.arange(1 + L, n, dtype=jnp.int32)
    left = np.asarray(unitary.parity_moments_rows(Gamma_m, bath_up, *rows, is_majorana=True)[1])
    signs = np.tile(np.where(np.arange(n) > L, -1.0, 1.0), 2)
    middle = signs[:, None] * left

    plus, minus = np.zeros((2, 2 * n))
    plus[[0, n]], minus[[0, n]] = 1.0, (1.0, -1.0)
    overlap, created = minus @ V, V.conj().T @ (middle @ plus)
    particles = overlap * (V.conj().T @ (Gamma_f @ minus) + gamma * created)
    particles += gamma * (plus @ left @ V) * overlap.conj()
    holes = (minus @ Gamma_f @ V - gamma * (plus @ middle @ V)) * overlap.conj() - gamma * overlap * created

    # The two factors P_z reflect the Hamiltonian, and f + f† reflects one Majorana operator of the state.
    reflected = signs[:, None] * H_f * signs
    energies, modes = np.linalg.eigh(reflected)
    energies, modes = np.maximum(energies[n:], 0.0), modes[:, n:]
    basis = np.concatenate((modes, np.roll(modes, n, axis=0).conj()), axis=1)
    flip = np.where(np.arange(2 * n) == 0, -1.0, 1.0)
    state = np.asarray(fermions.nambu_covariance(flip[:, None] * Gamma_m * flip))
    state = np.asarray(fermions.majorana_covariance(jnp.asarray(basis.conj().T @ state @ basis)))
    dt = t_max / n_t
    times = jnp.asarray(dt * np.arange(n_t + 1))
    if max(np.max(np.abs(state[:n, :n])), np.max(np.abs(state[n:, n:]))) < 1e-12:
        evolution = _mode_evolution_expect_block(jnp.asarray(state[:n, n:]), jnp.asarray(energies), times)
    else:
        evolution = _mode_evolution_expect(jnp.asarray(state), jnp.asarray(energies), times)

    def spectrum(particle: np.ndarray, hole: np.ndarray) -> np.ndarray:
        total = np.zeros_like(particle)
        parts = ((particle, levels, particles, evolution), (hole, -levels, holes, evolution.conj()))
        for omega, poles, weights, signal in parts:
            resolvent = np.sum(0.25 * weights / (omega[:, None] + 1j * delta - poles), axis=1)
            _, tail = spectra.absorption(0.25 * signal, dt, eta=delta, omega_grid=omega, pi_norm=True)
            total += np.asarray(tail) - resolvent.imag / math.pi
        return total

    return spectrum


# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonParityHamiltonian:
    r"""Parity-decoupled pure Anderson impurity Hamiltonian (`1904.00932` Eqs. 19–20, $g = 0$).

    Mode ordering ($n_{\mathrm{modes}} = 1 + 2L$):

    - index `0`: effective impurity charge/spin fermion $f_\gamma$,
    - indices `1 .. L`: bath spin-down $c_{0 \dots L-1, \downarrow}$,
    - indices `1+L .. 2L`: bath spin-up $c_{0 \dots L-1, \uparrow}$.

    Uses `AndersonParity` and root-free `fermion_parity_2pt` so energy, exact
    observables ($\langle n_d \rangle$, $m_z$, $\mathrm{SU}(2)$-symmetric $C_{x,y,z}$),
    and the mean-field spectral function $\mathcal{A}(\omega)$ remain smooth even at
    $\langle P_z \rangle = 0$.
    """

    h_bath: Array
    eps_d: Array
    U: Array
    V: Array
    hz: Array
    gamma: Array
    hybrid_site: int = field(default=0, metadata={"static": True})
    spin_symmetric: bool = field(default=False, metadata={"static": True})
    sector = "fermion"
    complex_frame = True

    def __post_init__(self):
        if (
            self.spin_symmetric
            and not isinstance(self.hz, jax.core.Tracer)
            and bool(jnp.any(self.hz != 0))
        ):
            raise ValueError("spin_symmetric=True requires zero Zeeman field (hz == 0).")

    @classmethod
    def create(
        cls,
        h_bath: Array,
        *,
        eps_d: float | Array,
        U: float | Array,
        V: float | Array,
        hz: float | Array = 0.0,
        gamma: float | Array = 1.0,
        hybrid_site: int = 0,
        spin_symmetric: bool = False,
    ) -> "AndersonParityHamiltonian":
        h = jnp.asarray(h_bath)
        dtype = jnp.result_type(h, eps_d, U, V, hz, gamma)
        rdtype = jnp.finfo(dtype).dtype if jnp.issubdtype(dtype, jnp.complexfloating) else dtype
        return cls(
            h_bath=h.astype(dtype),
            eps_d=jnp.asarray(eps_d, dtype=rdtype),
            U=jnp.asarray(U, dtype=rdtype),
            V=jnp.asarray(V, dtype=rdtype),
            hz=jnp.asarray(hz, dtype=rdtype),
            gamma=jnp.asarray(gamma, dtype=rdtype),
            hybrid_site=hybrid_site,
            spin_symmetric=spin_symmetric,
        )

    @property
    def n_bath(self) -> int:
        return int(self.h_bath.shape[0])

    @property
    def bath_up_indices(self) -> tuple[int, ...]:
        L = self.n_bath
        return tuple(range(1 + L, 1 + 2 * L))

    @property
    def unitary(self) -> AndersonParity:
        return AndersonParity(sector_sign=self.gamma)

    def energy(self, state: FermionGaussian) -> Array:
        r"""Exact parity-decoupled Anderson energy $\langle H_2 \rangle_G$ (`1904.00932` Eqs. 19–20)."""
        Gamma_f = (
            _symmetrize_anderson_spin(state.Gamma_f, self.gamma)
            if self.spin_symmetric
            else state.Gamma_f
        )
        n_modes = Gamma_f.shape[-1] // 2
        L = (n_modes - 1) // 2
        rho = Gamma_f[n_modes:, n_modes:]
        E_bath = jnp.real(jnp.sum(self.h_bath * (rho[1 : 1 + L, 1 : 1 + L] + rho[1 + L :, 1 + L :])))
        contact = _contact_parity_contractions(Gamma_f, self.gamma, (self.hybrid_site,))
        E_dot = self.eps_d * contact.n_d + self.U * contact.docc - self.hz * contact.m_z
        return E_bath + E_dot + self.V * jnp.real(contact.links[0])

    def impurity_occupancy(self, state: FermionGaussian) -> Array:
        r"""Exact impurity occupancy $\langle n_d \rangle = 1 + \gamma \langle P_z f^\dagger f \rangle$."""
        return self.unitary.impurity_charge(state.Gamma_f)

    def impurity_mz(self, state: FermionGaussian) -> Array:
        r"""Exact impurity spin polarization $m_z = \langle n_{d\uparrow} - n_{d\downarrow} \rangle = \gamma \langle P_z (1 - f^\dagger f) \rangle$."""
        return self.unitary.impurity_mz(state.Gamma_f)

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""Exact $\mathrm{SU}(2)$-symmetric $C_\alpha(j) = \langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$.

        Uses the exact operator identity $P_z (1 - f^\dagger f) = (P_z + P_{z,f}) / 2$
        so $C_y$ and $C_z$ reduce to two root-free, division-free real parity 2-pt tables.
        """
        return _spin_correlations(state.Gamma_f, self.gamma)

    def mean_field_nambu(self, state: FermionGaussian) -> Array:
        r"""Mean-field Nambu Hamiltonian $H_f = 2\,\partial E / \partial \Gamma_f$ ($H_{\mathrm{MF}} = \frac{1}{2} C^\dagger H_f C$)."""
        st_c = state.evolution_state(self, real_time=True)
        return fermion_field(state_gradient(st_c, self, None))

    def spectral_function(
        self,
        state: FermionGaussian,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 250.0,
        n_t: int = 2500,
    ) -> Array:
        r"""Mean-field impurity spectral function $\mathcal{A}(\omega) = -\mathrm{Im}\, G_R(\omega) / \pi$ (`1904.00932` App. C).

        Computes $G_R(t) = -i\theta(t)\big(\langle F(t) F^\dagger \rangle + \langle F^\dagger F(t) \rangle\big)$
        with $F = \frac{1}{2}\big[\gamma(f^\dagger - f) - P_z(f^\dagger + f)\big]$:

        - Terms $g_{1,2,3}$ and $l_{1,2,3}$ are evaluated analytically in frequency space
          via exact eigendecomposition of the mean-field Nambu matrix $H_f$.
        - Terms $g_4(t)$ and $l_4(t)$ are evaluated via the exact parity-twisted expectation
          $\langle \bar{\psi} | \exp(\mp i \sum_k \varepsilon_k n_k t) | \bar{\psi} \rangle$
          and Fourier-transformed with Lorentzian broadening $\delta$ (`delta`).
        """
        spectrum = _mean_field_spectrum(
            state.Gamma_f, self.mean_field_nambu(state), self.unitary, delta=delta, t_max=t_max, n_t=n_t
        )
        w = np.asarray(omega, dtype=np.float64)
        return jnp.asarray(spectrum(w, w))


def anderson_chain(
    N_bath: int,
    eps_d: float,
    U: float,
    V: float,
    *,
    t_0: float = 1.0,
    mu: float = 0.0,
    hz: float = 0.0,
    gamma: float = 1.0,
    two_leads: bool = False,
    spin_symmetric: bool = False,
) -> AndersonParityHamiltonian:
    r"""1D OBC bath of `N_bath` sites coupled at site 0 to an Anderson impurity (`1904.00932`).

    If `two_leads=True`, folds two symmetric leads coupled equally by $V$ into the
    single coupled even channel with $V_{\mathrm{eff}} = \sqrt{2}\,V$ (so correlations
    with one physical lead equal $\frac{1}{2} C_\alpha^{\mathrm{even}}$).
    """
    h = lattice.open_chain_hopping(N_bath, t=t_0) - mu * jnp.eye(
        N_bath, dtype=jnp.float64
    )
    V_eff = math.sqrt(2.0) * V if two_leads else V
    return AndersonParityHamiltonian.create(
        h,
        eps_d=eps_d,
        U=U,
        V=V_eff,
        hz=hz,
        gamma=gamma,
        hybrid_site=0,
        spin_symmetric=spin_symmetric,
    )
