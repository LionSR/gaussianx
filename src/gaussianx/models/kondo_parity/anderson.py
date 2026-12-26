"""Anderson impurity between leads after the parity decoupling: energy, observables, and spectral function."""

import math
from collections.abc import Callable
from copy import replace
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import block_diag

from ... import lattice
from ...gaussian import bosons, fermion_twist, fermions
from ...observable import spectra
from ...operator.terms import OperatorSum, OperatorWord, fermion_quadratic_word
from ...vqs import FermionGaussian, state_gradient
from ._common import SpinCorrelations, _exchange_correlations


class AndersonObservables(NamedTuple):
    r"""Energy, impurity and leads of an Anderson model.

    `n_d` is the number of electrons on the impurity, `docc` its double occupancy, and `m_z` is
    $\langle n_{d\uparrow} - n_{d\downarrow} \rangle$. `lead_numbers` and `currents` have one entry for every lead, the
    number of its electrons and the rate at which this number grows. A positive current leaves the impurity.
    """

    energy: Array
    n_d: Array
    docc: Array
    m_z: Array
    lead_numbers: Array
    currents: Array


class _Impurity(NamedTuple):
    r"""Charge and spin of the impurity, and $2 \sum_\sigma \langle c^\dagger_\sigma d_\sigma \rangle$ per contact."""

    n_d: Array
    docc: Array
    m_z: Array
    links: Array


@jax.jit
def _mode_evolution_expect(Gamma_m: Array, energies: Array, times: Array) -> Array:
    r"""$\langle \exp(-i t \sum_k \varepsilon_k n_k) \rangle_G$ at every time, from Pfaffians."""
    return jax.vmap(lambda t: fermion_twist.fermion_twisted_expect(Gamma_m, -t * energies))(times)


@jax.jit
def _mode_evolution_expect_block(M: Array, energies: Array, times: Array) -> Array:
    r"""`_mode_evolution_expect` from determinants, if the Majorana covariance is $(0, M; -M^{\mathsf{T}}, 0)$."""

    def expect(t: Array) -> Array:
        phase = jnp.exp(-1j * t * energies)
        return jnp.linalg.det(0.5 * (jnp.diag(1.0 + phase) - (1.0 - phase)[:, None] * M))

    return jax.vmap(expect)(times)


def _mean_field_spectrum(
    Gamma_f: Array,
    H_f: Array,
    gamma: Array,
    *,
    delta: float,
    t_max: float,
    n_t: int,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    r"""Particle and hole parts of the mean-field impurity spectral function (`1904.00932` App. C).

    The electron operator of the impurity is a sum of two Majorana operators of $f$, one of them times $P_z$, so its
    Green's function has four terms for particles and four for holes. For the mean-field Nambu matrix `H_f` and the
    covariance `Gamma_f` in the sector `gamma`, returns the function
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
    gamma = float(gamma)
    H_f = 0.5 * (H_f + H_f.conj().T)
    levels, V = np.linalg.eigh(H_f)

    # The contractions <P_z C C†> and <C P_z C†>: P_z changes the sign of the spin-up bath modes.
    Gamma_m = fermions.majorana_covariance(jnp.asarray(Gamma_f))
    rows = fermion_twist.nambu_majorana_rows(n, doubled=True)
    bath_up = jnp.arange(1 + L, n, dtype=jnp.int32)
    left = np.asarray(fermion_twist.fermion_parity_2pt(Gamma_m, bath_up, *rows)[1])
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class AndersonParityHamiltonian:
    r"""Anderson impurity coupled to one or several leads, in the frame of `AndersonParity` (`1904.00932` Eqs. 19–20).

    $$
    H = \sum_{ij\sigma} h_{ij} c^\dagger_{i\sigma} c_{j\sigma} + \varepsilon_d n_d + U n_{d\uparrow} n_{d\downarrow}
    - h_z (n_{d\uparrow} - n_{d\downarrow}) + \sum_{a\sigma} \big(V_a c^\dagger_{a\sigma} d_\sigma + \mathrm{h.c.}\big)
    $$

    The states are Gaussian states of $1 + 2L$ modes: the fermion $f$ of the impurity, then the $L$ sites of the
    bath with spin $\downarrow$ and with spin $\uparrow$. With the parity $P_z = \exp(i\pi N_{\uparrow,\mathrm{bath}})$,
    the impurity has $n_d = 1 + \gamma P_z f^\dagger f$ electrons and the spin
    $n_{d\uparrow} - n_{d\downarrow} = \gamma P_z (1 - f^\dagger f)$. The conserved sign $\gamma$ is $+1$ for an odd
    number of electrons with spin $\uparrow$ and $-1$ for an even one. All expectation values are smooth where
    $\langle P_z \rangle = 0$, as in a singlet.

    Parameters
    ----------
    h_bath : Array
        Hopping $h$ of all leads, of shape `(L, L)`.
    eps_d, U, hz : Array
        Level, repulsion and Zeeman field of the impurity.
    V : Array
        Hybridization with every contact, of shape `(len(contacts),)`.
    gamma : Array
        Sector $\gamma = \pm 1$.
    contacts : tuple of int
        Bath site of every lead that couples to the impurity.
    lead_sizes : tuple of int
        Number of sites of every lead, in the order of the bath sites.
    """

    h_bath: Array
    eps_d: Array
    U: Array
    V: Array
    hz: Array
    gamma: Array
    contacts: tuple[int, ...] = field(metadata={"static": True})
    lead_sizes: tuple[int, ...] = field(metadata={"static": True})
    sector = "fermion"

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
        contacts: tuple[int, ...] = (0,),
        lead_sizes: tuple[int, ...] | None = None,
    ) -> "AndersonParityHamiltonian":
        """Convert all numbers to one precision. `V` may be one value for all contacts. Equal leads are the default."""
        h, V = jnp.asarray(h_bath), jnp.asarray(V)
        L, n_leads = h.shape[0], len(contacts)
        sizes = (L // n_leads,) * n_leads if lead_sizes is None else tuple(lead_sizes)
        if len(sizes) != n_leads or sum(sizes) != L:
            raise ValueError(f"Leads of {sizes} sites do not match {n_leads} contacts and {L} bath sites.")
        numbers = dict(eps_d=eps_d, U=U, hz=hz, gamma=gamma)
        real = jnp.finfo(jnp.result_type(h, V, *numbers.values())).dtype
        return cls(
            h_bath=h.astype(jnp.result_type(h, real)),
            V=jnp.broadcast_to(V.astype(jnp.result_type(V, real)), (n_leads,)),
            **{name: jnp.asarray(value, dtype=real) for name, value in numbers.items()},
            contacts=tuple(contacts),
            lead_sizes=sizes,
        )

    @property
    def n_bath(self) -> int:
        return self.h_bath.shape[0]

    @property
    def n_modes(self) -> int:
        return 1 + 2 * self.n_bath

    def with_bias(self, *mu: float | Array) -> "AndersonParityHamiltonian":
        r"""Lower the levels of every lead by its chemical potential, one value for each lead."""
        if len(mu) != len(self.lead_sizes):
            raise ValueError(f"Expected {len(self.lead_sizes)} chemical potentials, got {len(mu)}.")
        levels = jnp.concatenate([jnp.full(n, m) for n, m in zip(self.lead_sizes, mu, strict=True)])
        return replace(self, h_bath=self.h_bath - jnp.diag(levels).astype(self.h_bath.dtype))

    def _impurity(self, Gamma_f: Array) -> _Impurity:
        r"""The impurity and its links to the contacts, from one evaluation of the parity $P_z$.

        In the decoupled frame,
        $2 \sum_\sigma c^\dagger_\sigma d_\sigma = c^\dagger_\uparrow (f^\dagger + f) + \gamma c^\dagger_\downarrow
        (f^\dagger - f) - P_z (c^\dagger_\downarrow + \gamma c^\dagger_\uparrow)(f^\dagger + f)$ for every site.
        """
        n_m, L, gamma = self.n_modes, self.n_bath, self.gamma
        down, up = 1 + np.asarray(self.contacts), 1 + L + np.asarray(self.contacts)
        cdtype = jnp.result_type(Gamma_f, 1j)
        rows_l = fermion_twist.mode_majorana_rows(n_m, (0, *down, *up), dagger=True, dtype=cdtype)
        rows_r = jnp.concatenate(
            [fermion_twist.mode_majorana_rows(n_m, (0,), dagger=dagger, dtype=cdtype) for dagger in (False, True)]
        )
        p_z, table = fermion_twist.fermion_parity_2pt(
            fermions.majorana_covariance(Gamma_f), jnp.arange(1 + L, n_m), rows_l, rows_r
        )
        twisted_down, twisted_up = jnp.split(jnp.sum(table[1:], axis=1), 2)
        links = (
            (Gamma_f[n_m + up, 0] + Gamma_f[n_m + up, n_m])
            + gamma * (Gamma_f[n_m + down, 0] - Gamma_f[n_m + down, n_m])
            - (twisted_down + gamma * twisted_up)
        )
        p_z, p_f, n_f = jnp.real(p_z), jnp.real(table[0, 0]), jnp.real(Gamma_f[n_m, n_m])
        return _Impurity(1.0 + gamma * p_f, 0.5 * (n_f + gamma * p_f), gamma * (p_z - p_f), links)

    def _energy_and_impurity(self, Gamma_f: Array) -> tuple[Array, _Impurity]:
        impurity = self._impurity(Gamma_f)
        L, rho = self.n_bath, Gamma_f[self.n_modes + 1 :, self.n_modes + 1 :]
        bath = jnp.sum(self.h_bath * (rho[:L, :L] + rho[L:, L:])).real
        dot = self.eps_d * impurity.n_d + self.U * impurity.docc - self.hz * impurity.m_z
        return bath + dot + jnp.sum(self.V * impurity.links).real, impurity

    def energy(self, state: FermionGaussian) -> Array:
        r"""Expectation value of $H$."""
        return self._energy_and_impurity(state.Gamma_f)[0]

    def observables(self, state: FermionGaussian) -> AndersonObservables:
        """Energy, charge and spin of the impurity, and the electrons and currents of the leads."""
        energy, impurity = self._energy_and_impurity(state.Gamma_f)
        down, up = jnp.split(jnp.diagonal(state.Gamma_f).real[self.n_modes + 1 :], 2)
        leads = jnp.split(down + up, np.cumsum(self.lead_sizes)[:-1])
        return AndersonObservables(
            energy,
            impurity.n_d,
            impurity.docc,
            impurity.m_z,
            lead_numbers=jnp.stack([jnp.sum(sites) for sites in leads]),
            currents=(self.V * impurity.links).imag,
        )

    def spin_correlations(self, state: FermionGaussian) -> SpinCorrelations:
        r"""$\langle (d^\dagger \sigma^\alpha d)(c_j^\dagger \sigma^\alpha c_j) \rangle / 4$ for every bath site $j$."""
        Gamma_f, n_modes, L = state.Gamma_f, self.n_modes, self.n_bath

        # Both tables contain the projector f f† = 1 - f† f. By Wick's rule <f f† c†_a c_b> is:
        rho = Gamma_f[n_modes:, n_modes:]
        plain = (
            Gamma_f[0, 0] * rho[1:, 1:]
            - jnp.outer(Gamma_f[0, 1:n_modes], rho[0, 1:])
            + jnp.outer(Gamma_f[n_modes, 1:n_modes], Gamma_f[0, n_modes + 1 :])
        )

        # With P_z in front, use P_z (1 - f† f) = (P_z + P_z P_f) / 2 with P_f = 1 - 2 f† f.
        cdtype = jnp.result_type(Gamma_f, 1j)
        Gamma_m = fermions.majorana_covariance(Gamma_f)
        bath = jnp.arange(1, n_modes, dtype=jnp.int32)
        rows_cdag = fermion_twist.mode_majorana_rows(n_modes, bath, dagger=True, dtype=cdtype)
        rows_c = fermion_twist.mode_majorana_rows(n_modes, bath, dagger=False, dtype=cdtype)
        up = jnp.arange(1 + L, 1 + 2 * L, dtype=jnp.int32)
        up_f = jnp.concatenate([jnp.zeros(1, dtype=jnp.int32), up])
        _, twisted_up = fermion_twist.fermion_parity_2pt(Gamma_m, up, rows_cdag, rows_c)
        _, twisted_up_f = fermion_twist.fermion_parity_2pt(Gamma_m, up_f, rows_cdag, rows_c)
        chi = _exchange_correlations(plain, 0.5 * (twisted_up + twisted_up_f), self.gamma)
        return SpinCorrelations.from_components(*jnp.linalg.diagonal(chi).real)

    def spin_number_moments(self, state: FermionGaussian) -> tuple[Array, Array]:
        r"""$\langle N_\sigma \rangle$ and $\langle N_\sigma^2 \rangle$ of all electrons, for both spins.

        The impurity contributes $n_{d\uparrow} = (1 + \gamma P_z) / 2$ and
        $n_{d\downarrow} = (1 - \gamma P_z P_f) / 2$ with $P_f = 1 - 2 f^\dagger f$.
        """
        n_m, L, gamma = self.n_modes, self.n_bath, self.gamma
        down, up = slice(1, 1 + L), slice(1 + L, n_m)
        density, fluctuations = fermions.density_correlations(state.Gamma_f)
        bath = jnp.stack([jnp.sum(density[spin]) for spin in (down, up)])
        bath_square = bath**2 + jnp.stack([jnp.sum(fluctuations[spin, spin]) for spin in (down, up)])

        Gamma_m = fermions.majorana_covariance(state.Gamma_f)
        no_rows = jnp.zeros((0, 2 * n_m), dtype=Gamma_m.dtype)
        up_modes = jnp.arange(1 + L, n_m)
        up_and_f = jnp.concatenate([jnp.zeros(1, dtype=up_modes.dtype), up_modes])
        # <P_z N> for the bath electrons with spin up, whose modes P_z contains.
        p_z, _, adjugate, sign = fermion_twist.fermion_parity_2pt(
            Gamma_m, up_modes, no_rows, no_rows, return_adjugate=True
        )
        twisted_up = 0.5 * L * p_z - 0.5 * sign * jnp.trace(adjugate[:L, L:])
        # <P_z P_f N> for those with spin down, which commute with both parities.
        p_zf, _, adjugate, sign = fermion_twist.fermion_parity_2pt(
            Gamma_m, up_and_f, no_rows, no_rows, return_adjugate=True
        )
        columns = Gamma_m[:, bosons.blocked_indices(n_m, up_and_f)]
        first, second = columns[down], columns[n_m:][down]
        twisted_down = p_zf * bath[0] + 0.5 * sign * jnp.sum((first @ adjugate) * second)

        number = bath + 0.5 * (1.0 + gamma * jnp.stack([-p_zf, p_z]))
        return number, number + gamma * jnp.stack([-twisted_down, twisted_up]) + bath_square

    def spectral_function(
        self,
        state: FermionGaussian,
        omega: Array,
        *,
        delta: float = 0.01,
        t_max: float = 250.0,
        n_t: int = 2500,
    ) -> Array:
        r"""Spectral function $-\mathrm{Im}\, G_R(\omega) / \pi$ of the impurity (`1904.00932` App. C).

        The time evolution is that of the mean-field Hamiltonian, and `delta` is the Lorentzian broadening. One part of
        the Green's function is sampled at `n_t` time steps up to `t_max`.
        """
        H_f = fermions.mean_field_hamiltonian(
            state_gradient(state.evolution_state(self, real_time=True), self).Gamma_f
        )
        spectrum = _mean_field_spectrum(state.Gamma_f, H_f, self.gamma, delta=delta, t_max=t_max, n_t=n_t)
        w = np.asarray(omega, dtype=np.float64)
        return jnp.asarray(spectrum(w, w))

    def laboratory_operator(self) -> OperatorSum:
        r"""$H$ in the laboratory frame, for exact solutions of small systems.

        It acts on the impurity and the $L$ bath sites with spin $\downarrow$, then on the same sites with spin
        $\uparrow$, for example in the space `fock.FermionFock(2 * (1 + L), (n_down, n_up))`.
        """
        coupling = jnp.zeros(self.n_bath, dtype=self.V.dtype).at[np.asarray(self.contacts)].add(self.V)

        def hopping(level: Array) -> Array:
            return jnp.block([[level[None, None], coupling.conj()[None]], [coupling[:, None], self.h_bath]])

        matrix = block_diag(hopping(self.eps_d + self.hz), hopping(self.eps_d - self.hz))
        repulsion = jnp.zeros(1 + self.n_bath, dtype=self.U.dtype).at[0].set(self.U)
        return fermion_quadratic_word(matrix, kind="fermion_hopping", sector="fermion") + OperatorWord(
            kind="hubbard_onsite", sector="fermion", coeff=repulsion
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinNumberPenalty:
    r"""$H + \Lambda \sum_\sigma (\hat{N}_\sigma - n_\sigma)^2$ with the numbers of both spins (`1904.00932` App. D).

    $H$ conserves both numbers, but a Gaussian state in the decoupled frame is not an eigenstate of them, and their mean
    values drift in the variational evolution. The penalty suppresses this drift. `hamiltonian` is an
    `AndersonParityHamiltonian` or `AndersonHolsteinHamiltonian`, and `numbers` holds $(n_\downarrow, n_\uparrow)$.
    """

    hamiltonian: Any
    strength: Array
    numbers: Array

    @property
    def sector(self) -> str:
        return self.hamiltonian.sector

    def with_bias(self, *mu: float | Array) -> "SpinNumberPenalty":
        """The same penalty for the Hamiltonian with the chemical potentials `mu` of the leads."""
        return replace(self, hamiltonian=self.hamiltonian.with_bias(*mu))

    def observables(self, state: Any) -> NamedTuple:
        """Observables of the Hamiltonian, whose energy does not contain the penalty."""
        return self.hamiltonian.observables(state)

    def energy(self, state: Any) -> Array:
        """Expectation value of the Hamiltonian with the penalty."""
        mean, square = self.hamiltonian.spin_number_moments(state)
        return self.hamiltonian.energy(state) + self.strength * jnp.sum(
            square - 2.0 * self.numbers * mean + self.numbers**2
        )


def anderson_chain(
    N_bath: int,
    eps_d: float,
    U: float,
    V: float,
    *,
    t_0: float = 1.0,
    hz: float = 0.0,
    gamma: float | None = None,
    folded: bool = False,
) -> AndersonParityHamiltonian:
    r"""Anderson impurity at the end of an open chain of `N_bath` sites (`1904.00932`).

    With `folded=True` the chain stands for two equal leads that couple by $V$ each: it is their even combination,
    with the coupling $\sqrt{2}\,V$, and the spin correlations with one lead are half of those with the chain. The
    default $\gamma = (-1)^{\lfloor N_{\mathrm{bath}} / 2 \rfloor}$ is the sector of the singlets at half filling.
    """
    return AndersonParityHamiltonian.create(
        lattice.open_chain_hopping(N_bath, t=t_0),
        eps_d=eps_d,
        U=U,
        V=math.sqrt(2.0) * V if folded else V,
        hz=hz,
        gamma=(-1.0) ** (N_bath // 2) if gamma is None else gamma,
    )


def anderson_two_leads(
    L_lead: int,
    eps_d: float,
    U: float,
    V: float | tuple[float, float],
    *,
    t_0: float = 1.0,
    hz: float = 0.0,
    gamma: float = 1.0,
) -> AndersonParityHamiltonian:
    r"""Anderson impurity between two open chains of `L_lead` sites (`1904.00932` Eqs. 1–4).

    The impurity couples to the sites `L_lead - 1` and `L_lead` in the middle, by one value `V` or by the pair
    $(V_L, V_R)$. The default $\gamma = 1$ is the sector of the singlets at half filling.
    """
    return AndersonParityHamiltonian.create(
        lattice.two_lead_hopping(L_lead, t=t_0),
        eps_d=eps_d,
        U=U,
        V=jnp.asarray(V),
        hz=hz,
        gamma=gamma,
        contacts=(L_lead - 1, L_lead),
    )
