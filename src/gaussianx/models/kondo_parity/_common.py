"""Shared types and fermion-parity helpers for `gaussianx.models.kondo_parity`."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ...gaussian import fermion_twist, fermions
from ...vqs import FermionGaussian, SlaterKet


class SpinCorrelations(NamedTuple):
    r"""Site-resolved impurity–bath spin correlations $\chi^\gamma_l = \langle \sigma_{\mathrm{imp}}^\gamma \sigma_l^\gamma \rangle / 4$."""

    chi_x: Array
    chi_y: Array
    chi_z: Array
    chi: Array
    sum_chi: Array

    @classmethod
    def from_components(
        cls, chi_x: Array, chi_y: Array, chi_z: Array, *, weights: float | Array = 1.0
    ) -> "SpinCorrelations":
        """Add the total and its sum over the lattice, where entry $l$ stands for `weights[l]` sites."""
        chi = chi_x + chi_y + chi_z
        return cls(chi_x, chi_y, chi_z, chi, jnp.sum(weights * chi))


class _BathMoments(NamedTuple):
    r"""Density matrix $\langle c_a^\dagger c_b \rangle$ and covariance of a bath state. A `normal` state has no pairing."""

    rho: Array
    Gamma_f: Array
    normal: bool


def _bath_moments(state: FermionGaussian | SlaterKet | _BathMoments) -> _BathMoments:
    """Second moments of `state`, or `state` itself if it holds them already.

    An energy with several terms forms them once, because every use of the orbitals of a Slater state
    adds a matrix product to the gradient.
    """
    if isinstance(state, _BathMoments):
        return state
    if isinstance(state, SlaterKet):
        rho = (state.orbitals @ state.orbitals.conj().mT).mT
        return _BathMoments(rho, fermions.normal_covariance(rho), True)
    n = state.Gamma_f.shape[-1] // 2
    return _BathMoments(state.Gamma_f[n:, n:], state.Gamma_f, False)


def _exchange_correlations(plain: Array, twisted: Array, sign: Array) -> Array:
    r"""$\chi^\gamma_{\alpha\beta} = \frac{1}{4}\langle \sigma^\gamma_{\mathrm{imp}}\, b_\alpha^\dagger \sigma^\gamma b_\beta \rangle$ of a decoupled impurity, with $\gamma = x, y, z$ on the first axis.

    The decoupling turns $\sigma^x_{\mathrm{imp}}$ into the conserved `sign` and leaves the bath parity $P$
    in the other two components. `plain` and `twisted` hold $\langle b_a^\dagger b_b \rangle$ and
    $\langle P\, b_a^\dagger b_b \rangle$ for the orbitals $(b_\downarrow, b_\uparrow)$.
    """
    r = plain.shape[-1] // 2
    chi_x = sign * (plain[r:, :r] + plain[:r, r:])
    chi_y = twisted[:r, r:] - twisted[r:, :r]
    chi_z = sign * (twisted[r:, r:] - twisted[:r, :r])
    return 0.25 * jnp.stack([chi_x, chi_y, chi_z])


def _site_moments(Gamma_f: Array) -> tuple[Array, Array, Array, Array]:
    r"""$\langle n_\downarrow \rangle$, $\langle n_\uparrow \rangle$, $\langle c_\uparrow^\dagger c_\downarrow \rangle$ and $\langle c_\uparrow^\dagger c_\downarrow^\dagger \rangle$ of every site."""
    m = Gamma_f.shape[-1] // 4
    rho = Gamma_f[2 * m :, 2 * m :]
    blocks = (rho[:m, :m], rho[m:, m:], rho[m:, :m], Gamma_f[3 * m :, :m])
    return tuple(jnp.diagonal(x) for x in blocks)


def _double_occupancy(
    n_dn: Array, n_up: Array, exchange: Array, pair: Array, *, pairing_only: bool
) -> Array:
    r"""$\langle n_\uparrow n_\downarrow \rangle$ of every site from its `_site_moments`, or only the pairing term of Wick's rule."""
    pairing = pair.real**2 + pair.imag**2
    if pairing_only:
        return pairing
    return n_up * n_dn - (exchange.real**2 + exchange.imag**2) + pairing


def _symmetrize_anderson_spin(Gamma_f: Array, gamma: Array) -> Array:
    r"""Matrix-free $O(n^2)$ projection $\frac{1}{2}(\Gamma_f + \tilde{W}\Gamma_f\tilde{W}^{\mathsf{T}})$ onto the spin-singlet submanifold.

    Here $\tilde{W} = \mathrm{diag}((+1, -\gamma S_{\downarrow\leftrightarrow\uparrow}),\; (-1, +\gamma S_{\downarrow\leftrightarrow\uparrow}))$
    in Nambu order $(f, c_\downarrow, c_\uparrow, f^\dagger, c_\downarrow^\dagger, c_\uparrow^\dagger)$ ($n = 1 + 2L$).
    """
    n = Gamma_f.shape[-1] // 2
    L = (n - 1) // 2

    def _apply_rows(X: Array) -> Array:
        return jnp.concatenate(
            [
                X[..., :1, :],
                -gamma * X[..., 1 + L : n, :],
                -gamma * X[..., 1 : 1 + L, :],
                -X[..., n : n + 1, :],
                gamma * X[..., n + 1 + L :, :],
                gamma * X[..., n + 1 : n + 1 + L, :],
            ],
            axis=-2,
        )

    WGWt = _apply_rows(_apply_rows(Gamma_f).mT).mT
    return 0.5 * (Gamma_f + WGWt)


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
