r"""Basis-independent fermionic pairing measures and witnesses (Kraus–Wolf–Cirac–Giedke `0810.4772`, `1005.5284`, `1305.4577`).

Provides model-independent Layer-3 pairing diagnostics usable across any
fermionic Gaussian (`FermionGaussian`) or quartet non-Gaussian (`QuartetGaussian`)
variational state in `gaussianx`.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..minimizers.riemannian import riemannian_bb
from ..vqs.gaussian import FermionGaussian
from ..vqs.quartet import QuartetGaussian


def gaussian_pairing(state: FermionGaussian) -> Array:
    r"""Basis-independent pairing $P = \frac{2}{M}\sum_{kl} |\langle a^\dagger_k a^\dagger_l\rangle|^2$ (`0810.4772`, `1005.5284` Eq. 28).

    Here $M$ is the total number of spin-orbital modes; $P > 0$ signals a paired phase
    and $P = 0$ characterizes a normal (unpaired) state.
    """
    F = state.pairing_matrix
    return (2.0 / float(state.n_modes)) * jnp.sum(jnp.abs(F) ** 2)


def gaussian_pairing_per_particle(state: FermionGaussian) -> Array:
    r"""Pairing per particle $P_{\mathrm{pp}} = \frac{2}{N_{\mathrm{tot}}} \sum_{kl} |\langle a^\dagger_k a^\dagger_l\rangle|^2$ (`1005.5284` Figs. 18–19, 22)."""
    F = state.pairing_matrix
    n_tot = jnp.real(jnp.trace(state.density_matrix))
    return (2.0 / jnp.maximum(n_tot, 1.0e-12)) * jnp.sum(jnp.abs(F) ** 2)


def pair_wavefunction_momentum(
    state: FermionGaussian, shape: tuple[int, int]
) -> Array:
    r"""Momentum-space singlet pair density $|\phi(\mathbf{k}_1, \mathbf{k}_2)|^2 = |\langle a_{\mathbf{k}_1\downarrow} a_{\mathbf{k}_2\uparrow}\rangle|^2$ (`1005.5284` Fig. 20)."""
    lx, ly = shape
    n_sites = lx * ly
    F_du = state.pairing_matrix[:n_sites, n_sites:].reshape((lx, ly, lx, ly))
    phi_k = jnp.fft.fft2(F_du, axes=(0, 1))
    phi_k = jnp.fft.fft2(phi_k, axes=(2, 3)) / float(n_sites)
    return jnp.abs(phi_k) ** 2


class PairingWitnessResult(NamedTuple):
    """Basis-optimized Kraus–Wolf–Cirac–Giedke pairing witness (`0810.4772`, `1305.4577` App. D)."""

    M_value: Array
    condensate: Array
    n_pairs: Array
    U_passive: Array
    steps: Array
    converged: Array


def pairing_witness(
    state: QuartetGaussian | FermionGaussian,
    *,
    init_U: Array | None = None,
    tol: float = 1.0e-7,
    max_steps: int = 300,
    alpha0: float = 0.5,
    key: Array | None = None,
) -> PairingWitnessResult:
    r"""Optimize the pairing witness $\mathcal{M}(\rho) = \frac{1}{N_{\mathrm{pairs}}} \max_{U_p \in \mathrm{U}(M)} \langle U_p^\dagger \hat{\Delta}^\dagger \hat{\Delta} U_p \rangle$ (`0810.4772`, `1305.4577` Eq. 17 & App. D).

    Accepts either a `QuartetGaussian` or a pure `FermionGaussian` (embedded at
    $\vec\beta = 0$). For every unpaired state $\mathcal{M}(\rho) \le 1$; values
    $\mathcal{M}(\rho) > 1$ certify fermionic pairing.
    """
    q_state = (
        QuartetGaussian.from_gaussian(state)
        if isinstance(state, FermionGaussian)
        else state
    )
    m_modes = q_state.n_modes
    n_pairs = 0.5 * q_state.n_particles()

    if init_U is None:
        if key is None:
            U0 = jnp.eye(m_modes, dtype=jnp.complex128)
        else:
            U0 = fermions.small_unitary_rotation(
                m_modes, key, jnp.complex128, scale=0.35
            )
    else:
        U0 = jnp.asarray(init_U, dtype=jnp.complex128)

    def _neg_condensate(U: Array) -> Array:
        return -q_state.expect_pair_condensate(U)

    grad_fn = jax.grad(_neg_condensate)

    def _tangent_and_slope(U: Array):
        g_eucl = grad_fn(U).conj()
        G_prod = g_eucl @ U.conj().T
        K = 0.5 * (G_prod - G_prod.conj().T)
        V = -K
        slope = -jnp.real(jnp.sum(K.conj() * K))
        return V, slope

    def _retract_fn(U: Array, V: Array, step: Array) -> Array:
        return fermions.cayley_unitary(V, step) @ U

    def _inner_fn(a: Array, b: Array) -> Array:
        return jnp.real(jnp.sum(a.conj() * b))

    sol = riemannian_bb(
        _neg_condensate,
        _tangent_and_slope,
        _retract_fn,
        U0,
        tol=tol,
        max_steps=max_steps,
        alpha0=alpha0,
        history=8,
        alpha_max=8.0,
        inner_fn=_inner_fn,
    )
    U_fin = sol.x
    cond = q_state.expect_pair_condensate(U_fin)
    return PairingWitnessResult(
        M_value=cond / jnp.maximum(n_pairs, 1.0e-12),
        condensate=cond,
        n_pairs=n_pairs,
        U_passive=U_fin,
        steps=sol.steps,
        converged=sol.converged,
    )


__all__ = [
    "PairingWitnessResult",
    "gaussian_pairing",
    "gaussian_pairing_per_particle",
    "pair_wavefunction_momentum",
    "pairing_witness",
]
