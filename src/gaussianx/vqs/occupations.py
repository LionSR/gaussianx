"""Fock amplitudes and exact samples of Gaussian and non-Gaussian fermionic kets."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fock_slater, pfaffian
from ..transformations.fock_unitary import SpinControlledRotation
from .composite import NonGaussian
from .gaussian_sum import GaussianSum, HFBKet, SlaterKet
from .slater import SpinSlater


__all__ = ["log_amplitude", "log_slater", "sample"]


def _complex_log(sign: Array, logabs: Array) -> Array:
    dtype = jnp.result_type(logabs, 1j)
    return logabs + jnp.log(sign.astype(dtype))


def log_slater(orbitals: Array, bits: Array) -> Array:
    r"""$\ln\det W[I,:]$ of one orbital frame at the occupied sites $I$ of `bits`."""
    occupied = fock_slater.bits_to_indices(bits, orbitals.shape[-1])
    return _complex_log(*fock_slater.slater_fock_log_amplitude(orbitals, occupied))


def log_amplitude(ket: Any, n: Array, *, n_particles: int | None = None) -> Array:
    r"""Return $\ln\langle n|\psi\rangle$ for occupations `n` of shape `(..., n_modes)`.

    The basis state is $|n\rangle=\prod_i (c_i^\dagger)^{n_i}|0\rangle$ with modes in
    increasing order, down before up. Every row must have the particle numbers of
    the ket. The result is complex and carries the sign or phase of the amplitude;
    at a node its real part is $-\infty$.

    Parameters
    ----------
    ket : SpinSlater, SlaterKet, HFBKet, NonGaussian or GaussianSum
        A `NonGaussian` ket must be a `SpinSlater` dressed by a `SpinControlledRotation`.
        A `GaussianSum` may contain any of the Gaussian kets. An `HFBKet` needs an invertible
        `U`; a state with a fully occupied mode has none, and is evaluated by `fock.lift` instead.
    n : Array
        Occupations equal to zero or one.
    n_particles : int, optional
        Even particle number at which an `HFBKet` is evaluated. Required for
        paired kets, whose particle number is not fixed.
    """
    n = jnp.asarray(n)
    if isinstance(ket, GaussianSum):
        logs = jax.vmap(lambda b: log_amplitude(b, n, n_particles=n_particles))(ket.branches)
        shift = jax.lax.stop_gradient(jnp.max(logs.real, axis=0))
        shift = jnp.where(jnp.isfinite(shift), shift, 0.0)
        return jnp.log(jnp.tensordot(ket.coeffs.astype(logs.dtype), jnp.exp(logs - shift), 1)) + shift
    bits = n.astype(jnp.int32)
    if isinstance(ket, SpinSlater):
        down, up = jnp.split(bits, 2, axis=-1)
        return log_slater(ket.down, down) + log_slater(ket.up, up)
    if isinstance(ket, SlaterKet):
        return log_slater(ket.orbitals, bits)
    if isinstance(ket, NonGaussian):
        U, ref = ket.transformation, ket.reference
        if not (isinstance(U, SpinControlledRotation) and isinstance(ref, SpinSlater)):
            raise TypeError("Only a SpinSlater dressed by a SpinControlledRotation has a Fock amplitude here.")
        down, up = jnp.split(bits, 2, axis=-1)
        W_dn, W_up, chi = U.rotated_frames(ref.down, ref.up, down, up)
        value = log_slater(W_dn, down) + log_slater(W_up, up)
        return value if chi is None else value + 1j * chi
    if isinstance(ket, HFBKet):
        if n_particles is None or n_particles % 2:
            raise ValueError("A paired ket needs an even n_particles.")
        if not isinstance(ket.U, jax.core.Tracer) and jnp.linalg.cond(ket.U) > 1 / jnp.finfo(ket.U.dtype).eps:
            raise ValueError("U is singular because a mode is fully occupied; use fock.lift for this state.")
        # |U, V> = det(U)^* / |det U|^(1/2) exp(c^† (V U^{-1})^* c^† / 2) |0>.
        Z = jnp.linalg.solve(ket.U.mT, ket.V.mT).mT.conj()
        sign, logabs = jnp.linalg.slogdet(ket.U)
        occupied = fock_slater.bits_to_indices(bits, n_particles)
        block = Z[occupied[..., :, None], occupied[..., None, :]]
        value = _complex_log(*pfaffian.slogpf(block))
        return value + _complex_log(sign.conj(), logabs / 2)
    raise TypeError(f"No Fock amplitude for {type(ket).__name__}.")


@partial(jax.jit, static_argnames="n_samples")
def sample(ket: Any, key: Array, n_samples: int) -> tuple[Array, Array]:
    r"""Draw independent occupations from $|\langle n|\psi\rangle|^2$ and return their log-probabilities.

    For a `NonGaussian` ket the rotation carries samples of the reference to samples of
    $U|\psi_0\rangle$: the down spins are drawn first and select the up orbitals. The
    orbitals must be orthonormal. The occupations have shape `(n_samples, 2 * n_sites)`.
    """
    if isinstance(ket, SpinSlater):
        key_down, key_up = jax.random.split(key)
        down = fock_slater.sample_slater_fock(key_down, ket.down, n_samples)
        up = fock_slater.sample_slater_fock(key_up, ket.up, n_samples)
        n_sites = ket.down.shape[0]
        bits = [fock_slater.indices_to_bits(s.sorted_indices, n_sites) for s in (down, up)]
        return jnp.concatenate(bits, axis=-1), down.log_prob + up.log_prob
    if isinstance(ket, NonGaussian) and isinstance(ket.transformation, SpinControlledRotation):
        draws = ket.transformation.sample_joint(key, ket.reference, n_samples)
        return jnp.concatenate((draws.bits_dn, draws.bits_up), axis=-1), draws.log_prob
    raise TypeError(f"No exact sampler for {type(ket).__name__}.")
