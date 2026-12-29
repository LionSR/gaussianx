r"""Two bosonic modes with pair creation, whose entanglement grows linearly, logarithmically or not at all.

The Hamiltonian is Eq. (80) of L. Hackl, E. Bianchi, R. Modak, and M. Rigol, *Entanglement production in bosonic
systems: Linear and logarithmic growth*, Phys. Rev. A **97**, 032321 (2018),
[arXiv:1710.04279](https://arxiv.org/abs/1710.04279),

$$
\hat{H}(\Delta, U) = \hat{n}_1 + \hat{n}_2 + \Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2)
  + \frac{U}{2}(\hat{n}_1^2 + \hat{n}_2^2).
$$

At $U = 0$ it is unstable for $|\Delta| > 1$, metastable at $|\Delta| = 1$ and stable for $|\Delta| < 1$. It conserves
$\hat{n}_1 - \hat{n}_2$, so a superposition $\sum_n c_n |n, n\rangle$ of pair states remains one, and evolves with the
tridiagonal matrix $H_{n, n} = 2 n + U n^2$, $H_{n, n+1} = \Delta (n + 1)$.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics
from ..gaussian import bosons

__all__ = ["pair_covariance", "pair_matrix", "pair_probabilities", "quadratic_generator"]

_SWAP = np.array([[0.0, 1.0], [1.0, 0.0]])


def quadratic_generator(delta: float) -> Array:
    r"""Generator $K = \sigma h_b$ of $\hat{H}(\Delta, 0) = \frac{1}{4} R^{\mathsf{T}} h_b R - 1$.

    The quadratures are $R = (x_1, x_2, p_1, p_2)$. The eigenvalues of $K$ are $\pm\sqrt{\Delta^2 - 1}$, each twice. The
    matrices printed in Eq. (81) have the opposite sign of $\Delta$.
    """
    return bosons.apply_sigma(jnp.eye(4) + delta * jnp.kron(jnp.diag(jnp.array([1.0, -1.0])), _SWAP))


def pair_covariance(coeffs: Array | np.ndarray) -> Array:
    r"""Covariance matrix of $\sum_n c_n |n, n\rangle$, for coefficients of any norm.

    It follows from the occupation $\sum_n |c_n|^2 n$ of a mode and the amplitude
    $\langle \hat{a}_1 \hat{a}_2 \rangle = \sum_n (n + 1)\, c_n^* c_{n+1}$ of the normalized state.
    """
    c = jnp.asarray(coeffs)
    c = c / jnp.linalg.norm(c)
    n = jnp.arange(len(c))
    diagonal = (2.0 * jnp.vdot(c, n * c).real + 1.0) * jnp.eye(2)
    pair = 2.0 * jnp.vdot(c[:-1], n[1:] * c[1:])
    x_p = pair.imag * _SWAP
    return jnp.block([[diagonal + pair.real * _SWAP, x_p], [x_p, diagonal - pair.real * _SWAP]])


def pair_matrix(delta: float, U: float, dim: int) -> tuple[Array, Array]:
    r"""Diagonal and off-diagonal of $\hat{H}(\Delta, U)$ on the pair states $|n, n\rangle$ with $n < \mathrm{dim}$."""
    n = jnp.arange(dim, dtype=float)
    return 2.0 * n + U * n**2, delta * n[1:]


@jax.jit
def _probabilities(diag, offdiag, psi, dts, counts, poles):
    """Squared moduli of the components after each of the given intervals."""

    def advance(psi, interval):
        return dynamics.tridiagonal_pade_evolve(diag, offdiag, psi, *interval, poles)

    _, samples = dynamics.record_path(
        advance, psi, (dts, counts), lambda psi: psi[:, 0].real ** 2 + psi[:, 0].imag ** 2
    )
    return samples[1:]


def pair_probabilities(
    delta: float, U: float, coeffs: Array | np.ndarray, times: Sequence[float] | Array | np.ndarray, dim: int
) -> Array:
    r"""Probabilities of the pair states $n < \mathrm{dim}$ at the given times for the start $\sum_m c_m |m, m\rangle$.

    They have the shape `(n_times, dim)` and are the eigenvalues of the reduced state of a mode, whose entropy is
    $-\sum_n p_n \ln p_n$. `coeffs` can have any norm and any length up to `dim`, and `times` are non-negative and
    non-decreasing.

    A state on small $n$ occupies a narrow window of energies. For $M$ coefficients, the levels of the leading block of
    the matrix with $500 + 5 M$ pair states show this window, which is then widened by one on both sides. The time step
    is four divided by half of its width, so that the Padé factors of order 10 are off by less than $10^{-12}$ per step.
    The memory grows linearly with the number of pair states. The calculation runs in double precision.
    """
    from scipy.linalg import eigh_tridiagonal

    with jax.enable_x64():
        diag, offdiag = pair_matrix(delta, U, dim)
        c = np.asarray(coeffs, dtype=complex)
        c = c / np.linalg.norm(c)
        block = min(dim, 500 + 5 * len(c))
        energies, vectors = eigh_tridiagonal(np.asarray(diag)[:block], np.asarray(offdiag)[: block - 1])
        occupied = energies[np.abs(vectors[: len(c)].T @ c) > 1e-9]
        centre, half_width = 0.5 * (occupied[0] + occupied[-1]), 0.5 * np.ptp(occupied) + 1.0
        (_, dts), counts = dynamics.substeps(np.concatenate(([0.0], times)), 4.0 / half_width)
        psi = jnp.zeros((dim, 1), dtype=complex).at[: len(c), 0].set(c)
        return _probabilities(diag - centre, offdiag, psi, dts[:, 0], counts, dynamics.pade_poles(10))
