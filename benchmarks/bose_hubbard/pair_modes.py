r"""Excitations with one and with two quasiparticles in the Bose–Hubbard model, after Appendix E of `arXiv:1907.04837`.

A perturbation with momentum $k$ creates one quasiparticle with this momentum or a pair with momenta $p$ and
$q = k - p$ above the Gaussian ground state. The linearized equations of motion couple the amplitudes $X$ of these
states to amplitudes $Y$ of their annihilation. A mode of frequency $\omega$ solves

$$
A X + B Y = \omega X, \qquad B X + A Y = -\omega Y
$$

with real symmetric matrices $A$ and $B$. `gaussianx.observable.low_rank` solves these equations without forming the
matrices. Here they are explicit, because the published figures depend on three details of this basis. `published=True`
selects the choices that reproduce the figures:

- Two quasiparticles with the same momentum are in a state $(b_p^\dagger)^2 \vert \psi \rangle$ of norm $\sqrt 2$. The
  matrix elements of this pair therefore have an additional factor $1/\sqrt 2$. The figures follow without it.
- The lattice modulation acts on the condensate through two bonds per site and transverse direction. The figures follow
  with one.
- The modulation of a bond has the phase of the site where the bond begins, so its matrix elements are complex. Their
  real and imaginary parts both belong to $X + Y$. In the figures the imaginary parts belong to $X - Y$.
"""

import itertools
from typing import NamedTuple

import numpy as np

from gaussianx.vqs.bloch_boson import BlochBosonGaussian


class Response(NamedTuple):
    """Frequencies of the modes in ascending order, and their weights in the responses to the probes of the paper.

    At k = 0, where cos(k r) = 1, the response to a probe has twice this weight. The published figures show the weight
    given here.
    """

    omega: np.ndarray
    density: np.ndarray  # to sum_r n_r cos(k r)
    lattice: np.ndarray  # to sum_<rs> (b_r^+ b_s + b_s^+ b_r) cos(k r)
    particle: np.ndarray  # to i b^+ - i b for a quasiparticle b with the momentum k


def along_x(shape: tuple[int, ...], K: int) -> tuple[int, ...]:
    return (K, *[0] * (len(shape) - 1))


def pairs(shape: tuple[int, ...], K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return momenta p and q with p + q = (K, 0, ...) and the number of momenta p that symmetry makes equal.

    The symmetries exchange p and q, and reflect and exchange the transverse axes. All sides of the lattice have the
    same odd length. The number is 1 only for the pair with p = q.
    """
    L, dim = shape[0], len(shape)
    along = [x for x in range(L) if x <= (K - x) % L]
    across = list(itertools.combinations_with_replacement(range(L // 2 + 1), dim - 1))
    p = np.array([(x, *t) for x in along for t in across])
    q = np.concatenate([(K - p[:, :1]) % L, -p[:, 1:] % L], axis=1)
    images = [2 ** np.count_nonzero(t) * len(set(itertools.permutations(t))) for t in across]
    return p, q, np.where(p[:, 0] == q[:, 0], 1, 2) * np.tile(images, len(along))


def response(state: BlochBosonGaussian, U: float, K: int, *, published: bool = False) -> Response:
    """Modes with momentum (K, 0, ...) above the ground state `state`.

    Two kinds of modes have the frequency NaN. At K = 0 a rotation of the phase of the condensate costs no energy. In
    the published form the lowest mode of the chain is unstable for U = 1 and the two smallest momenta.
    """
    shape, N, beta0 = state.shape, state.n_sites, float(state.beta0)
    p, q, count = pairs(shape, K)
    norm = np.sqrt(np.where(count == 1, 2 if published else 1, count) / 2)
    E = np.asarray(state.E_k).reshape(shape)
    s = np.asarray(state.u_k + state.v_k).reshape(shape)
    k = along_x(shape, K)

    # Matrices A + B and A - B, whose first row belongs to the single quasiparticle
    product, ratio = s[tuple(p.T)] * s[tuple(q.T)], s[tuple(p.T)] / s[tuple(q.T)]
    amplitude, total = norm * (product - 1 / product), norm * (product + 1 / product)
    difference = norm * (ratio + 1 / ratio)
    energies = np.diag(np.r_[E[k], E[tuple(p.T)] + E[tuple(q.T)]])
    plus, minus = energies, energies.copy()
    plus[1:, 1:] += U / N * (np.outer(amplitude, amplitude) + np.outer(total, total) / 2)
    minus[1:, 1:] += U / N * np.outer(difference, difference) / 2
    plus[0, 1:] = plus[1:, 0] = U * beta0 / N * s[k] * (2 * amplitude + total)
    minus[0, 1:] = minus[1:, 0] = U * beta0 / N / s[k] * difference

    # The squares of the frequencies are the eigenvalues of (A - B)(A + B).
    root = np.linalg.cholesky(plus)
    squares, modes = np.linalg.eigh(root.T @ minus @ root)
    omega = np.sqrt(np.where(squares > 1e-11, squares, np.nan))
    X_plus_Y = np.linalg.solve(root.T, modes) * np.sqrt(omega)
    X_minus_Y = root @ modes / np.sqrt(omega)

    angle = 2 * np.pi / shape[0]
    half = np.exp(-0.5j * angle * K)
    bonds = 2 * np.cos(angle * (p[:, 0] - K / 2)) * half + 2 * np.cos(angle * p[:, 1:]).sum(axis=1)
    condensate = 2 * np.cos(angle * K / 2) * half + (1 if published else 2) * (len(shape) - 1)
    density = np.r_[beta0 * s[k], amplitude / 2]
    lattice = density * np.r_[condensate, bonds]
    real, imaginary = lattice.real @ X_plus_Y, lattice.imag @ (X_minus_Y if published else X_plus_Y)
    return Response(omega, (density @ X_plus_Y) ** 2 / 2, (real**2 + imaginary**2) / 2, X_minus_Y[0] ** 2 / 2)


def spectral_function(omega: np.ndarray, weight: np.ndarray, width: float, bins: int) -> np.ndarray:
    """Weight of the modes per frequency in bins of the given width.

    As in the published figures, a bin with a single mode has the weight itself, which is not divided by the width.
    """
    edges = width * np.arange(bins + 1)
    number, total = np.histogram(omega, edges)[0], np.histogram(omega, edges, weights=weight)[0]
    return np.where(number > 1, total / width, total)
