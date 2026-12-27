r"""Open spin–Holstein chain of trapped ions (Knörzer et al., `2108.13730v2`).

With the site quadratures $[x, p] = 2i$ and all couplings in one energy unit, Eq. (S15) reads

$$
H = \sum_{i \neq j} t_{ij}\, \sigma^+_i \sigma^-_j + \tfrac{1}{4} \left(p^{\mathsf{T}} p + x^{\mathsf{T}} K x\right)
- 2 \bar{F} \sum_i x_i n_i, \qquad n_i = \tfrac{1}{2} (1 + \sigma^z_i).
$$

`spin_holstein` returns it as an `operator.DensityPhonon`. The variational states are
`NonGaussian(SpinPhononState(oscillators, fermions), LangFirsov(lam))`, where the Jordan–Wigner
fermions of the spins are in a Gaussian state, with or without pairing.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, strings
from ..lattice import power_law_coupling
from ..operator import DensityPhonon
from ..transformations import WeylLangFirsov
from ..vqs import ProductGaussian


def stiffness(N: int, beta_trap: Array, omega_z=1.0, *, coefficient=2.0) -> Array:
    r"""Stiffness $K = \omega_z^2 (1 + c\,\beta L)$ of $N$ ions, with the Laplacian $L$ of the couplings $1/r^3$.

    The displacements along the chain have $c = 2$ (S13), the transverse ones `coefficient=1.0` (S4).
    The axes of `beta_trap` and `omega_z` are batch axes.
    """
    A = power_law_coupling(jnp.arange(N), 3.0)
    L = jnp.diag(A.sum(axis=1)) - A
    beta_trap, omega_z = (jnp.asarray(x)[..., None, None] for x in (beta_trap, omega_z))
    return omega_z**2 * (jnp.eye(N) + coefficient * beta_trap * L)


def exchange(K: Array, force=1.0, mass=1.0) -> Array:
    """Spin exchange mediated by the transverse displacements of stiffness `K`, not normalized (S8)."""
    return -(force**2 / mass) * jnp.linalg.inv(K) * (1 - jnp.eye(K.shape[-1]))


def spin_holstein(K: Array, hopping: Array, F_bar) -> DensityPhonon:
    r"""Hamiltonian S15 with $\bar{F} = F_z / \sqrt{2m}$ for a `SpinPhononState`, bare or transformed.

    `hopping` is the symmetric matrix $t$. Its diagonal is a field that couples to $n_i$. The
    energy contains the zero-point energy of the oscillators.
    """
    one = jnp.eye(K.shape[0])
    return DensityPhonon(hopping, K, one, -2 * F_bar * one)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class SpinPhononState(ProductGaussian):
    r"""Oscillators and a spin chain, the spins as a Gaussian state of their Jordan–Wigner fermions.

    Its density moments are those of the spins: `rho` holds $\langle \sigma^+_i \sigma^-_j \rangle$, which
    contains the Jordan–Wigner strings.
    """

    def density_moments(self):
        moments = ProductGaussian.density_moments(self)
        return moments._replace(rho=strings.hopping(self.fermions.Gamma_f))

    def contract_terms(self, word):
        raise TypeError("Operator words would miss the Jordan–Wigner strings of a spin chain.")


def correlator(moments) -> Array:
    r"""Spin–phonon correlator $\Pi_{li} = \langle x_l n_i \rangle - \langle x_l \rangle \langle n_i \rangle$ (S41)."""
    return moments.xn - jnp.outer(moments.x, jnp.diagonal(moments.rho).real)


def phonons(K: Array, moments) -> tuple[Array, Array]:
    """Phonons per site in the coherent displacement and in the fluctuations around it (S42, S43).

    The mean momentum must vanish.
    """
    _, S_x, S_p = bosons.harmonic_modes(K, jnp.eye(K.shape[0]))
    x = S_p.T @ moments.x
    xx = S_p.T @ moments.xx @ S_p - jnp.outer(x, x)
    pp = S_x.T @ moments.pp @ S_x
    return jnp.mean(x**2) / 4, jnp.mean(jnp.diagonal(xx + pp)) / 4 - 0.5


def _dressing(state, left: Array, right: Array) -> Array:
    r"""Averages $\langle e^{i p^{\mathsf{T}} (r_j - l_i)} \rangle$ over the oscillators, columns $l_i$ and $r_j$."""
    W = jnp.concatenate((left, right), axis=1)
    b = state.reference.bosons
    n = left.shape[1]
    return WeylLangFirsov(W, jnp.zeros_like(W)).hopping_dressing(b.Delta_R, b.Gamma_b)[:n, n:]


def pair_order(state) -> Array:
    r"""Anomalous averages $\langle \sigma^-_i \sigma^-_j \rangle$ of a state dressed by `LangFirsov` (S39)."""
    lam = state.transformation.lam
    return _dressing(state, -lam, lam) * strings.pairing(state.reference.fermions.Gamma_f)


def pair_correlations(state) -> Array:
    r"""Averages $\langle \sigma^+_i \sigma^+_{i+1} \sigma^-_k \sigma^-_{k+1} \rangle$ of Eq. (6) of the main text.

    The state is dressed by `LangFirsov`. Neighbors have no string between them, so the average is
    $\langle c_i^\dagger c_{i+1}^\dagger c_{k+1} c_k \rangle$, the sum of two normal and one anomalous contraction.
    """
    lam = state.transformation.lam
    Gamma_f = state.reference.fermions.Gamma_f
    N = lam.shape[1]
    C = Gamma_f[N:, N:]
    pair = jnp.diagonal(Gamma_f[:N, N:], offset=-1)  # ⟨c_{k+1} c_k⟩
    average = C[:-1, :-1] * C[1:, 1:] - C[:-1, 1:] * C[1:, :-1] + jnp.outer(pair.conj(), pair)
    bonds = lam[:, :-1] + lam[:, 1:]
    return _dressing(state, bonds, bonds) * average
