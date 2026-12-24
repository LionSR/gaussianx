"""Quadratic boson and fermion Hamiltonians."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..lattice import (
    Coupling,
    Hopping,
    Lattice,
    PeriodicLattice,
    laplacian,
    site_values,
)
from ..vqs import BosonKet, Coherent
from . import contraction
from .terms import (
    OperatorSum,
    boson_linear_word,
    boson_quadratic_word,
    fermion_quadratic_word,
)


def one_body_matrix(
    lattice: Lattice | PeriodicLattice,
    t: Hopping = 1.0,
    *,
    mu: Coupling | None = None,
    A_vec: Array | None = None,
) -> Array:
    r"""Hopping matrix with chemical potential $-\mu_i$ on the diagonal."""
    h = lattice.hopping_matrix(t=t, A_vec=A_vec)
    if mu is None:
        return h
    return h - jnp.diag(site_values(lattice, mu))


class Harmonic(NamedTuple):
    r"""Quadratic boson Hamiltonian $H = \tfrac{1}{4} R^T h_b R + f^T R + c$, including zero point by default.

    Fields `h_b`, `linear` ($f$), and `constant` ($c$) follow gaussianx quadrature conventions.
    """

    h_b: Array
    linear: Array | float = 0.0
    constant: float = 0.0

    sector = "boson"

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        omega_sq: Coupling = 1.0,
        coupling: Coupling = 1.0,
    ) -> "Harmonic":
        r"""Unit-mass oscillators with springs between sites.

        $$
        H = \frac14\sum_i(p_i^2 + \omega_i^2 x_i^2)
          + \frac14\sum_{i<j} K_{ij}(x_i-x_j)^2.
        $$

        `omega_sq` is the onsite curvature. The spring strengths `coupling`
        follow shell or bond order. Open faces remove the corresponding springs.
        """
        K = jnp.diag(site_values(lattice, omega_sq)) + laplacian(lattice, coupling)
        zero = jnp.zeros_like(K)
        return cls(
            jnp.block([[K, zero], [zero, jnp.eye(lattice.n_sites, dtype=K.dtype)]])
        )

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False) or isinstance(
            state, BosonKet
        ):
            return contraction.evaluate(self, state)
        d = state.Delta_R
        trace = (
            jnp.trace(self.h_b)
            if isinstance(state, Coherent)
            else jnp.sum(self.h_b * state.Gamma_b)
        )
        return (d @ self.h_b @ d + trace) / 4 + jnp.sum(self.linear * d) + self.constant

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this quadratic boson Hamiltonian into a Layer-2 `OperatorSum`."""
        h_b = jnp.asarray(self.h_b)
        terms = [boson_quadratic_word(h_b, kind="boson_quadrature", sector="boson")]
        lin = jnp.asarray(self.linear)
        if lin.ndim == 0:
            if isinstance(lin, jax.core.Tracer) or float(jnp.abs(lin)) != 0.0:
                terms.append(
                    boson_linear_word(
                        jnp.broadcast_to(lin, (h_b.shape[-1],)),
                        kind="boson_quadrature_linear",
                        sector="boson",
                    )
                )
        else:
            terms.append(
                boson_linear_word(lin, kind="boson_quadrature_linear", sector="boson")
            )
        return OperatorSum(tuple(terms), constant=self.constant, sector="boson")


class QuadraticFermion(NamedTuple):
    r"""Quadratic fermion Hamiltonian $H = \tfrac{1}{2} C^\dagger H_f C + c$; `H_f` must have BdG particle–hole symmetry."""

    H_f: Array
    constant: float = 0.0

    sector = "fermion"

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        t: Hopping = 1.0,
        mu: Coupling | None = None,
        pairing: Hopping | None = None,
        A_vec: Array | None = None,
    ) -> "QuadraticFermion":
        r"""Spinless fermions with hopping, chemical potential and optional pairing.

        The normal block is $h=T-\mathrm{diag}(\mu)$. On a `Lattice`,
        `pairing` multiplies $c_i^\dagger c_j^\dagger$ on each oriented bond
        $i\to j$. The vector potential acts on hopping. The trace constant
        cancels the vacuum shift from Nambu doubling.
        """
        h = one_body_matrix(lattice, t, mu=mu, A_vec=A_vec)
        if pairing is None:
            D = None
        elif isinstance(lattice, Lattice):
            D = lattice.pairing_matrix(pairing)
        else:
            raise ValueError("Spinless pairing requires a Lattice with oriented bonds.")
        return cls(fermions.nambu_hamiltonian(h, D), jnp.trace(h).real / 2)

    @staticmethod
    def bloch_matrices(
        lattice: Lattice,
        k: Array,
        *,
        t: Hopping = 1.0,
        mu: Array | float = 0.0,
        pairing: Hopping = 0.0,
        A_vec: Array | None = None,
    ) -> Array:
        r"""Blocks $h_f(k)$ of the `from_lattice` Hamiltonian over $(c_k, c_{-k}^\dagger)$.

        `k` holds Cartesian momenta of shape `(..., dim)`. With $n$ sites per cell the
        blocks have shape `(..., 2n, 2n)`, and $H = \frac{1}{2}\sum_k C_k^\dagger h_f(k) C_k + c$
        with the constant of `from_lattice`. `mu` is a scalar or one value per basis site.
        """
        k = jnp.asarray(k)
        onsite = jnp.diag(jnp.broadcast_to(jnp.asarray(mu), (lattice.n_basis,)))
        h = lattice.bloch_hopping(k, t, A_vec) - onsite
        h_minus = lattice.bloch_hopping(-k, t, A_vec) - onsite
        D = lattice.bloch_pairing(k, pairing)
        return jnp.block([[h, D], [D.conj().mT, -h_minus.mT]])

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False):
            return contraction.evaluate(self, state)
        # Γ_f = ⟨C C†⟩, not the one-particle density matrix.
        return (
            jnp.trace(self.H_f) - jnp.vdot(self.H_f, state.Gamma_f)
        ).real / 2 + self.constant

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this quadratic fermion Hamiltonian into a Layer-2 `OperatorSum`."""
        return OperatorSum(
            (fermion_quadratic_word(self.H_f, kind="fermion_nambu", sector="fermion"),),
            constant=self.constant,
            sector="fermion",
        )
