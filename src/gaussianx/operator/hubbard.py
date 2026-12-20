"""Hubbard Hamiltonian and Slater variance components."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..lattice import PeriodicLattice, open_chain_hopping
from ..vqs import CanonicalSpinSlater, QuartetGaussian, SpinSlater
from .terms import OperatorSum, OperatorWord, fermion_quadratic_word


class SlaterVariance(NamedTuple):
    """Total single- and double-excitation contributions to the energy variance (in units of energy squared, summed over all sites)."""

    singles: Array
    doubles: Array

    @property
    def total(self) -> Array:
        return self.singles + self.doubles


class Hubbard(NamedTuple):
    r"""Spin-independent one-body matrix (including $-\mu$) and onsite interaction $U$; down block first."""

    hopping: Array
    U: Array | float

    sector = "fermion"

    @classmethod
    def square(
        cls,
        shape: tuple[int, int],
        *,
        U: float | Array,
        t: float = 1.0,
        t_prime: float = 0.0,
        pbc: bool = True,
    ):
        r"""Square Hubbard model with axial $-t$ and both diagonal $-t'$ bonds.

        Uses site index $x L_y + y$, one entry per directed pair, periodic in both
        directions if `pbc` is `True` and open otherwise. Includes no $-\mu$ term
        or Hartree shift. Coincident periodic neighbors on a length-two axis count
        once. For complex hoppings supply an explicit Hermitian hopping matrix.
        """

        dtype = jnp.result_type(t, t_prime, 1.0)

        def adjacent(L):
            if L <= 1:
                return jnp.zeros((L, L), dtype=dtype)
            if pbc:
                return PeriodicLattice.chain(L).adjacency_matrix(dtype=dtype)
            return -open_chain_hopping(L, t=1.0, dtype=dtype)

        Lx, Ly = shape
        A, B = adjacent(Lx), adjacent(Ly)
        H = -t * (
            jnp.kron(A, jnp.eye(Ly, dtype=dtype))
            + jnp.kron(jnp.eye(Lx, dtype=dtype), B)
        )
        return cls(H - t_prime * jnp.kron(A, B), U)

    @classmethod
    def from_lattice(
        cls,
        lattice: PeriodicLattice,
        *,
        U: float | Array,
        t: float | Array = 1.0,
    ) -> "Hubbard":
        r"""Build a `Hubbard` model matching `lattice`'s exact site ordering via `lattice.hopping_matrix(t=t)`."""
        return cls(lattice.hopping_matrix(t=t), U)

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False):
            from .contraction import evaluate

            return evaluate(self, state)
        if isinstance(state, QuartetGaussian):
            return state.expect_hubbard(self.hopping, self.U)
        if isinstance(state, CanonicalSpinSlater):
            P_dn, P_up = state.one_body_density()
            N = self.hopping.shape[0]
            if P_dn.shape[-2:] != (N, N) or P_up.shape[-2:] != (N, N):
                raise ValueError(
                    f"Hubbard hopping shape {self.hopping.shape} does not match "
                    f"CanonicalSpinSlater site count {state.n_sites}."
                )
            e_kin = jnp.sum(self.hopping * (P_dn + P_up).mT, axis=(-2, -1)).real
            n_dn = jnp.diagonal(P_dn, axis1=-2, axis2=-1).real
            n_up = jnp.diagonal(P_up, axis1=-2, axis2=-1).real
            return e_kin + jnp.sum(self.U * n_dn * n_up, axis=-1)
        if isinstance(state, SpinSlater):
            down, up = state.down, state.up

            def kinetic(X):
                return jnp.vdot(X, self.hopping @ X).real

            def density(X):
                return jnp.sum((X.conj() * X).real, axis=1)

            return (
                kinetic(down)
                + kinetic(up)
                + jnp.sum(self.U * density(down) * density(up))
            )
        G = state.Gamma_f
        N = self.hopping.shape[0]
        if G.shape != (4 * N, 4 * N):
            raise ValueError(
                "Hubbard needs two spin orbitals per site, then Nambu doubling."
            )
        rho = G[2 * N :, 2 * N :]
        n, D = fermions.density_correlations(G)
        doublons = n[:N] * n[N:] + jnp.diag(D[:N, N:])
        return jnp.sum(self.hopping * (rho[:N, :N] + rho[N:, N:])).real + jnp.sum(
            self.U * doublons
        )

    def slater_variance(self, state: SpinSlater) -> Array:
        r"""Return the physical energy variance $\mathrm{Var}(H)$ of a spin-separated Slater ket."""
        return self.variance_components(state).total

    def variance_components(self, state: SpinSlater) -> SlaterVariance:
        r"""Split $\mathrm{Var}(H)$ into single and double particle–hole weights.

        The two single excitations have squared norms equal to the two
        occupied-space descent speeds. The residual is $\sum_i U_i\, \delta n_{i\downarrow}\, \delta n_{i\uparrow}$;
        its squared norm factorizes into connected density covariances.
        Neither imaginary-time stationarity nor a small gradient sets this
        double excitation to zero.
        """

        def correlations(X):
            P = X @ X.conj().T
            return jnp.diag(jnp.diag(P).real) - (P * P.conj()).real

        v = state.imaginary_time_rhs(self)
        singles = jnp.vdot(v.down, v.down).real + jnp.vdot(v.up, v.up).real
        D = correlations(state.down) * correlations(state.up)
        return SlaterVariance(singles, jnp.sum((D * self.U).T * self.U))

    def to_operator_sum(self) -> OperatorSum:
        r"""Convert this Hubbard Hamiltonian into a Layer-2 `OperatorSum`."""
        return OperatorSum(
            (
                fermion_quadratic_word(self.hopping, kind="fermion_hopping", sector="fermion"),
                OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.asarray(self.U)),
            ),
            constant=0.0,
            sector="fermion",
        )
