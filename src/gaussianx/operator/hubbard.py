r"""Hubbard and spinless $t$–$V$ Hamiltonians."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..gaussian import fermions
from ..geometry.tangent import eigh
from ..lattice import (
    Coupling,
    Hopping,
    Lattice,
    PeriodicLattice,
    coupling_matrix,
    site_values,
)
from ..vqs import CanonicalSpinSlater, CollinearGeminals, QuartetGaussian, SpinSlater
from . import contraction
from .quadratic import one_body_matrix
from .terms import (
    OperatorSum,
    OperatorWord,
    fermion_density_density_word,
    fermion_quadratic_word,
)


def spinless_t_v(
    lattice: Lattice | PeriodicLattice,
    *,
    V: Coupling,
    t: Hopping = 1.0,
    mu: Coupling | None = None,
    offset: Coupling | None = None,
    A_vec: Array | None = None,
) -> OperatorSum:
    r"""Spinless fermions with hopping $-t$ and pair interactions.

    The interaction is $\sum_{i<j} V_{ij}(n_i+o_i)(n_j+o_j)$.
    The default offset $o_i=0$ gives the density product. Use `offset=-0.5`
    for deviations from half filling. The constant term is retained.
    """
    h = one_body_matrix(lattice, t, mu=mu, A_vec=A_vec)
    o = None if offset is None else site_values(lattice, offset)
    return fermion_quadratic_word(h) + fermion_density_density_word(
        coupling_matrix(lattice, V), offset=o
    )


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
        t: float | Array = 1.0,
        t_prime: float | Array = 0.0,
        pbc: bool | tuple[bool, bool] = True,
        A_vec: Array | None = None,
    ) -> "Hubbard":
        r"""Square Hubbard model with axial $-t$ and diagonal $-t'$ hopping.

        The site index is $x L_y+y$. For a cylinder open along $x$, set
        `pbc=(False, True)`. On a two-leg cylinder the two diagonal paths
        between a pair of sites each have weight $1/2$.
        The Hamiltonian has no chemical potential or Hartree shift.
        """
        if len(shape) != 2:
            raise ValueError("A square lattice needs two lengths.")
        lattice = Lattice.rectangular(shape, pbc=pbc, shells=2)
        return cls.from_lattice(lattice, U=U, t=jnp.stack((t, t_prime)), A_vec=A_vec)

    @classmethod
    def from_lattice(
        cls,
        lattice: PeriodicLattice | Lattice,
        *,
        U: Coupling,
        t: Hopping = 1.0,
        mu: Coupling | None = None,
        A_vec: Array | None = None,
    ) -> "Hubbard":
        r"""Hubbard Hamiltonian in lattice site order.

        The interaction $U$ and chemical potential $\mu$ can be uniform,
        per basis site or per lattice site. For a `Lattice`,
        `t` is a scalar or a sequence of hoppings in shell or bond order.
        For a `PeriodicLattice`, it is a scalar or one hopping per direction.
        A vector potential `A_vec` adds the phase $e^{i A\cdot d}$ along $d$.
        """
        interaction = jnp.asarray(U)
        if jnp.iscomplexobj(interaction):
            raise ValueError("The onsite interaction must be real.")
        if interaction.ndim:
            interaction = site_values(lattice, interaction)
        return cls(one_body_matrix(lattice, t, mu=mu, A_vec=A_vec), interaction)

    def with_potential(self, values: float | Array) -> "Hubbard":
        r"""Add $\sum_i v_i(n_{i\downarrow}+n_{i\uparrow})$ to the Hamiltonian.

        A scalar gives a uniform potential. Use `-mu` for a chemical
        potential $\mu$. Existing diagonal entries are retained.
        """
        n = self.hopping.shape[-1]
        v = jnp.asarray(values)
        if v.shape not in ((), (n,)) or jnp.iscomplexobj(v):
            raise ValueError("Supply one real potential or one real value per site.")
        return Hubbard(self.hopping + jnp.diag(jnp.broadcast_to(v, (n,))), self.U)

    @classmethod
    def triangular(
        cls,
        lattice: PeriodicLattice,
        *,
        U: float | Array,
        t: float | Array = 1.0,
        t_prime: float | Array = 1.0,
        A_vec: Array | None = None,
    ) -> "Hubbard":
        r"""Hopping $-t$ along the axes and $-t'$ along the $(1,1)$ diagonal only.

        The input is a two-dimensional square Bravais lattice, possibly tilted.
        As in `from_lattice`, each positive directed bond and its adjoint count
        once, even if the two ends are related by a half period. Setting
        $t'=0$ gives the square lattice and $t'=t$ the isotropic triangle.
        For twisted boundary conditions pass a constant vector `A_vec`.
        A translation by $d$ then contributes a phase $e^{i A\cdot d}$
        on both axial and diagonal links, with no flux through elementary
        triangles. For periods $T_i$ the two twists are $A\cdot T_i$.
        """
        if lattice.dim != 2:
            raise ValueError("An anisotropic triangular lattice requires two axes.")
        if A_vec is not None:
            if jnp.shape(A_vec) != (2,):
                raise ValueError("Supply the two Cartesian components of the vector potential.")
            t_prime = t_prime * jnp.exp(1j * jnp.sum(jnp.asarray(A_vec)))
        return cls(lattice.hopping_matrix(t=t, A_vec=A_vec)
                   + lattice.displaced_hopping((1, 1), t_prime), U)

    def spectral_bounds(self, particles: int, *, down: int | None = None) -> tuple[Array,Array]:
        r"""Bounds on the total energy at fixed particle number.

        For the one-body part sum the lowest or highest occupied levels,
        respecting both spin populations if `down` is given. The number of
        doublons is at least $\max(0,N-L)$ and at most $\lfloor N/2\rfloor$
        (or the smaller spin population). For each such number, the
        extremal interaction energies are partial sums of the sorted
        couplings. Adding the two lower bounds and the two upper bounds
        gives a spectral enclosure, even for site-dependent $U_i$ of
        either sign. Keep the integer arguments static when compiling.
        """
        sites = self.hopping.shape[0]
        a = particles//2 if down is None else down
        b = particles - a
        if not (0 <= a <= sites and 0 <= b <= sites):
            raise ValueError("Check the total particle count and spin population.")
        levels = eigh(self.hopping)[0]
        couplings = jnp.sort(jnp.broadcast_to(jnp.asarray(self.U), (sites,)))
        counts = slice(max(0, particles-sites),min(a,b)+1)

        def partial_sums(u):
            return jnp.cumsum(jnp.pad(u,(1,0)))[counts]

        def kinetic(e):
            return e[:a].sum()+e[:b].sum()

        return (kinetic(levels)+partial_sums(couplings).min(),
                kinetic(levels[::-1])+partial_sums(couplings[::-1]).max())

    def projector_energy_and_field(self, P: Array) -> tuple[Array, Array]:
        r"""Total energy and Hartree fields of two number-conserving spin blocks.

        The blocks $P_{\sigma,ij}=\langle c^\dagger_{j\sigma}c_{i\sigma}\rangle$
        have shape $(2,L,L)$ with down spin first. There is no spin coherence.
        A chemical potential, if wanted, is part of the one-body matrix.
        """
        n = jnp.diagonal(P, axis1=-2, axis2=-1).real
        kinetic = jnp.sum(self.hopping * (P[0] + P[1]).T).real
        potential = self.U * n[::-1]
        energy = kinetic + jnp.sum(n[0] * potential[0])
        h = self.hopping + potential[..., None] * jnp.eye(P.shape[-1], dtype=P.dtype)
        return energy, h

    def energy(self, state):
        if getattr(state, "_uses_transition_contraction", False):
            return contraction.evaluate(self, state)
        if isinstance(state, (QuartetGaussian, CollinearGeminals)):
            return state.expect_hubbard(self.hopping, self.U)
        if isinstance(state, CanonicalSpinSlater):
            P_dn, P_up = state.one_body_density()
            N = self.hopping.shape[0]
            if P_dn.shape[-2:] != (N, N) or P_up.shape[-2:] != (N, N):
                raise ValueError(
                    f"Hubbard hopping shape {self.hopping.shape} does not match "
                    f"CanonicalSpinSlater site count {state.n_sites}."
                )
            return self.collinear_energy(jnp.stack([P_dn.mT, P_up.mT], axis=-3))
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

    def collinear_energy(self, blocks: Array) -> Array:
        r"""Total energy of spin-separated one-body density matrices.

        Each block has entries $C_{ij}=\langle c_i^\dagger c_j\rangle$.
        Supply a stack of shape $(\ldots,2,V,V)$, down before up. The spin
        sectors are statistically independent, so the double occupancy
        at site $i$ is $C^\downarrow_{ii} C^\uparrow_{ii}$.
        """
        V = self.hopping.shape[0]
        if blocks.shape[-3:] != (2, V, V):
            raise ValueError("Expected two spin blocks of shape (V,V).")
        down, up = blocks[..., 0, :, :], blocks[..., 1, :, :]
        kinetic = jnp.sum(self.hopping * (down + up), axis=(-2, -1)).real
        nd = jnp.diagonal(down, axis1=-2, axis2=-1).real
        nu = jnp.diagonal(up, axis1=-2, axis2=-1).real
        return kinetic + jnp.sum(self.U * nd * nu, axis=-1)

    def real_block_energy(self, R: Array) -> Array:
        r"""Total energy of a real Gaussian state from its Majorana block.

        For $R=(\Gamma_m)_{12}$, $n_i=(1+R_{ii})/2$. At each site the
        exchange and pairing corrections to the double occupancy combine
        into $-R_{\downarrow\uparrow}R_{\uparrow\downarrow}/4$.
        """
        N = self.hopping.shape[-1]
        if R.shape[-2:] != (2*N,2*N) or jnp.iscomplexobj(R) or jnp.iscomplexobj(self.hopping):
            raise ValueError("Expected real hopping and a real (2V,2V) Majorana block.")
        dd, uu = R[..., :N,:N], R[..., N:,N:]
        def diagonal(x):
            return jnp.diagonal(x,axis1=-2,axis2=-1)
        n = (1 + diagonal(dd))*(1 + diagonal(uu))
        exchange = diagonal(R[..., :N,N:])*diagonal(R[..., N:,:N])
        t = jnp.trace(self.hopping) + 0.5*jnp.sum((dd+uu)*self.hopping, axis=(-2,-1))
        return t + 0.25*jnp.sum(self.U*(n-exchange), axis=-1)

    def orbital_energy(self, orbitals: Array, *, up_holes: bool = False) -> Array:
        r"""Total energy of a determinant with possibly spin-mixed columns.

        The rows of $X$ are ordered by spin, with down before up.
        For the occupied orbitals $X$, $C_{ij}=\sum_a X^*_{ia}X_{ja}$.
        The local double occupancy is the determinant of the $2\times2$
        spin block of $C$. Its evaluation and differentiation require
        just the occupied columns, even away from half filling.

        With `up_holes=True` the last $V$ rows describe up-spin holes.
        This permits a paired state at fixed spin imbalance. The kinetic
        energy of the up spin is $\mathrm{tr}\,K-\mathrm{tr}(X_u^\dagger K^T X_u)$,
        and the double occupancy is $n_d(1-n_h)+|\langle c_d^\dagger c_u^\dagger\rangle|^2$.
        """
        if orbitals.ndim != 2 or orbitals.shape[0] != 2 * self.hopping.shape[0]:
            raise ValueError("Expected a spin-orbital frame of shape (2V, N).")
        down, up = jnp.split(orbitals, 2, axis=0)
        nd = jnp.sum((down.conj() * down).real, axis=-1)
        nu = jnp.sum((up.conj() * up).real, axis=-1)
        transverse = jnp.sum(down.conj() * up, axis=-1)
        mix = transverse.real**2 + transverse.imag**2
        kinetic = jnp.vdot(down, self.hopping @ down)
        if up_holes:
            double = nd * (1 - nu) + mix
            kinetic += jnp.trace(self.hopping) - jnp.vdot(up,self.hopping.T @ up)
        else:
            double = nd * nu - mix
            kinetic += jnp.vdot(up, self.hopping @ up)
        return kinetic.real + jnp.sum(self.U * double)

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
