r"""Spin–boson, Holstein, and electron–phonon Hamiltonians and their transformed frames."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .._jit import every_entry
from ..gaussian import bosons, fermions, overlap
from ..group import su2
from ..lattice import (
    Coupling,
    Hopping,
    Lattice,
    PeriodicLattice,
    coupling_matrix,
    laplacian,
    site_values,
)
from ..vqs import Coherent, TransformedState
from .quadratic import one_body_matrix
from .terms import (
    OperatorSum,
    OperatorWord,
    bose_fermi_density_word,
    boson_linear_word,
    boson_quadratic_word,
    factor_word,
    fermion_density_density_word,
    fermion_quadratic_word,
    local_spin_word,
    product_word,
)


# ---------------------------------------------------------------------------
# Pure Layer-2 energy and field kernels (shared downward with Layer-4 models)
# ---------------------------------------------------------------------------


def _spin_boson_free(k: Array, g: Array) -> tuple[Array, Array]:
    return jnp.tile(k, 2), jnp.concatenate((g, jnp.zeros_like(g)))


def spin_boson_energy_terms(
    d: Array, Gamma_b: Array | None, k: Array, g: Array, Delta: float | Array
) -> tuple[Array, Array, Array]:
    r"""Energy, $\langle\sigma_x\rangle$ and its exponent; `Gamma_b=None` denotes the coherent chart."""
    w, force = _spin_boson_free(k, g)
    if Gamma_b is None:
        s, occupation = d @ d, d**2
    else:
        u = bosons.apply_sigma(d, axis=-1)
        s, occupation = u @ Gamma_b @ u, d**2 + Gamma_b.diagonal() - 1
    mx = jnp.exp(-s / 2)
    E = w @ occupation / 4 - (force @ d + Delta * mx) / 2
    return E, mx, s


def spin_boson_fields(
    state: tuple[Array, Array], k: Array, g: Array, Delta: float | Array
) -> tuple[Array, Array]:
    r"""$h_\Delta$ and $h_b$ of Eq. (100) for a pure state, where $\Gamma_b^{-1} = -\sigma \Gamma_b \sigma$."""
    d, Gamma_b = state
    w, force = _spin_boson_free(k, g)
    v = -bosons.apply_sigma(Gamma_b @ bosons.apply_sigma(d, axis=-1), axis=-1)
    D = Delta * jnp.exp(-(d @ v) / 2)
    return w * d - force + D * v, jnp.diag(w) - D * jnp.outer(v, v)


def _polaron_logdet(G: Array, D: Array) -> Array:
    r"""Continuous $\ln\det[I + (G - I)D]$ via `overlap.continuous_logdet`.

    Drop $q = 0$ (identity column). On the active modes $D^{-1} = I + iB$, so
    $\det[I + (G - I)D] = \det(G + iB) / \det(I + iB)$ with $\mathrm{Re}(G + iB) = G \succ 0$.
    """
    active = D != 0
    b = (1 / jnp.where(active, D, 1)).imag
    A = jnp.where(active[:, None] & active[None, :], G, jnp.eye(len(D), dtype=G.dtype))
    return overlap.continuous_logdet(A + 1j * jnp.diag(b)) - jnp.log(1 + 1j * b).sum()


def polaron_energy(
    Delta_R: Array,
    Gamma_b: Array | None,
    k,
    g,
    ssh,
    omega,
    t0,
    *,
    real_chart: bool = False,
) -> Array:
    """`polaron_energy_sym` for a covariance that is already symmetric.

    `real_chart=True` assumes a pure state without position–momentum correlations.
    """
    n = Delta_R.size // 2
    x, p = jnp.split(Delta_R, 2)
    f = jnp.exp(2j * jnp.pi * jnp.arange(n) / n)
    D = (1 - f) / 2
    number = Delta_R @ Delta_R / 4
    if Gamma_b is not None:
        number += (jnp.trace(Gamma_b) - 2 * n) / 4
    if Gamma_b is None:
        # Coherent chart: M=I, so neither the covariance nor a solve is needed.
        logdet, quad, y_p = 0.0, D @ (x**2 + p**2), p
    elif real_chart:
        # Two independent blocks, only the displaced one needs a solve.
        C, C_inv = Gamma_b[:n, :n], Gamma_b[n:, n:]
        eye = jnp.eye(n)
        M = eye + (C - eye) * D
        P = eye + (C_inv - eye) * D

        # For a pure block pair det(MP) = positive factor times
        # det(I-(Af)^2), A=(C-I)/(C+I). The log series bounds its
        # absolute phase by sum a²/(1-a²) = squeezed occupation.
        def principal():
            s, u = jnp.linalg.slogdet(M)
            r, v = jnp.linalg.slogdet(P)
            return u + v + 1j * jnp.angle(s * r)

        logdet = jax.lax.cond(
            every_entry(jnp.trace(Gamma_b) - 2 * n < 4 * jnp.pi),
            principal,
            lambda: _polaron_logdet(C, D) + _polaron_logdet(C_inv, D),
        )
        y = jnp.linalg.solve(M, (x + p).astype(M.dtype))
        quad = y @ (D * (x + p))
        y_p = y
    else:
        D2 = jnp.tile(D, 2)
        eye = jnp.eye(2 * n)
        M = eye + (Gamma_b - eye) * D2
        logdet = _polaron_logdet(Gamma_b, D2)
        y = jnp.linalg.solve(M, Delta_R.astype(M.dtype))
        quad = y @ (D2 * Delta_R)
        y_p = y[n:]
    translation = jnp.exp(-1j * k - logdet / 2 - quad / 2)
    # Combine l=±1 in Eq. (56): g_+ = g(f-1)/√N, g_-* = -g_+.
    coupling = jnp.where(ssh, 2 * (translation * (1j * (f - 1) @ y_p)).real, x.sum())
    return omega * number - 2 * t0 * translation.real + g * coupling / jnp.sqrt(n)


def polaron_energy_sym(
    Delta_R: Array, Gamma_b: Array | None, k, g, ssh=False, omega=0.5, t0=1.0
) -> Array:
    """Holstein (Eq. 56) or SSH (Eq. 51). `Gamma_b=None` denotes the coherent chart."""
    if Gamma_b is not None:
        Gamma_b = (Gamma_b + Gamma_b.T) / 2
    return polaron_energy(Delta_R, Gamma_b, k, g, ssh, omega, t0)


# ---------------------------------------------------------------------------
# Layer-2 Hamiltonian containers
# ---------------------------------------------------------------------------


class Holstein(NamedTuple):
    r"""Real inversion-even bipartite hopping $t_r$, phonon frequency $\omega_b$, and coupling $g$."""

    hopping: Array
    omega_b: float
    g: float
    sector = "lang_firsov"

    @staticmethod
    def nearest_neighbor(
        shape: tuple[int, ...], omega_b: float, g: float, t: float = 1.0
    ) -> Holstein:
        """Periodic hyperrectangle, counting a two-site direction as one bond."""
        if not 1 <= len(shape) <= 3 or any(L < 2 or L % 2 for L in shape) or omega_b <= 0:
            raise ValueError(
                "Require positive ω_b and one to three even lattice lengths ≥ 2."
            )
        hopping = jnp.zeros(shape)
        for axis in range(len(shape)):
            idx = [0] * len(shape)
            for offset in (-1, 1):
                idx[axis] = offset
                hopping = hopping.at[tuple(idx)].set(-t)
        return Holstein(hopping, omega_b, g)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SpinBosonSystem:
    r"""Spin-1/2 sites coupled linearly to bosonic modes through $\sigma^x$.

    $$
    H = \sum_{j=1}^{N} \frac{\omega_{0,j}}{2}\sigma_j^z
      + \sum_{l,m=1}^{N_b} \Omega_{lm} a_l^\dagger a_m
      + \sum_{l=1}^{N_b}\sum_{j=1}^{N} g_{lj} \sigma_j^x (a_l + a_l^\dagger).
    $$

    `Omega` is symmetrized. `g` is a scalar or a vector of length $N_b$ when every
    spin has its own mode ($N = N_b$, $g_{lj} = g_l\delta_{lj}$), or an $(N_b, N)$
    matrix. A scalar `omega_0` is broadcast to all $N$ spins. The Dicke model is
    $N_b = 1$; the Rabi–Hubbard model has one mode per spin.
    """

    omega_0: Array
    Omega: Array
    g: Array

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        omega_0: Coupling,
        omega_b: Coupling,
        g: Coupling,
        t: Coupling = 1.0,
    ) -> SpinBosonSystem:
        r"""One spin and oscillator per site with local $g_i\sigma_i^x x_i$.

        The boson matrix has onsite frequencies `omega_b` and real hopping
        $-t$. The spin transition frequencies are `omega_0`.
        """
        hopping = lattice.hopping_matrix(t=t)
        if jnp.iscomplexobj(hopping):
            raise ValueError("SpinBosonSystem requires real boson hopping.")
        omega = hopping + jnp.diag(site_values(lattice, omega_b))
        return cls(site_values(lattice, omega_0), omega, site_values(lattice, g))

    def __post_init__(self) -> None:
        # eval_shape reconstructs the system with abstract leaves.
        if isinstance(self.Omega, jax.ShapeDtypeStruct):
            return
        Om = jnp.asarray(self.Omega, dtype=float)
        if Om.ndim < 2 or Om.shape[-2] != Om.shape[-1] or not Om.shape[-1]:
            raise ValueError(
                f"Expected Omega of shape (..., N_b, N_b), got {Om.shape}."
            )
        batch, n_b = Om.shape[:-2], Om.shape[-1]
        g = jnp.asarray(self.g, dtype=float)
        if g.ndim == 0:
            g = jnp.full((*batch, n_b), g)
        if g.shape == (*batch, n_b):
            n = n_b
        elif g.shape[:-1] == (*batch, n_b):
            n = g.shape[-1]
        else:
            raise ValueError(
                f"Expected one coupling per mode or mode-spin pair, got {g.shape}."
            )
        w0 = jnp.asarray(self.omega_0, dtype=float)
        if w0.ndim == 0:
            w0 = jnp.full((*batch, n), w0)
        if w0.shape != (*batch, n):
            raise ValueError(f"Expected one frequency per spin, got {w0.shape}.")
        object.__setattr__(self, "omega_0", w0)
        object.__setattr__(self, "Omega", (Om + Om.mT) / 2)
        object.__setattr__(self, "g", g)

    @property
    def coupling(self) -> Array:
        r"""Coupling matrix $g_{lj}$ of shape $(N_b, N)$."""
        if self.g.ndim == self.Omega.ndim:
            return self.g
        return self.g[..., :, None] * jnp.eye(self.n_modes, dtype=self.g.dtype)

    @property
    def n_sites(self) -> int:
        """Number of spins $N$."""
        return int(self.omega_0.shape[-1])

    @property
    def n_modes(self) -> int:
        """Number of bosonic modes $N_b$."""
        return int(self.Omega.shape[-1])

    def to_operator_sum(self) -> OperatorSum:
        """Words on the spins and on the modes, for `fock.compile_operator` and `tn.build_mpo`.

        The Fock space is `ProductSpace((SpinFock(n_sites), BosonFock(n_modes, cutoff)))`. The
        spins and modes of a tensor-network chain may be in any layout.
        """
        if self.Omega.ndim != 2:
            raise ValueError(f"Expected one system, got a batch of shape {self.Omega.shape[:-2]}.")
        spins = np.arange(self.n_sites)[:, None]
        sigma_x, _, sigma_z = (m.real for m in su2.spin_matrices_np(0.5, pauli=True)[:3])

        def on_spins(matrix: np.ndarray, strength: Array) -> OperatorWord:
            return local_spin_word(spins, np.broadcast_to(matrix, (self.n_sites, 1, 2, 2)), strength)

        x = jnp.eye(self.n_modes, 2 * self.n_modes, dtype=self.Omega.dtype)
        couplings = (
            product_word((on_spins(sigma_x, g), boson_linear_word(x_l)))
            for g, x_l in zip(self.coupling, x, strict=True)
        )
        return OperatorSum(
            (on_spins(sigma_z, self.omega_0 / 2), boson_quadratic_word(self.Omega), *couplings)
        )


class SpinBoson(NamedTuple):
    """Ohmic or discrete bath in the even-parity Gaussian frame (1707.05902)."""

    k: Array
    g: Array
    Delta: float

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return spin_boson_energy_terms(state.Delta_R, G, *self)[0]


class Polaron(NamedTuple):
    """Single-electron LLP sector. `ssh=False` gives the Holstein vertex."""

    k: float
    g: float
    ssh: bool = False
    omega: float = 0.5
    t0: float = 1.0

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return polaron_energy_sym(state.Delta_R, G, *self)


class DensityPhonon(NamedTuple):
    r"""Arbitrary Hermitian hopping, real symmetric springs, and density interaction.

    $$
    H = c^\dagger t c + \tfrac{1}{4}(x^T K_x x + p^T K_p p) + x^T B_x n + \tfrac{1}{2} n^T V n + \text{const}.
    $$

    One column per spin orbital; the zero-point energy is included by default.
    """

    hopping: Array
    K_x: Array
    K_p: Array
    B_x: Array
    V: Array | None = None
    constant: float = 0.0
    sector = "bose_fermi"

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        omega_b: Coupling,
        g: Coupling,
        t: Hopping = 1.0,
        mu: Coupling | None = None,
        A_vec: Array | None = None,
        V: Coupling | None = None,
        springs: Coupling | None = None,
        spinful: bool = False,
        U: Coupling | None = None,
    ) -> DensityPhonon:
        r"""Holstein model with one phonon per site.

        The local terms are $\omega_i(x_i^2+p_i^2)/4 + g_i x_i n_i$,
        including the zero-point energy. Each pair can also carry a density
        interaction $V_{ij}n_i n_j$ and a spring $K_{ij}(x_i-x_j)^2/4$.
        The vector potential acts on the fermions. With `spinful=True`,
        $n_i$ is the total density of both spins and `U` adds
        $U_i n_{i\downarrow} n_{i\uparrow}$. All down orbitals precede all up orbitals.
        """
        h = one_body_matrix(lattice, t, mu=mu, A_vec=A_vec)
        K_p = jnp.diag(site_values(lattice, omega_b))
        K_x = K_p if springs is None else K_p + laplacian(lattice, springs)
        B = jnp.diag(site_values(lattice, g))
        interaction = None if V is None else coupling_matrix(lattice, V)
        if spinful:
            h = fermions.spin_block_orbitals(h, h)
            B = jnp.tile(B, (1, 2))
            if interaction is not None:
                interaction = jnp.tile(interaction, (2, 2))
            if U is not None:
                onsite = jnp.diag(site_values(lattice, U))
                zero = jnp.zeros_like(onsite)
                cross = jnp.block([[zero, onsite], [onsite, zero]])
                interaction = cross if interaction is None else interaction + cross
        elif U is not None:
            raise ValueError("An onsite Hubbard interaction requires spinful=True.")
        return cls(h, K_x, K_p, B, interaction)

    def energy(self, state):
        return self._energy(state.density_moments())

    def _energy(self, m):
        E = jnp.sum(self.hopping * m.rho).real + self.constant
        E += (jnp.sum(self.K_x * m.xx) + jnp.sum(self.K_p * m.pp)) / 4
        E += jnp.sum(self.B_x * m.xn)
        return E if self.V is None else E + jnp.sum(self.V * m.nn) / 2

    def _force(self, m):
        """Derivative of the energy with respect to the mean positions."""
        return self.K_x @ m.x / 2 + self.B_x @ jnp.diagonal(m.rho).real

    def relaxed_energy(self, state):
        r"""Energy of `relax(state)`, for solves in which stiff oscillators follow the density at once.

        Minimize `jax.tree_util.Partial(DensityPhonon.relaxed_energy, H)` and apply `relax` to the result.
        """
        m = state.density_moments()
        force = self._force(m)
        return self._energy(m) - force @ jnp.linalg.solve(self.K_x, force)

    def relax(self, state):
        r"""Move the oscillators to the mean positions of lowest energy.

        These are $\langle x \rangle = -2 K_x^{-1} B_x \langle n \rangle$, for a positive $K_x$. The state is a product
        of oscillators and matter, bare or transformed by `LangFirsov`.
        """
        dx = -2 * jnp.linalg.solve(self.K_x, self._force(state.density_moments()))

        def moved(part):
            if isinstance(part, TransformedState):
                return replace(part, reference=moved(part.reference))
            b = part.bosons
            return replace(part, bosons=replace(b, Delta_R=b.Delta_R.at[: dx.size].add(dx)))

        return moved(state)

    def to_operator_sum(
        self,
        boson_factor: int = 0,
        fermion_factor: int = 1,
    ) -> OperatorSum:
        r"""Convert this electron–phonon Hamiltonian into a Layer-2 `OperatorSum`."""
        K_x = jnp.asarray(self.K_x)
        K_p = jnp.asarray(self.K_p)
        n_b = K_x.shape[0]
        z_b = jnp.zeros((n_b, n_b), dtype=jnp.result_type(K_x, K_p))
        h_b = jnp.block([[K_x, z_b], [z_b, K_p]])
        terms = [
            factor_word(
                boson_factor,
                boson_quadratic_word(h_b, kind="boson_quadrature", sector="boson"),
                sector="bose_fermi",
            ),
            factor_word(
                fermion_factor,
                fermion_quadratic_word(self.hopping, kind="fermion_hopping", sector="fermion"),
                sector="bose_fermi",
            ),
            bose_fermi_density_word(self.B_x, sector="bose_fermi"),
        ]
        if self.V is not None:
            terms.append(
                factor_word(
                    fermion_factor,
                    fermion_density_density_word(self.V, sector="fermion"),
                    sector="bose_fermi",
                )
            )
        return OperatorSum(tuple(terms), constant=self.constant, sector="bose_fermi")


class InFrame(NamedTuple):
    r"""Operator $U^\dagger H U$ evaluated in a fixed transformed frame, holding $U$ static during optimization or evolution."""

    hamiltonian: object
    transformation: object

    @property
    def sector(self):
        return (
            getattr(self.transformation, "reference_sector", None)
            or self.hamiltonian.sector
        )

    @property
    def complex_frame(self) -> bool:
        return self.transformation.complex_frame or getattr(self.hamiltonian, "complex_frame", False)

    @property
    def pure_only(self) -> bool:
        return getattr(self.hamiltonian, "pure_only", False) or not self.transformation.is_unitary

    def energy(self, state):
        return self.hamiltonian.energy(TransformedState(state, self.transformation))
