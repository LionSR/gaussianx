r"""Self-bound dipolar Bose gases in Gaussian states with cylindrical symmetry (arXiv:2002.11298).

Follows Y. Wang, L. Guo, S. Yi, and T. Shi, *Theory for self-bound states of dipolar
Bose–Einstein condensates*, *Phys. Rev. Research* **2**, 043074 (2020). Atoms with
magnetic moments along $z$ interact through a contact, a dipolar and a conservative
three-body interaction. With lengths in $\mu\mathrm{m}$ and energies in
$E_0 = \hbar^2 / (M\,\mu\mathrm{m}^2)$,

$$
H = \int \hat\psi^\dagger \Bigl(-\frac{\nabla^2}{2}\Bigr) \hat\psi
+ \frac{1}{2} \iint \hat\psi^\dagger(\mathbf{r})\, \hat\psi^\dagger(\mathbf{r}')\,
U(\mathbf{r} - \mathbf{r}')\, \hat\psi(\mathbf{r}')\, \hat\psi(\mathbf{r})
+ \frac{g_3}{6} \int \hat\psi^{\dagger 3} \hat\psi^3,
\qquad
\tilde{U}(\mathbf{k}) = g_0 + c_{\mathrm{dd}} \Bigl(\frac{k_z^2}{k^2} - \frac{1}{3}\Bigr).
$$

The variational state is a real Gaussian state with the condensate
$\phi = \langle\hat\psi\rangle$ and the correlations
$G = \langle\delta\hat\psi^\dagger\, \delta\hat\psi\rangle$ and
$F = \langle\delta\hat\psi\, \delta\hat\psi\rangle$, which are diagonal in the angular
momentum $m$ and in the parity in $z$. One symmetric matrix $S$ per sector describes
all pure states of this kind,

$$
G = S^2, \qquad F = S \sqrt{1 + S^2}, \qquad N = \|\phi\|^2 + \sum_m \|S_m\|^2,
$$

so the states of $N$ atoms form a sphere.

Two approximations serve for comparison: `solve_squeezed_coherent_gpe` keeps one
squeezed mode, and `solve_egpe` is the extended Gross–Pitaevskii equation, a condensate
with the Lee–Huang–Yang energy of its quantum fluctuations.

Use double precision (`with jax.enable_x64():`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import minimizers
from ..gaussian.bosons import pure_squeezing_gf
from ..geometry import eigh
from ..quadrature import QuadratureGrid
from ..results import SolveResult

HBAR = 1.054571817e-34  # J s
ATOMIC_MASS = 1.66053906660e-27  # kg
BOHR_MAGNETON = 9.2740100783e-24  # J/T
VACUUM_PERMEABILITY = 4.0 * math.pi * 1e-7  # T m/A
BOHR_RADIUS = 5.29177210903e-5  # micrometers


@dataclass(frozen=True, slots=True)
class DipolarSpecies:
    r"""Magnetic atoms with a mass in kg, a dipolar length $a_{\mathrm{dd}}$ in Bohr radii and $g_3 / \hbar$ in $\mathrm{m}^6/\mathrm{s}$.

    The default of $g_3$ is the value that the paper fits to the measured number distribution of $^{164}$Dy.
    """

    mass: float
    a_dd: float
    g3_over_hbar: float = 6.73e-40

    @classmethod
    def from_moment(cls, mass: float, moment: float) -> DipolarSpecies:
        r"""Atoms with the magnetic moment $\mu$ in Bohr magnetons.

        Their dipolar length is $a_{\mathrm{dd}} = \mu_0 \mu^2 M / (12 \pi \hbar^2)$. The moment 9.93 that the paper
        takes for $^{164}$Dy gives $130.8\,a_B$ with the mass of this atom.
        """
        a_dd = VACUUM_PERMEABILITY * (moment * BOHR_MAGNETON) ** 2 * mass / (12.0 * math.pi * HBAR**2)
        return cls(mass, a_dd * 1e6 / BOHR_RADIUS)

    def couplings(self, eps_dd: float) -> tuple[float, float, float]:
        r"""Contact, dipolar and three-body coupling $(g_0, c_{\mathrm{dd}}, g_3)$ at $\varepsilon_{\mathrm{dd}} = a_{\mathrm{dd}} / a_s$.

        In the units of this module, $g_0 = 4 \pi a_s$, $c_{\mathrm{dd}} = 12 \pi a_{\mathrm{dd}}$, and the third one
        is $M g_3 / \hbar^2$ in $\mu\mathrm{m}^4$.
        """
        c_dd = 12.0 * math.pi * self.a_dd * BOHR_RADIUS
        return c_dd / (3.0 * eps_dd), c_dd, self.g3_over_hbar * self.mass / HBAR * 1e24

    def lhy_coupling(self, eps_dd: float) -> float:
        r"""Coupling $\gamma = \frac{32}{3} g_0 \sqrt{a_s^3 / \pi}\, \mathcal{Q}_5$ of the Lee–Huang–Yang energy $\frac{2}{5} \gamma n^{5/2}$.

        $\mathcal{Q}_5 = \mathrm{Re} \int_0^1 [1 + \varepsilon_{\mathrm{dd}} (3 u^2 - 1)]^{5/2}\, du$ averages
        over the directions of the momentum. The imaginary part, from unstable phonons, is left out.
        """
        a_s = self.a_dd * BOHR_RADIUS / eps_dd
        u = QuadratureGrid.gauss_legendre(128)
        q5 = u.weights @ np.maximum(1.0 + eps_dd * (3.0 * u.nodes**2 - 1.0), 0.0) ** 2.5
        return 32.0 / 3.0 * 4.0 * math.pi * a_s * math.sqrt(a_s**3 / math.pi) * float(q5)


def _radial_modes(m: int, n: int, R_max: float, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Wave numbers and values at `rho` of the `n` lowest modes $\propto J_m(k \rho)$ that vanish at `R_max`.

    They are normalized to $\int_0^{R_{\max}} f^2\, 2 \pi \rho\, d\rho = 1$.
    """
    from scipy.special import jn_zeros, jv

    zeros = jn_zeros(m, n)
    k = zeros / R_max
    return k, jv(m, np.outer(rho, k)) / (math.sqrt(math.pi) * R_max * np.abs(jv(m + 1, zeros)))


def _axial_modes(parity: int, n: int, Z_max: float, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Wave numbers and values at `z` of the `n` lowest cosines (parity 0) or sines (1) of period $2 Z_{\max}$.

    They are normalized on the $2 n$ midpoints of $(-Z_{\max}, Z_{\max})$, where the constant and
    the highest sine have the square 1 instead of 1/2 on average.
    """
    j = np.arange(n) + parity
    k = math.pi / Z_max * j
    return k, (np.sin if parity else np.cos)(np.outer(z, k)) / np.sqrt(Z_max * np.where(j % n == 0, 2.0, 1.0))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class CylindricalDipolarGrid:
    r"""Wave functions $f(\rho, z)\, e^{i m \varphi}$, even or odd in $z$, on $D = N_\rho N_z$ nodes with $z > 0$.

    A wave function is stored by its amplitudes $\sqrt{v_i}\, f(\mathbf{r}_i)$, where $v_i$ is the
    volume that belongs to node $i$ on both sides of $z = 0$. Parity 0 is even, parity 1 is odd.
    """

    rho: Array  # (N_rho,)
    z: Array  # (N_z,)
    volume: Array  # (D,)
    K: Array  # (2, m_max + 1, D, D): kinetic energy
    U_dd: Array  # (2, 2 m_max + 1, D, D): dipolar interaction for c_dd = 1 by the parity and |m| transferred
    radial_basis: Array  # (m_max + 1, N_rho, N_rho): radial modes on the nodes
    axial_basis: Array  # (2, N_z, N_z): axial modes on the nodes
    R_max: Array
    Z_max: Array

    @property
    def D(self) -> int:
        r"""Number of nodes."""
        return self.volume.shape[0]

    @property
    def m_max(self) -> int:
        r"""Largest angular momentum of the squeezed modes."""
        return self.K.shape[1] - 1

    @classmethod
    def create(cls, Nr: int, Nz_half: int, R_max: float, Z_max: float, *, m_max: int = 0) -> CylindricalDipolarGrid:
        r"""Grid with `Nr` nodes in $(0, R_{\max})$ and `Nz_half` nodes in $(0, Z_{\max})$, in $\mu\mathrm{m}$.

        The modes are Bessel functions that vanish at $R_{\max}$, and cosines and sines of period
        $2 Z_{\max}$. The dipolar interaction is an integral over the continuum of wave vectors
        instead of a sum over those of the box, which would include the periodic images of the cloud.
        """
        if Nr < 4 or Nz_half < 4 or m_max < 0 or R_max <= 0.0 or Z_max <= 0.0:
            raise ValueError("Require Nr >= 4, Nz_half >= 4, m_max >= 0 and positive R_max and Z_max.")
        R_max, Z_max = float(R_max), float(Z_max)
        from scipy.linalg import polar
        from scipy.special import jn_zeros, jv

        # Radial nodes and areas of the discrete Hankel transform of order 0, and midpoints in z.
        zeros = jn_zeros(0, Nr + 1)
        rho = R_max * zeros[:-1] / zeros[-1]
        area = math.pi * (2.0 * R_max / (zeros[-1] * jv(1, zeros[:-1]))) ** 2
        dz = Z_max / Nz_half
        z = dz * (np.arange(Nz_half) + 0.5)

        # The radial modes are orthonormal on the nodes only approximately; their polar factor is exactly orthogonal.
        def basis_and_kinetic(weights, k, modes):
            basis, _ = polar(np.sqrt(weights)[:, None] * modes)
            return basis, (0.5 * k**2 * basis) @ basis.T

        radial_basis, K_rho = zip(
            *(basis_and_kinetic(area, *_radial_modes(m, Nr, R_max, rho)) for m in range(m_max + 1)), strict=True
        )
        axial_basis, K_z = zip(
            *(basis_and_kinetic(np.full(Nz_half, 2.0 * dz), *_axial_modes(p, Nz_half, Z_max, z)) for p in (0, 1)),
            strict=True,
        )
        K = [[np.kron(K_r, np.eye(Nz_half)) + np.kron(np.eye(Nr), K_a) for K_r in K_rho] for K_a in K_z]

        # The integral ends at the largest wave numbers of the modes with m = 0. The interaction depends on the
        # direction of the wave vector alone, so it varies fastest near zero, where the panels are finest.
        k_rho = QuadratureGrid.composite_gauss_legendre(
            zeros[-2] / R_max * np.array([0.0, 0.005, 0.025, 0.1, 0.35, 1.0]), [12, 14, 16, 20, 24]
        )
        k_z = QuadratureGrid.composite_gauss_legendre(
            math.pi / dz * np.array([0.0, 0.01, 0.06, 0.25, 1.0]), [12, 14, 16, 20]
        )
        direction = k_z.nodes**2 / (k_rho.nodes[:, None] ** 2 + k_z.nodes**2) - 1.0 / 3.0
        waves = np.stack([np.cos(np.outer(z, k_z.nodes)), np.sin(np.outer(z, k_z.nodes))])
        axial = np.einsum("ab,pkb,plb->apkl", k_z.weights * direction, waves, waves, optimize=True)
        bessel = np.stack([jv(m, np.outer(rho, k_rho.nodes)) for m in range(2 * m_max + 1)])
        weights = k_rho.weights * k_rho.nodes / (2.0 * math.pi**2)
        U_dd = np.einsum("a,mia,mja,apkl->pmikjl", weights, bessel, bessel, axial, optimize=True)

        D = Nr * Nz_half
        return cls(
            rho=jnp.asarray(rho),
            z=jnp.asarray(z),
            volume=jnp.asarray(np.repeat(area, Nz_half) * 2.0 * dz),
            K=jnp.asarray(np.array(K)),
            U_dd=jnp.asarray(U_dd.reshape(2, 2 * m_max + 1, D, D)),
            radial_basis=jnp.asarray(np.array(radial_basis)),
            axial_basis=jnp.asarray(np.array(axial_basis)),
            R_max=jnp.asarray(R_max),
            Z_max=jnp.asarray(Z_max),
        )

    def gaussian(self, sigma_r: float, sigma_z: float) -> Array:
        r"""Normalized amplitudes of $\exp[-\rho^2 / (2 \sigma_\rho^2) - z^2 / (2 \sigma_z^2)]$."""
        exponent = (self.rho[:, None] / sigma_r) ** 2 + (self.z / sigma_z) ** 2
        psi = jnp.sqrt(self.volume) * jnp.exp(-0.5 * exponent).ravel()
        return psi / jnp.linalg.norm(psi)

    def spread(self, atoms: Array) -> Array:
        r"""Root mean squares of $\rho$ and $z$ for a cloud with the numbers `atoms` at the nodes."""
        share = (atoms / jnp.sum(atoms)).reshape(self.rho.size, self.z.size)
        return jnp.sqrt(jnp.stack([jnp.sum(share, axis=1) @ self.rho**2, jnp.sum(share, axis=0) @ self.z**2]))

    def interpolation(self, parity: int, m: int, rho: ArrayLike, z: ArrayLike) -> np.ndarray:
        r"""Matrix from the amplitudes of a sector to the values $f(\rho, z)$ at one or more points."""
        rho, z = np.broadcast_arrays(np.atleast_1d(rho), z)
        radial = _radial_modes(m, self.rho.size, float(self.R_max), rho)[1] @ np.asarray(self.radial_basis[m]).T
        axial = _axial_modes(parity, self.z.size, float(self.Z_max), z)[1] @ np.asarray(self.axial_basis[parity]).T
        return (radial[:, :, None] * axial[:, None, :]).reshape(len(rho), self.D)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False, slots=True)
class DipolarGSTState:
    r"""Real Gaussian state with the condensate $\phi$ and one symmetric squeezing matrix $S$ per sector."""

    phi: Array  # (D,): even in z, with m = 0
    S: Array  # (2, m_max + 1, D, D): parity and |m|; the sectors m and -m share one matrix

    @classmethod
    def gaussian(
        cls, grid: CylindricalDipolarGrid, N_atoms: float, *, f_c: float, sigma_r: float, sigma_z: float
    ) -> DipolarGSTState:
        r"""Condensate with the fraction `f_c` of the atoms and one squeezed mode with the rest, both of Gaussian shape."""
        psi = grid.gaussian(sigma_r, sigma_z)
        S = jnp.zeros_like(grid.K).at[0, 0].set(jnp.sqrt((1.0 - f_c) * N_atoms) * jnp.outer(psi, psi))
        return cls(jnp.sqrt(f_c * N_atoms) * psi, S)

    @property
    def multiplicity(self) -> Array:
        r"""Number of sectors, 1 or 2, that share each matrix."""
        return jnp.where(jnp.arange(self.S.shape[1]) == 0, 1.0, 2.0)

    def atoms(self) -> Array:
        r"""Number of atoms at every node."""
        return self.phi**2 + jnp.einsum("m,pmij->i", self.multiplicity, self.S**2)

    def coherent_number(self) -> Array:
        r"""Number of atoms $N_c = \|\phi\|^2$ in the condensate."""
        return self.phi @ self.phi

    def squeezed_number(self) -> Array:
        r"""Number of atoms $N_s = \mathrm{tr}\, G$ in the squeezed modes."""
        return jnp.sum(self.multiplicity[:, None, None] * self.S**2)

    def total_number(self) -> Array:
        r"""Number of atoms $N = N_c + N_s$."""
        return self.coherent_number() + self.squeezed_number()

    def coherent_fraction(self) -> Array:
        r"""Coherent fraction $f_c = N_c / N$."""
        return self.coherent_number() / self.total_number()

    def correlations(self) -> tuple[Array, Array]:
        r"""Correlations $G$ and $F$ with the shape of `S`."""
        # One call per sector: a CPU runs separate decompositions in parallel, but the matrices of one batch in turn.
        sectors = self.S.reshape(-1, *self.S.shape[-2:])
        G, F = zip(*(pure_squeezing_gf(S, chart="sinh") for S in sectors), strict=True)
        return jnp.stack(G).reshape(self.S.shape), jnp.stack(F).reshape(self.S.shape)

    def number_variance(self) -> Array:
        r"""Variance $\phi^T (1 + 2 G + 2 F)\, \phi + 2\, \mathrm{tr}\, F^2$ of the number of atoms."""
        G, F = self.correlations()
        condensate = self.phi @ (self.phi + 2.0 * (G + F)[0, 0] @ self.phi)
        return condensate + 2.0 * jnp.sum(self.multiplicity[:, None, None] * F**2)

    def squeezed_occupations(self) -> Array:
        r"""Occupations of the squeezed modes, the eigenvalues of $G$, in descending order."""
        occupations = eigh(self.S)[0] ** 2
        return jnp.sort(jnp.concatenate([occupations, occupations[:, 1:]], axis=1).ravel(), descending=True)


def _energies(
    grid: CylindricalDipolarGrid, phi: Array, G: Array, F: Array, g0: Array, c_dd: Array, g3: Array
) -> Array:
    r"""Kinetic, two-body and three-body energy of a Gaussian state.

    With the density matrix $\rho = \phi \phi^T + G$, the pair matrix $\kappa = \phi \phi^T + F$ and
    their diagonals $n$ and $a$, Wick's theorem gives for two points $i$ and $j$ in space

    $$
    \langle\hat\psi_i^\dagger \hat\psi_j^\dagger \hat\psi_j \hat\psi_i\rangle
    = n_i n_j + \rho_{ij}^2 + \kappa_{ij}^2 - 2 \phi_i^2 \phi_j^2,
    \qquad
    \langle\hat\psi_i^{\dagger 3} \hat\psi_i^3\rangle
    = 6 n^3 + 9 n a^2 - (18 n + 12 a - 16 \phi^2)\, \phi^4.
    $$
    """
    m = np.arange(-grid.m_max, grid.m_max + 1)
    rho, kappa = (X.at[0, 0].add(jnp.outer(phi, phi))[:, abs(m)] for X in (G, F))
    n, a = (jnp.einsum("pmii->i", X) for X in (rho, kappa))
    condensate = phi**2
    U = c_dd * grid.U_dd + g0 * jnp.diag(1.0 / grid.volume)

    # Between two sectors, the interaction transfers the product of their parities and the difference of
    # their angular momenta.
    U_same, U_other = U[:, abs(m[:, None] - m)]
    exchange = sum(
        jnp.sum(U_same * (even[:, None] * even + odd[:, None] * odd) + 2.0 * U_other * even[:, None] * odd)
        for even, odd in (rho, kappa)
    )

    kinetic = jnp.sum(grid.K[:, abs(m)] * rho)
    two_body = 0.5 * (n @ U[0, 0] @ n + exchange) - condensate @ U[0, 0] @ condensate
    triples = 6.0 * n**3 + 9.0 * n * a**2 - (18.0 * n + 12.0 * a - 16.0 * condensate) * condensate**2
    return jnp.stack([kinetic, two_body, g3 / 6.0 * jnp.sum(triples / grid.volume**2)])


def gst_energies(
    grid: CylindricalDipolarGrid, state: DipolarGSTState, g0: float | Array, c_dd: float | Array, g3: float | Array
) -> Array:
    r"""Kinetic, two-body and three-body energy of a Gaussian state in $E_0$, Eqs. (SM5) and (SM6) of the paper."""
    return _energies(grid, state.phi, *state.correlations(), g0, c_dd, g3)


def _minimize(energy, init, N_atoms, gtol, max_steps) -> SolveResult:
    r"""Minimize `energy(x)` by L-BFGS over arrays $x$ whose squared norm is the number of atoms."""

    def with_number(x):
        norm_squared = sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(x))
        return jax.tree.map(lambda leaf: leaf * jnp.sqrt(N_atoms / norm_squared), x)

    # Only the direction of x enters the energy, so its gradient is inversely proportional to the norm of x.
    # The start is scaled too, so that `gtol` does not depend on the norm of `init`.
    found = minimizers.lbfgs(
        lambda x: energy(with_number(x)), with_number(init), gtol=gtol, max_steps=max_steps, memory=15
    )
    return copy.replace(found, value=with_number(found.value))


@jax.jit
def solve_dipolar_gst(
    grid: CylindricalDipolarGrid,
    init: DipolarGSTState,
    N_atoms: float,
    g0: float,
    c_dd: float,
    g3: float,
    *,
    gtol: float = 1e-4,
    max_steps: int = 1000,
) -> SolveResult:
    r"""Gaussian state of lowest energy with `N_atoms` atoms, from `init` scaled to this number.

    `value` holds the `DipolarGSTState` and `objective` its energy in $E_0$. The search finds a local minimum:
    next to the first-order transition between the gas and the liquid, compare the energies from several starts.
    """
    # The variables are phi and the upper triangles of S in one vector, with weights that make the squared
    # norm of both together the number of atoms.
    upper = np.triu_indices(grid.D)
    weight = jnp.sqrt(init.multiplicity[:, None] * np.where(upper[0] == upper[1], 1.0, 2.0))
    triangles = weight * init.S[..., *upper]

    def unpack(x):
        phi, entries = x
        S = jnp.zeros_like(grid.K).at[..., *upper].set(entries.reshape(triangles.shape) / weight)
        return DipolarGSTState(phi, S + jnp.triu(S, 1).mT)

    found = _minimize(
        lambda x: jnp.sum(gst_energies(grid, unpack(x), g0, c_dd, g3)),
        (init.phi, triangles.ravel()), N_atoms, gtol, max_steps,
    )
    return copy.replace(found, value=unpack(found.value))


@jax.jit
def solve_squeezed_coherent_gpe(
    grid: CylindricalDipolarGrid,
    init: tuple[Array, Array],
    N_atoms: float,
    g0: float,
    c_dd: float,
    g3: float,
    *,
    gtol: float = 1e-6,
    max_steps: int = 400,
) -> SolveResult:
    r"""Gaussian state of lowest energy with one squeezed mode, Eq. (11) of the paper.

    `init` and `value` hold the amplitudes $(\phi_c, \phi_s)$ of the condensate and of the squeezed mode, which
    must not vanish. With $N_s = \|\phi_s\|^2$, they stand for $N = \|\phi_c\|^2 + N_s$,
    $G = \phi_s \phi_s^T$ and $F = \sqrt{1 + 1 / N_s}\; G$.
    """

    def energy(x):
        phi_c, phi_s = x
        G = jnp.zeros_like(grid.K).at[0, 0].set(jnp.outer(phi_s, phi_s))
        return jnp.sum(_energies(grid, phi_c, G, jnp.sqrt(1.0 + 1.0 / (phi_s @ phi_s)) * G, g0, c_dd, g3))

    return _minimize(energy, init, N_atoms, gtol, max_steps)


def egpe_energy(
    grid: CylindricalDipolarGrid, phi: Array, g0: float | Array, c_dd: float | Array, gamma: float | Array
) -> Array:
    r"""Extended Gross–Pitaevskii energy

    $$
    E[\phi] = \int d^3 r \Bigl[\frac{1}{2} |\nabla \phi|^2 + \frac{1}{2} |\phi|^2 (U * |\phi|^2)
    + \frac{2}{5} \gamma\, |\phi|^5\Bigr].
    $$

    `phi` holds the amplitudes of $\phi$ on the nodes, and `gamma` is `DipolarSpecies.lhy_coupling`.
    """
    n = phi**2
    U = c_dd * grid.U_dd[0, 0] + g0 * jnp.diag(1.0 / grid.volume)
    return phi @ grid.K[0, 0] @ phi + 0.5 * n @ U @ n + 0.4 * gamma * jnp.sum(n**2.5 / grid.volume**1.5)


@jax.jit
def solve_egpe(
    grid: CylindricalDipolarGrid,
    init: Array,
    N_atoms: float,
    g0: float,
    c_dd: float,
    gamma: float,
    *,
    gtol: float = 1e-6,
    max_steps: int = 500,
) -> SolveResult:
    r"""Condensate of lowest extended Gross–Pitaevskii energy with `N_atoms` atoms, from the amplitudes `init`.

    `aux["mu"]` is the chemical potential $dE / dN$.
    """

    def energy(phi):
        return egpe_energy(grid, phi, g0, c_dd, gamma)

    found = _minimize(energy, init, N_atoms, gtol, max_steps)
    mu = 0.5 * found.value @ jax.grad(energy)(found.value) / N_atoms
    return copy.replace(found, aux={"mu": mu})


def densities(grid: CylindricalDipolarGrid, state: DipolarGSTState, rho: ArrayLike, z: ArrayLike) -> np.ndarray:
    r"""Densities of the condensate and of the squeezed modes at the points $(\rho, z)$, in $\mu\mathrm{m}^{-3}$.

    `rho` and `z` are arrays or numbers that broadcast to one list of points. The result has the shape `(2, n_points)`.
    """
    S = np.asarray(state.S)
    squeezed = 0.0
    for parity, m in np.ndindex(S.shape[:2]):
        values = grid.interpolation(parity, m, rho, z) @ S[parity, m]  # G = S^2 with a symmetric S
        squeezed = squeezed + (2.0 if m else 1.0) * np.sum(values**2, axis=1)
    return np.stack([(grid.interpolation(0, 0, rho, z) @ np.asarray(state.phi)) ** 2, squeezed])


def particle_number_distribution(state: DipolarGSTState, n_max: int = 4096) -> np.ndarray:
    r"""Probabilities $P(n)$ to find $n = 0, \dots, n_{\max} - 1$ atoms; `n_max` must exceed all likely numbers.

    $P(n)$ is the Fourier transform of $\langle e^{i \theta \hat{N}}\rangle$, a product over the eigenvectors of $S$. The
    vector with the eigenvalue $\sinh\xi$ and the overlap $\beta$ with $\phi$ contributes, with $t = \tanh\xi$,

    $$
    \langle e^{i \theta \hat{n}}\rangle = \sqrt{\frac{1 - t^2}{1 - t^2 w^2}}
    \exp\Bigl[\beta^2\, \frac{(1 - t)(w - 1)}{1 - t w}\Bigr], \qquad w = e^{i \theta}.
    $$
    """
    w = np.exp(2j * np.pi / n_max * np.arange(n_max))
    s, modes = np.linalg.eigh(np.asarray(state.S))
    beta = np.zeros_like(s)
    beta[0, 0] = np.asarray(state.phi) @ modes[0, 0]
    log_chi = np.zeros(n_max, dtype=complex)
    for parity, m in np.ndindex(s.shape[:2]):
        s_j, beta_j = s[parity, m, :, None], beta[parity, m, :, None]
        t = s_j / np.sqrt(1.0 + s_j**2)
        vacuum = -0.5 * (np.log1p(s_j**2) + np.log(1.0 - (t * w) ** 2))
        displaced = beta_j**2 * (1.0 - t) * (w - 1.0) / (1.0 - t * w)
        log_chi += (2.0 if m else 1.0) * np.sum(vacuum + displaced, axis=0)
    return np.maximum(np.fft.fft(np.exp(log_chi)).real / n_max, 0.0)


__all__ = [
    "ATOMIC_MASS",
    "BOHR_MAGNETON",
    "BOHR_RADIUS",
    "HBAR",
    "VACUUM_PERMEABILITY",
    "CylindricalDipolarGrid",
    "DipolarGSTState",
    "DipolarSpecies",
    "densities",
    "egpe_energy",
    "gst_energies",
    "particle_number_distribution",
    "solve_dipolar_gst",
    "solve_egpe",
    "solve_squeezed_coherent_gpe",
]
