r"""Bose polaron with finite-range interactions, beyond the Bogoliubov approximation (`arXiv:2306.09075`).

An impurity of mass $M$ attracts bosons of mass $m$, which repel each other,

$$
V_{IB}(r) = \frac{g}{2 L_g^2}\, e^{-r^2 / L_g^2},
\qquad
V_{BB}(r) = \frac{U}{2 L_U^2}\, e^{-r^2 / L_U^2},
$$

in a condensate of density $n_0$. In the frame of the impurity (Lee, Low and Pines) its recoil couples the bosons,

$$
H = \sum_k \frac{k^2}{2 \mu_r}\, b_k^\dagger b_k + \hat{V}_{IB} + \hat{V}_{BB}
  + \frac{1}{2M} \sum_{kq} k \cdot q\; b_k^\dagger b_q^\dagger b_q b_k ,
\qquad
\frac{1}{\mu_r} = \frac{1}{m} + \frac{1}{M} ,
$$

and the condensate enters by the replacement $b_0 \to \sqrt{n_0}$, which leaves terms with one to four operators.
`BeyondBogoliubovBosePolaron` holds the matrix elements in spherical waves on a momentum grid and solves three
ansätze: coherent states, Gaussian states, and superpositions of zero, one and two bosons.

Reference: Christianen, Cirac and Schmidt, *Phase diagram for strong-coupling Bose polarons*,
*SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Use `with jax.enable_x64():`, since the energies of the bosons span seven decades.
"""

from copy import replace
from dataclasses import dataclass
from functools import cache
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import Partial

from ... import minimizers
from ...gaussian import bosons
from ...geometry.krylov import eigsh
from ...geometry.tangent import eigh
from ...quadrature import QuadratureGrid
from ...results import SolveResult
from ._gaussian_states import (
    Coordinates,
    follow,
    minimize,
    multiplicity,
    numbers,
    recoil_energy,
    recoil_matrices,
)
from ._numerov import gaussian_scattering_length, interpolated_coupling
from .landau import gaussian_repulsion_mU

# Which of the couplings U_2, U_3 and U_4 (terms with two, one and no condensate operators) take the
# value of the Born approximation instead of the bare U (`2306.09075` Table 1).
_BORN = {
    "CS1": (True, True, True),
    "CS2": (True, True, False),
    "CS3": (False, False, False),
    "GS": (True, True, False),
    "GSU": (False, False, False),
}


@cache
def _attraction_table() -> tuple[np.ndarray, np.ndarray]:
    r"""Inverse scattering lengths $L_g / a_{IB}$ in ascending order and the couplings $\mu_r g$ that give them."""
    weak, strong = np.geomspace(1e-7, 1e-2, 500)[:-1], np.linspace(0.01, 13.8, 2400)
    mug = -np.concatenate([weak, strong])
    return gaussian_scattering_length(mug, xmax=7.0, nsteps=500, inverse=True), mug


def gaussian_attraction_mug(inv_a_over_Lg: float | np.ndarray) -> float | np.ndarray:
    r"""Coupling $\mu_r g < 0$ for which $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$ has a given $L_g / a_{IB}$.

    The potential has at most one bound state, and $L_g / a_{IB}$ must be below 7.5.
    """
    return interpolated_coupling("L_g / a_IB", inv_a_over_Lg, _attraction_table())


def _inverse_length(mug: float) -> float:
    r"""$L_g / a_{IB}$ for the coupling $\mu_r g$, the inverse of `gaussian_attraction_mug`, infinite beyond its range."""
    inv_a, couplings = _attraction_table()
    return float(np.interp(-mug, -couplings, inv_a, right=math.inf))


def _gaussian_partial_waves(x: np.ndarray, width: float, l_max: int) -> np.ndarray:
    r"""Partial waves $\ell \le \ell_{\max}$ of $e^{-|\mathbf{x} - \mathbf{x}'|^2 / w^2}$ between radii `x`."""
    from scipy.special import ive

    z = 2.0 * np.outer(x, x) / width**2
    # exp(-z) times the modified spherical Bessel function i_l(z), which overflows alone.
    scaled = np.sqrt(0.5 * math.pi / z) * ive(np.arange(l_max + 1)[:, None, None] + 0.5, z)
    return np.exp(-((x[:, None] - x) ** 2) / width**2) * scaled


class _Momenta(NamedTuple):
    r"""Momenta $k_i$ below a cutoff and weights $w_i$, from a Gauss–Legendre rule in $x = \ln(k + k_\mathrm{min})$.

    The amplitudes $\sqrt{w_i}\, k_i \psi(k_i)$ of a boson determine $k \psi(k) \sqrt{\mathrm{d}k / \mathrm{d}x}$ as a
    polynomial in $x$. `partial_waves` transforms this polynomial, so the error of a smooth $\psi$ falls exponentially
    with the number of momenta.
    """

    k: Array  # (Nk,)
    w: Array  # (Nk,)
    k_min: float
    cutoff: float

    @classmethod
    def of(cls, n: int, k_min: float, cutoff: float) -> "_Momenta":
        rule = QuadratureGrid.log_gauss_legendre(n, 0.0, cutoff, shift=-k_min)
        return cls(jnp.asarray(rule.nodes), jnp.asarray(rule.weights), k_min, cutoff)

    def partial_waves(self, r: np.ndarray, l_max: int) -> np.ndarray:
        r"""Matrices `(l, r, Nk)` from amplitudes to $\sqrt{2 / \pi} \int \mathrm{d}k\, k^2 j_\ell(k r) \psi(k)$."""
        from numpy.polynomial import legendre
        from scipy.special import spherical_jn

        # The fine grid resolves the logarithm and the oscillations up to the largest radius.
        slices = np.linspace(0.0, self.cutoff, 2 + int(self.cutoff * np.max(r) / 12.0))
        edges = np.union1d(slices, np.geomspace(0.1 * self.k_min, self.cutoff, 25))
        fine = QuadratureGrid.composite_gauss_legendre(edges, 12)
        waves = spherical_jn(np.arange(l_max + 1)[:, None, None], np.outer(r, fine.nodes))

        # Polynomials that vanish at all nodes x_i but one, where they are 1 / sqrt(w_i), with the nodes and weights of
        # the interval from -1 to 1.
        n, length = len(self.k), math.log1p(self.cutoff / self.k_min)
        x, w = legendre.leggauss(n)
        fine_x = 2.0 * np.log1p(fine.nodes / self.k_min) / length - 1.0
        values = legendre.legvander(fine_x, n - 1) * (np.arange(n) + 0.5) @ legendre.legvander(x, n - 1).T * np.sqrt(w)
        dk_dx = 0.5 * length * (fine.nodes + self.k_min)
        return waves * (math.sqrt(2.0 / math.pi) * fine.weights * fine.nodes / np.sqrt(dk_dx)) @ values


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Kernels:
    r"""Matrix elements for unit couplings, which depend only on the grids and the ranges $L_g$ and $L_U$.

    The radial matrices are $\ell$ blocks; $N_k$ and $N_r$ count the momenta and the radii.
    """

    volume: Array  # integral of V_IB, for two condensate operators
    source: Array  # (Nk,) V_IB from the condensate to one boson
    attraction: Array  # (l, Nk, Nk) V_IB between bosons
    fourier: Array  # (Nk,) Fourier transform of V_BB
    bessel: Array  # (l, Nr, Nk) `_Momenta.partial_waves` at the radii
    repulsion: Array  # (l, Nr, Nr) V_BB with the weights of the radii
    exchange: Array  # (l, l, Nr, Nr) V_BB between pairs of partial waves

    @classmethod
    def build(cls, grid: _Momenta, r_grid: QuadratureGrid, L_g: float, L_U: float, l_max: int) -> "_Kernels":
        k, amplitude = np.asarray(grid.k), np.sqrt(np.asarray(grid.w)) * np.asarray(grid.k)
        r, weight = r_grid.nodes, r_grid.weights * r_grid.nodes**2

        # Beyond ten ranges of V_BB, and for the part that the radii do not resolve, the repulsion is local.
        inner = r <= 10.0 * L_U
        repulsion = _gaussian_partial_waves(r, L_U, 2 * l_max) / L_U**2 * np.outer(inner, inner)
        local = np.maximum(0.25 * math.sqrt(math.pi) * L_U - repulsion[0] @ weight, 0.0)
        repulsion = repulsion * np.outer(weight, weight) + np.diag(local * weight)

        # Squares of the Wigner symbols (l l' L; 0 0 0), as integrals of three Legendre polynomials.
        x, w = np.polynomial.legendre.leggauss(2 * l_max + 1)
        P, m = np.polynomial.legendre.legvander(x, 2 * l_max), 2.0 * np.arange(2 * l_max + 1) + 1.0
        P_low, m_low = P[:, : l_max + 1], m[: l_max + 1]
        wigner = 0.5 * np.einsum("x,xl,xn,xL->lnL", w, P_low, P_low, P)
        exchange = 0.25 * np.einsum("l,n,L,lnL,Lab->lnab", m_low, m_low, m, wigner, repulsion)

        source = math.sqrt(math.pi / 8.0) * L_g * amplitude * np.exp(-((0.5 * k * L_g) ** 2))
        attraction = _gaussian_partial_waves(k, 2.0 / L_g, l_max) * np.outer(amplitude, amplitude)
        fourier = 0.5 * math.pi**1.5 * L_U * np.exp(-((0.5 * k * L_U) ** 2))
        return cls(
            volume=jnp.asarray(0.5 * math.pi**1.5 * L_g),
            source=jnp.asarray(source),
            attraction=jnp.asarray(0.25 * L_g / math.sqrt(math.pi) * attraction),
            fourier=jnp.asarray(fourier),
            bessel=jnp.asarray(grid.partial_waves(r, l_max)),
            repulsion=jnp.asarray(repulsion[: l_max + 1]),
            exchange=jnp.asarray(exchange),
        )


class _Hamiltonian(NamedTuple):
    """Couplings and matrix elements of one ansatz."""

    g: Array  # strength of V_IB
    condensate: Array  # sqrt(n0)
    kinetic: Array  # (Nk,) k^2 / 2 mu_r
    shift: Array  # (Nk,) repulsion of one boson by the condensate, n0 U_2 V_BB(k)
    recoil: Array  # (l_max, Nk, Nk) `recoil_matrices`
    cubic: Array  # sqrt(n0) U_3
    quartic: Array  # U_4
    kernels: _Kernels

    @property
    def vacuum(self) -> Array:
        """Energy of the condensate in V_IB."""
        return self.g * self.condensate**2 * self.kernels.volume

    @property
    def source(self) -> Array:
        """(Nk,) amplitude of V_IB for one boson from the condensate."""
        return self.g * self.condensate * self.kernels.source

    @property
    def one_boson(self) -> Array:
        """(l, Nk, Nk) energy of one boson. As for a displaced boson, its repulsion by the condensate counts twice."""
        return jnp.diag(self.kinetic + 2.0 * self.shift) + self.g * self.kernels.attraction


def _density(H: _Hamiltonian, phi: Array, G: Array, F: Array) -> Array:
    r"""Density of the bosons at the impurity, weighted with $V_{IB}(r) / g$."""
    correlations = G.at[0].add(jnp.outer(phi, phi))
    excited = jnp.sum(multiplicity(G) * H.kernels.attraction * correlations)
    return H.condensate**2 * H.kernels.volume + 2.0 * H.condensate * H.kernels.source @ phi + excited


def _energy_without_impurity(H: _Hamiltonian, phi: Array, G: Array, F: Array) -> Array:
    r"""Energy of a Gaussian state (`2306.09075` Eq. 88) apart from $V_{IB}$.

    `phi` is the displacement $\langle b_k \rangle$ in the $s$ wave. `G` and `F` are the connected correlations
    $\langle b_k^\dagger b_q \rangle$ and $\langle b_k b_q \rangle$ of one magnetic sublevel in every partial wave, zero
    for a coherent state. The anomalous part of the repulsion by the condensate is left out, because the Born couplings
    $U_2$ and $U_3$ contain it. The variant `"GSU"` leaves it out as well.
    """
    bessel, repulsion, m = H.kernels.bessel, H.kernels.repulsion, multiplicity(G)
    G_r, F_r = bessel @ G @ bessel.mT, bessel @ F @ bessel.mT
    field = bessel[0] @ phi / math.sqrt(4.0 * math.pi)
    density = field**2 + jnp.diagonal(jnp.sum(m * G_r, axis=0)) / (4.0 * math.pi)

    squeezed = jnp.diagonal(jnp.sum(m * G, axis=0))
    one_body = H.kinetic @ (phi**2 + squeezed) + H.shift @ (2.0 * phi**2 + squeezed)
    cubic = 16.0 * math.pi**2 * density @ repulsion[0] @ field
    cubic += 2.0 * math.pi * jnp.sum(m * repulsion * G_r * (field[:, None] + field))
    quartic = 4.0 * math.pi**2 * density @ repulsion[0] @ density
    quartic += 2.0 * math.pi * jnp.sum(m * repulsion * (G_r + F_r) * jnp.outer(field, field))
    quartic += _exchange_energy(G_r, H) + _exchange_energy(F_r, H)
    return one_body + recoil_energy(phi, G, F, H.recoil) + H.cubic * cubic + H.quartic * quartic


def _energy(H: _Hamiltonian, phi: Array, G: Array, F: Array) -> Array:
    """Energy of a Gaussian state relative to the condensate without the impurity."""
    return _energy_without_impurity(H, phi, G, F) + H.g * _density(H, phi, G, F)


def _exchange_energy(A_r: Array, H: _Hamiltonian) -> Array:
    """Repulsion of two bosons with the correlations `A_r` between their positions, for a unit coupling."""
    return jnp.sum(A_r * jnp.sum(H.kernels.exchange * A_r, axis=1))


def _checked(mode: str, *modes: str) -> str:
    if mode not in modes:
        raise ValueError(f"mode must be one of {', '.join(modes)}, got {mode!r}.")
    return mode


def _coordinates(H: _Hamiltonian) -> Coordinates:
    levels = H.kinetic + 2.0 * H.shift
    return Coordinates.of(jnp.broadcast_to(levels, (len(H.kernels.attraction), len(levels))), H.recoil)


@jax.jit
def _solve_coherent(H: _Hamiltonian, phi: Array, tol: Array, max_steps: Array) -> SolveResult:
    """Local minimum of the energy among coherent states, by L-BFGS in the coordinates of `Coordinates`."""
    empty, scale = jnp.zeros_like(H.kernels.attraction), 1.0 / jnp.sqrt(H.kinetic + 2.0 * H.shift)
    found = minimizers.lbfgs(
        lambda z: _energy(H, scale * z, empty, empty), phi / scale, gtol=tol, max_steps=max_steps, memory=15
    )
    return replace(found, value=scale * found.value)


def _amplitudes(v: Array, n: int) -> tuple[Array, Array, Array]:
    r"""Amplitudes $\beta_0$ of no boson, $\beta_k$ of one boson and $F^{(\ell)}_{kq}$ of a pair in a flat vector.

    $F_{kq} = \langle 0 \vert b_k b_q \vert \psi \rangle$, for one magnetic sublevel, takes the place of the anomalous
    correlations of a Gaussian state. The vector holds $\beta_0$, $\beta_k$ and
    $\alpha^{(\ell)}_{kq} = F^{(\ell)}_{kq} \sqrt{(2\ell + 1) / 2}$, which makes its norm that of the state.
    """
    alpha = v[1 + n :].reshape(-1, n, n)
    return v[0], v[1 : 1 + n], (alpha + alpha.mT) / jnp.sqrt(2.0 * multiplicity(alpha))


def _vector(b0: Array, b1: Array, F: Array) -> Array:
    """Inverse of `_amplitudes`."""
    alpha = F * jnp.sqrt(0.5 * multiplicity(F))
    return jnp.concatenate([jnp.reshape(b0, 1), b1, alpha.ravel()])


def _pair_energy(v: Array, H: _Hamiltonian) -> Array:
    r"""$\langle \psi \vert H - E_0 \vert \psi \rangle$ for up to two bosons (`2306.09075` Eqs. 89–91)."""
    b0, b1, F = _amplitudes(v, len(H.kinetic))
    bessel, m, h = H.kernels.bessel, multiplicity(F), H.one_boson
    b1_r, F_r = bessel[0] @ b1 / math.sqrt(4.0 * math.pi), bessel @ F @ bessel.mT
    source = 2.0 * H.source @ (b0 * b1 + F[0] @ b1)
    one_body = b1 @ h[0] @ b1 + jnp.sum(m * F * (h @ F))
    recoil = -jnp.sum(H.recoil * F[:-1] * F[1:])
    cubic = 4.0 * math.pi * jnp.sum(m * H.kernels.repulsion * F_r * b1_r)
    return source + one_body + recoil + H.cubic * cubic + H.quartic * _exchange_energy(F_r, H)


@jax.jit
def _pair_product(H: _Hamiltonian, v: Array) -> Array:
    """Product of $H - E_0$ with a vector, as half the gradient of its quadratic form."""
    return 0.5 * jax.grad(_pair_energy)(v, H)


@jax.jit
def _pair_precondition(levels: Array, modes: Array, energy: Array, v: Array) -> Array:
    r"""Divide by $\max(|H_1 - E|, 0.3 |E|)$, with the part $H_1$ of $H - E_0$ that does not couple bosons.

    `levels` and `modes` are the energies and eigenvectors of one boson in every partial wave.
    """

    def weights(free):
        return 1.0 / jnp.maximum(jnp.abs(free - energy), jnp.maximum(0.3 * jnp.abs(energy), 1e-6))

    b0, b1, F = _amplitudes(v, levels.shape[1])
    b1 = modes[0] @ ((b1 @ modes[0]) * weights(levels[0]))
    F = modes @ ((modes.mT @ F @ modes) * weights(levels[:, :, None] + levels[:, None, :])) @ modes.mT
    return _vector(b0 * weights(0.0), b1, F)


@jax.jit
def _pair_moments(v: Array, H: _Hamiltonian) -> dict[str, Array]:
    r"""Residue $\beta_0^2$, $\langle b_k \rangle$ and connected $\langle b_k^\dagger b_q \rangle$ of a state."""
    b0, b1, F = _amplitudes(v, len(H.kinetic))
    mean = b0 * b1 + F[0] @ b1
    G = (F @ F).at[0].add(jnp.outer(b1, b1) - jnp.outer(mean, mean))
    return {"Z": b0**2, "mean": mean, "G": G}


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class BeyondBogoliubovBosePolaron:
    r"""Impurity in a Bose gas with finite-range attraction $V_{IB}$ and repulsion $V_{BB}$ (`2306.09075`).

    Build a model with `create`. `with_params` changes its couplings and keeps the grids and the matrix
    elements on them, which take most of the time to compute, and the compiled solvers.

    `stationary_states` follows the Gaussian states of the polaron and of the cluster, and the unstable ones between
    them. `solve_coherent`, `solve_gaussian` and `solve_double_excitation` find a minimum at the scattering length of
    the model and return a `SolveResult`. Its `value` holds the parameters of the ansatz and is a start for `init` of a
    nearby model, and `objective` is the energy relative to the condensate without the impurity. `aux` holds

    - `"Z"`: the quasiparticle residue, the overlap with the condensate squared.
    - `"N_ex"`: the number of bosons outside of the condensate mode.
    - `"Delta_N"`: the number of extra bosons around the impurity, $\int \mathrm{d}^3 r\, [\rho(r) - n_0]$.
    - `"mean"` and `"G"`: $\langle b_k \rangle$ in the $s$ wave, and the connected correlations
      $\langle b_k^\dagger b_q \rangle - \langle b_k^\dagger \rangle \langle b_q \rangle$ of one magnetic sublevel in
      every partial wave. `radial_density` computes $\rho(r)$ from them.
    """

    M_over_m: float
    inv_a_IB: float
    n0: float
    a_B: float
    m: float
    L_g: float
    L_U: float
    grid: _Momenta
    kernels: _Kernels

    @classmethod
    def create(
        cls,
        M_over_m: float,
        inv_a_IB: float,
        n0: float,
        a_B: float,
        *,
        L_g: float = 1.0,
        L_U: float = 2.3,
        l_max: int = 3,
        m: float = 1.0,
        n_grid: int = 24,
        k_min: float | None = None,
        cutoff: float | None = None,
        r_grid: QuadratureGrid | None = None,
    ) -> "BeyondBogoliubovBosePolaron":
        r"""Model for scattering lengths $a_{IB}$ and $a_B$, with partial waves up to `l_max`.

        Parameters
        ----------
        M_over_m : float
            Mass ratio of the impurity and a boson; `inf` for an immobile impurity.
        inv_a_IB : float
            Inverse scattering length of the impurity and a boson, zero at unitarity.
        n0 : float
            Density of the condensate.
        a_B : float
            Scattering length of two bosons.
        L_g, L_U : float, optional
            Ranges of $V_{IB}$ and $V_{BB}$.
        l_max : int, optional
            Highest partial wave.
        m : float, optional
            Mass of a boson.
        n_grid : int, optional
            Number of momenta. With 24 of them the relative error of the $1 / a_{IB}$ at which the polaron breaks down
            is at most $10^{-4}$ in five systems of `2306.09075`. Its convergence with `l_max` is slower.
        k_min, cutoff : float, optional
            The momentum below which the grid is dense, and the largest one, by default $0.03 / L_g$ and $7 / L_g$. In
            vacuum $k_\mathrm{min}$ is $1 / L_g$ by default: there bosons of low momentum cost almost no energy, and the
            search for a Gaussian state would collect ever more of them.
        r_grid : QuadratureGrid, optional
            Radii for the repulsion. If they are too far apart, the bosons gather between them and avoid each other's
            repulsion.
        """
        if k_min is None:
            k_min = (0.03 if n0 > 0.0 else 1.0) / L_g
        grid = _Momenta.of(n_grid, k_min, 7.0 / L_g if cutoff is None else cutoff)
        if r_grid is None:
            k_healing = math.sqrt(8.0 * math.pi * a_B * n0)
            edges = [0.0, 1.5 * L_U, 4.0 * L_U, 7.0 * L_U, 10.0 * L_U]
            r_max = max(20.0 * L_U, min(5.0 / max(k_healing, 1e-3), 300.0 * L_g))
            while 2.5 * edges[-1] < r_max:
                edges.append(2.5 * edges[-1])
            r_grid = QuadratureGrid.composite_gauss_legendre([*edges, r_max], 12)
        kernels = _Kernels.build(grid, r_grid, L_g, L_U, l_max)
        return cls(*map(float, (M_over_m, inv_a_IB, n0, a_B, m, L_g, L_U)), grid, kernels)

    def with_params(self, **changes: float) -> "BeyondBogoliubovBosePolaron":
        """Return the model with other values of `M_over_m`, `inv_a_IB`, `n0`, `a_B` or `m`, on the same grids."""
        if fixed := changes.keys() - {"M_over_m", "inv_a_IB", "n0", "a_B", "m"}:
            raise TypeError(f"The matrix elements depend on {sorted(fixed)}: create a new model.")
        return replace(self, **{name: float(value) for name, value in changes.items()})

    @property
    def l_max(self) -> int:
        """Highest partial wave."""
        return self.kernels.bessel.shape[0] - 1

    @property
    def mu_r(self) -> float:
        """Reduced mass of the impurity and a boson."""
        return self.m / (1.0 + 1.0 / self.M_over_m)

    @property
    def g(self) -> float:
        r"""Coupling of $V_{IB}$ that gives the scattering length $a_{IB}$."""
        return gaussian_attraction_mug(self.inv_a_IB * self.L_g) / self.mu_r

    @property
    def U(self) -> float:
        r"""Coupling of $V_{BB}$ that gives the scattering length $a_B$."""
        return gaussian_repulsion_mU(self.a_B / self.L_U) / self.m

    @property
    def U_B(self) -> float:
        r"""Coupling of $V_{BB}$ that gives $a_B$ in the Born approximation."""
        return 8.0 * self.a_B / (math.sqrt(math.pi) * self.L_U * self.m)

    def _hamiltonian(self, mode: str) -> _Hamiltonian:
        U2, U3, U4 = (self.U_B if born else self.U for born in _BORN[mode])
        return _Hamiltonian(
            g=self.g,
            condensate=math.sqrt(self.n0),
            kinetic=self.grid.k**2 / (2.0 * self.mu_r),
            shift=self.n0 * U2 * self.kernels.fourier,
            recoil=recoil_matrices(self.grid.k, self.M_over_m * self.m, self.l_max),
            cubic=math.sqrt(self.n0) * U3,
            quartic=U4,
            kernels=self.kernels,
        )

    def _finished(self, found: SolveResult, Z: Array, mean: Array, G: Array) -> SolveResult:
        r"""Add the expectation values to a result, and raise `NotConverged` if it is unfinished.

        The extra bosons are $\Delta N = N_\mathrm{ex} + 2 \sqrt{n_0} \int \mathrm{d}^3 r\, \langle b(r) \rangle$, and
        the integral is an amplitude at $k = 0$, which the first node gives. Integrating $\rho(r) - n_0$ instead would
        need radii far beyond the healing length of the cloud, which is $\sqrt{m / \mu_r}$ times that of the condensate.
        """
        excited = mean @ mean + jnp.trace(jnp.sum(multiplicity(G) * G, axis=0))
        condensed = math.pi * math.sqrt(8.0 * self.n0) * mean[0] / (self.grid.k[0] * jnp.sqrt(self.grid.w[0]))
        aux = {"Z": Z, "N_ex": excited, "Delta_N": excited + condensed, "mean": mean, "G": G}
        return replace(found, aux=aux).to_host().checked()

    def radial_density(self, r: Array, mean: Array, G: Array) -> tuple[Array, Array]:
        r"""Density $\rho(r)$ of bosons and $\mathrm{d}N / \mathrm{d}R = 4 \pi r^2 [\rho - n_0]$ (`2306.09075` Eq. 13).

        `mean` and `G` are those of a solver's `aux`.
        """
        r = np.asarray(r)
        waves = self.grid.partial_waves(r, self.l_max) / math.sqrt(4.0 * math.pi)
        excited = jnp.sum(multiplicity(G) * (waves @ G) * waves, axis=(0, 2))
        density = (math.sqrt(self.n0) + waves[0] @ mean) ** 2 + excited
        return density, 4.0 * math.pi * r**2 * (density - self.n0)

    def stationary_states(
        self,
        stop: float,
        *,
        mode: str = "GS",
        growth: float = 1.12,
        tol: float = 1e-9,
        max_steps: int = 3000,
    ) -> SolveResult:
        r"""Stationary Gaussian states, stable or not, from a weak attraction to $1 / a_{IB}$ = `stop`.

        The states are ordered by the density $B$ of the bosons at the impurity, weighted with $V_{IB}(r) / g$. It
        starts at that of the condensate, and it is held fixed in every minimization. Where $1 / a_{IB}$ rises with $B$
        the states are stable, first the polaron, and after a turning point possibly the cluster. The parameter
        `inv_a_IB` is not used, and `n0` must be positive.

        Returns
        -------
        SolveResult
            Stacked results. `value` holds the states $(\phi, \eta)$ of `solve_gaussian`, and `aux` the arrays
            `"density"`, `"inv_a"`, `"E"`, the number of excitations `"N_ex"` and the residue `"Z"`, which
            `stable_branches` interpolates.

        Parameters
        ----------
        stop : float
            Largest $1 / a_{IB}$ of interest. The curve ends at the first state beyond it.
        mode : str, optional
            Repulsion, `"GS"` or `"GSU"` as in `solve_gaussian`.
        growth : float, optional
            Factor from one $B - B_\mathrm{free}$ to the next, where $B_\mathrm{free}$ is that of the condensate.
        tol, max_steps : float, int, optional
            Tolerance and largest number of L-BFGS steps for every state.
        """
        H = self._hamiltonian(_checked(mode, "GS", "GSU"))
        return follow(
            Partial(_energy_without_impurity, H),
            Partial(_density, H),
            _coordinates(H),
            -gaussian_attraction_mug(0.0) / self.mu_r,
            lambda g: _inverse_length(self.mu_r * g) / self.L_g,
            lambda inv_a: inv_a[-1] > stop,
            growth=growth,
            tol=tol,
            max_steps=max_steps,
        )

    def solve_coherent(
        self, *, mode: str = "CS1", init: Array | None = None, tol: float = 1e-9, max_steps: int = 1000
    ) -> SolveResult:
        r"""Minimize the energy of a coherent state, the Gross–Pitaevskii theory of the polaron.

        `mode` selects the repulsion (`2306.09075` Table 1): the Born coupling in all terms (`"CS1"`), the bare coupling
        only between bosons outside of the condensate (`"CS2"`), or the bare coupling in all terms (`"CS3"`). `value`
        holds $\phi_k = \langle b_k \rangle$, and `init` a start for it, by default zero. Raises `NotConverged` if a
        component of the gradient is above `tol` after `max_steps` steps, for coordinates in which the energy of bosons
        that interact only with the condensate is the square of the norm.
        """
        H = self._hamiltonian(_checked(mode, "CS1", "CS2", "CS3"))
        start = jnp.zeros_like(self.grid.k) if init is None else jnp.asarray(init)
        found = _solve_coherent(H, start, tol, max_steps)
        phi = found.value
        return self._finished(found, jnp.exp(-(phi @ phi)), phi, jnp.zeros_like(self.kernels.attraction))

    def solve_gaussian(
        self,
        *,
        mode: str = "GS",
        init: tuple[Array, Array] | None = None,
        tol: float = 1e-8,
        max_steps: int = 3000,
    ) -> SolveResult:
        r"""Minimize the energy of a Gaussian state, a displaced and squeezed vacuum.

        `value` holds the displacement $\phi$ and the squeezing $\eta^{(\ell)}$, with $G = \sinh^2\eta$ and
        $F = \sinh\eta \cosh\eta$. The energy can have several local minima, and the search stays near its start.
        `stationary_states` shows which ones there are.

        Parameters
        ----------
        mode : str, optional
            Repulsion (`2306.09075` Table 1): `"GS"` with the Born coupling in the terms that contain the
            condensate, or `"GSU"` with the bare coupling in all terms.
        init : tuple[Array, Array], optional
            Start $(\phi, \eta)$. By default the condensate without excitations or, for $n_0 = 0$, a cloud of a few
            bosons within the range of $V_{IB}$. For $n_0 = 0$ a displacement of zero stays zero.
        tol : float, optional
            Tolerance for the largest component of the gradient, for coordinates in which the energy of bosons that
            interact only with the condensate is the square of the norm.
        max_steps : int, optional
            Largest number of L-BFGS steps. `NotConverged` is raised if they do not reach the tolerance.
        """
        H = self._hamiltonian(_checked(mode, "GS", "GSU"))
        if init is not None:
            phi, eta = init
        elif self.n0 > 0.0:
            phi, eta = jnp.zeros_like(self.grid.k), jnp.zeros_like(self.kernels.attraction)
        else:
            profile = jnp.exp(-0.5 * (self.grid.k * self.L_g) ** 2)
            profile = profile / jnp.linalg.norm(profile)
            decay = 0.55 ** jnp.arange(1.0, self.l_max + 2.0)
            phi, eta = 2.5 * profile, decay[:, None, None] * jnp.outer(profile, profile)
        found = minimize(Partial(_energy, H), _coordinates(H), phi, eta, tol, max_steps)
        phi, eta = found.value
        return self._finished(found, numbers(phi, eta)[1], phi, bosons.pure_squeezing_gf(eta)[0])

    def solve_double_excitation(
        self, *, sector: str = "full", init: Array | None = None, tol: float = 1e-9, max_steps: int = 1000
    ) -> SolveResult:
        r"""Lowest superposition of the condensate with up to two excited bosons, by LOBPCG (`geometry.krylov.eigsh`).

        The couplings are those of `"GS"`. `value` is the normalized vector of amplitudes, and `init` the one of a
        nearby model. Raises `NotConverged` if the norm of the residual is above $\mathrm{tol}\,\max(1, |E - E_0|)$
        after about `max_steps` products with $H$, where $E_0$ is the energy of the condensate alone. Two bosons have
        energies over seven decades. The preconditioner therefore divides by the distance between $E$ and the energies
        of bosons that do not repel each other, and it is updated after 30 products, after 60 more, and so on.

        Without a condensate the number of bosons is conserved, and `sector` must select it: `"single"` for a
        dimer with the impurity, by full diagonalization, or `"pair"` for a trimer.
        """
        if sector not in (("single", "pair") if self.n0 == 0.0 else ("full",)):
            raise ValueError(f"sector must be 'full' for n0 > 0, and 'single' or 'pair' for n0 = 0, got {sector!r}.")
        H = self._hamiltonian("GS")
        k = self.grid.k
        levels, modes = eigh(H.one_boson)
        empty = jnp.zeros_like(modes)
        if sector == "single":
            vector = _vector(0.0, modes[0][:, 0], empty)
            return self._finished(SolveResult(vector, 0.0, 1, True, levels[0, 0]), **_pair_moments(vector, H))

        profile = jnp.exp(-0.5 * (k * self.L_g) ** 2)
        pair = empty.at[0].set(jnp.outer(profile, profile))
        pair = pair.at[1:2].set(0.2 * jnp.outer(k * profile, k * profile))
        start = _vector(0.0, jnp.zeros_like(k), pair)
        start = start / jnp.linalg.norm(start)
        if sector == "full":
            single = -H.source / jnp.maximum(H.kinetic + 2.0 * H.shift, 1e-4)
            start = start + _vector(1.0, single / jnp.linalg.norm(single), empty)
        vector = start if init is None else init + 0.01 * start
        if sector == "pair":
            vector = vector.at[: 1 + k.size].set(0.0)

        product = Partial(_pair_product, H)
        energy = vector @ product(vector) / (vector @ vector)
        steps, length, converged = 0, 30, False
        while not converged and steps < max_steps:
            precondition = Partial(_pair_precondition, levels, modes, energy)
            limit = min(length, max_steps - steps)
            # LOBPCG keeps the sector of its start and the symmetry of the pairs. With `ncv=1` it is used for small
            # matrices, too, which are diagonalized in full otherwise.
            found = eigsh(product, vector, tol=tol, max_steps=limit, precondition=precondition, ncv=1)
            energy, vector = found.value
            steps, length, converged = steps + int(found.steps), 2 * length, bool(found.converged)
        vector = jnp.where(vector[0] < 0.0, -vector, vector)
        result = SolveResult(vector, found.residual, steps, converged, H.vacuum + energy)
        return self._finished(result, **_pair_moments(vector, H))


__all__ = ["BeyondBogoliubovBosePolaron", "gaussian_attraction_mug"]
