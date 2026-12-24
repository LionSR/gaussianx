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
ansätze for the ground state: coherent states, Gaussian states, and superpositions of zero, one and two bosons.

Reference: Christianen, Cirac and Schmidt, *Phase diagram for strong-coupling Bose polarons*,
*SciPost Phys.* **16**, 067 (2024), [`arXiv:2306.09075`](https://arxiv.org/abs/2306.09075).

Use `with jax.enable_x64():`, since the energies of the bosons span seven decades.
"""

from collections.abc import Callable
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
from ...geometry.tangent import eigh, symmetric_function
from ...quadrature import QuadratureGrid, pchip_interpolate
from ...results import SolveResult
from ._numerov import gaussian_scattering_length
from .landau import gaussian_repulsion_mU
from .spherical import SphericalBosePolaron, SphericalMomentumGrid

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
    r"""Exact bare coupling $\mu_r g < 0$ reproducing $L_g / a_{IB}$ for $V_{IB}(r) = \frac{g}{2 L_g^2} e^{-r^2 / L_g^2}$."""
    mug = np.interp(inv_a_over_Lg, *_attraction_table())
    return float(mug) if np.ndim(inv_a_over_Lg) == 0 else mug


def _multiplicity(blocks: Array) -> Array:
    r"""Number of magnetic sublevels $2\ell + 1$ for each of the matrices `blocks`, one per partial wave."""
    return 2.0 * jnp.arange(len(blocks))[:, None, None] + 1.0


def _gaussian_partial_waves(x: np.ndarray, width: float, l_max: int) -> np.ndarray:
    r"""Partial waves $\ell \le \ell_{\max}$ of $e^{-|\mathbf{x} - \mathbf{x}'|^2 / w^2}$ between radii `x`."""
    from scipy.special import ive

    z = 2.0 * np.outer(x, x) / width**2
    # exp(-z) times the modified spherical Bessel function i_l(z), which overflows alone.
    scaled = np.sqrt(0.5 * math.pi / z) * ive(np.arange(l_max + 1)[:, None, None] + 0.5, z)
    return np.exp(-((x[:, None] - x) ** 2) / width**2) * scaled


def _bessel_transform(grid: SphericalMomentumGrid, r: np.ndarray, l_max: int) -> np.ndarray:
    r"""Matrices from boson amplitudes on the momentum grid to partial waves at the radii `r`.

    The factor `sinc` averages the oscillation over the momenta that one node stands for.
    """
    from scipy.special import spherical_jn

    k, w = np.asarray(grid.k), np.asarray(grid.w)
    waves = spherical_jn(np.arange(l_max + 1)[:, None, None], np.outer(r, k))
    return waves * np.sinc(np.outer(r, w) / (2.0 * math.pi)) * k * np.sqrt(2.0 * w / math.pi)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Kernels:
    r"""Matrix elements for unit couplings, which depend only on the grids and the ranges $L_g$ and $L_U$.

    The radial matrices are $\ell$ blocks; $N_k$ and $N_r$ count the momenta and the radii.
    """

    source: Array  # (Nk,) V_IB from the condensate to one boson
    attraction: Array  # (l, Nk, Nk) V_IB between bosons
    fourier: Array  # (Nk,) Fourier transform of V_BB
    bessel: Array  # (l, Nr, Nk) `_bessel_transform` to the radii
    repulsion: Array  # (l, Nr, Nr) V_BB with the weights of the radii
    exchange: Array  # (l, l, Nr, Nr) V_BB between pairs of partial waves

    @classmethod
    def build(cls, grid: SphericalMomentumGrid, r_grid: QuadratureGrid, L_g: float, L_U: float, l_max: int):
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
            source=jnp.asarray(source),
            attraction=jnp.asarray(0.25 * L_g / math.sqrt(math.pi) * attraction),
            fourier=jnp.asarray(fourier),
            bessel=jnp.asarray(_bessel_transform(grid, r, l_max)),
            repulsion=jnp.asarray(repulsion[: l_max + 1]),
            exchange=jnp.asarray(exchange),
        )


class _Hamiltonian(NamedTuple):
    """Matrix elements for the couplings of one ansatz."""

    E0: Array  # energy of the condensate in V_IB
    f: Array  # (Nk,) creates one boson from the condensate
    h: Array  # (l, Nk, Nk) kinetic energy and V_IB of one boson
    shift: Array  # (Nk,) repulsion of one boson by the condensate, n0 U_2 V_BB(k)
    recoil: Array  # (l_max, Nk, Nk) l k q / M, between the partial waves l - 1 and l
    cubic: Array  # sqrt(n0) U_3
    quartic: Array  # U_4
    kernels: _Kernels


def _coherent_energy(phi: Array, H: _Hamiltonian) -> Array:
    r"""Energy of the coherent state with $\langle b_k \rangle = \phi_k$ in the $s$ wave."""
    field = H.kernels.bessel[0] @ phi / math.sqrt(4.0 * math.pi)
    density, potential = field**2, H.kernels.repulsion[0] @ field**2
    one_body = 2.0 * H.f @ phi + phi @ H.h[0] @ phi + 2.0 * H.shift @ phi**2
    return H.E0 + one_body + 4.0 * math.pi**2 * potential @ (4.0 * H.cubic * field + H.quartic * density)


def _gaussian_energy(phi: Array, G: Array, F: Array, H: _Hamiltonian) -> Array:
    r"""Energy of a Gaussian state (`2306.09075` Eq. 88).

    `G` and `F` are the connected correlations $\langle b_k^\dagger b_q \rangle$ and $\langle b_k b_q \rangle$ of one
    magnetic sublevel in every partial wave. The anomalous part of the repulsion by the condensate is left out,
    because the Born couplings $U_2$ and $U_3$ contain it. The variant `"GSU"` leaves it out as well.
    """
    bessel, repulsion = H.kernels.bessel, H.kernels.repulsion
    m = _multiplicity(G)
    G_r, F_r = bessel @ G @ bessel.mT, bessel @ F @ bessel.mT
    field = bessel[0] @ phi / math.sqrt(4.0 * math.pi)
    density = jnp.diagonal(jnp.sum(m * G_r, axis=0)) / (4.0 * math.pi)
    condensed = jnp.outer(phi, phi)

    one_body = jnp.sum(m * (H.h + jnp.diag(H.shift)) * G)
    recoil = G.at[0].add(condensed)[:-1] * G[1:] - F.at[0].add(condensed)[:-1] * F[1:]
    cubic = 16.0 * math.pi**2 * density @ repulsion[0] @ field + 2.0 * math.pi * jnp.sum(
        m * repulsion * G_r * (field[:, None] + field)
    )
    quartic = (
        4.0 * math.pi**2 * density @ repulsion[0] @ (density + 2.0 * field**2)
        + 2.0 * math.pi * jnp.sum(m * repulsion * (G_r + F_r) * jnp.outer(field, field))
        + _exchange_energy(G_r, H)
        + _exchange_energy(F_r, H)
    )
    interaction = H.cubic * cubic + H.quartic * quartic
    return _coherent_energy(phi, H) + one_body + jnp.sum(H.recoil * recoil) + interaction


def _exchange_energy(A_r: Array, H: _Hamiltonian) -> Array:
    """Repulsion of two bosons with the correlations `A_r` between their positions, for a unit coupling."""
    return jnp.sum(A_r * jnp.sum(H.kernels.exchange * A_r, axis=1))


@jax.jit
def _linear_response(H: _Hamiltonian) -> Array:
    """Displacement of lowest energy without the cubic and quartic repulsion, or zero if there is no minimum.

    Close to a bound state it diverges, and a norm above 20 is reduced to 2.
    """
    h = H.h[0] + jnp.diag(2.0 * H.shift)
    phi = jnp.where(jnp.linalg.eigvalsh(h)[0] > 0.0, jnp.linalg.solve(h, -H.f), 0.0)
    norm = jnp.linalg.norm(phi)
    return jnp.where(norm > 20.0, 2.0 / norm, 1.0) * phi


@jax.jit
def _solve_coherent(phi0: Array, H: _Hamiltonian, tol: Array, max_steps: Array) -> SolveResult:
    """L-BFGS with coordinates scaled by the diagonal of the quadratic part of the energy."""
    scale = jnp.sqrt(jnp.maximum(jnp.diagonal(H.h[0]) + 2.0 * H.shift, 1e-4))
    found = minimizers.lbfgs(
        lambda z: _coherent_energy(z / scale, H), scale * phi0, gtol=tol, max_steps=max_steps, memory=15
    )
    phi = found.value / scale
    energy, gradient = jax.value_and_grad(_coherent_energy)(phi, H)
    residual = jnp.linalg.norm(gradient)
    aux = {"Z": jnp.exp(-(phi @ phi)), "mean": phi, "G": jnp.zeros_like(H.h)}
    return SolveResult(phi, residual, found.steps, residual < tol * jnp.maximum(1.0, jnp.abs(energy)), energy, aux)


@jax.jit
def _solve_gaussian(
    phi0: Array, xi0: Array, H: _Hamiltonian, displaced: Array, tol: Array, max_steps: Array
) -> SolveResult:
    r"""L-BFGS in $\phi$ and $\eta = \mathrm{artanh}\,\xi$, scaled like `_solve_coherent`; $\phi = 0$ if `displaced` is 0."""
    diagonal = jnp.diagonal(H.h, axis1=1, axis2=2) + H.shift
    scale_phi = jnp.sqrt(jnp.maximum(diagonal[0] + H.shift, 1e-2))
    scale_eta = jnp.sqrt(jnp.maximum(diagonal[:, :, None] + diagonal[:, None, :], 1e-2))

    def state(z):
        return displaced * z[0] / scale_phi, *bosons.pure_squeezing_gf(z[1] / scale_eta)

    found = minimizers.lbfgs(
        lambda z: _gaussian_energy(*state(z), H),
        (scale_phi * phi0, scale_eta * symmetric_function(jnp.arctanh, xi0)[1]),
        gtol=tol,
        max_steps=max_steps,
        memory=15,
    )
    phi, G, F = state(found.value)
    xi = jnp.linalg.solve(jnp.eye(len(phi)) + G, F)
    energy, (g_phi, g_G, g_F) = jax.value_and_grad(_gaussian_energy, argnums=(0, 1, 2))(phi, G, F, H)
    g_xi = (g_F + g_G @ xi + xi @ g_G + xi @ g_F @ xi) / _multiplicity(xi)
    residual = jnp.maximum(
        0.5 * displaced * jnp.max(jnp.abs(g_phi)), 0.5 * jnp.max(jnp.abs(g_xi + g_xi.mT))
    )
    aux = {"Z": SphericalBosePolaron.residue_from_xi(phi, xi), "mean": phi, "G": G}
    return SolveResult((phi, 0.5 * (xi + xi.mT)), residual, found.steps, found.converged, energy, aux)


@jax.jit
def _out_of_phase(phi: Array, xi: Array, H: _Hamiltonian) -> Array:
    r"""Whether the state with $-\phi$ has a lower energy. The condensate fixes the phase of the displacement."""
    G, F = bosons.pure_squeezing_gf(xi, chart="xi")
    return _gaussian_energy(-phi, G, F, H) < _gaussian_energy(phi, G, F, H)


def _amplitudes(v: Array, n: int) -> tuple[Array, Array, Array]:
    r"""Amplitudes $\beta_0$ of no boson, $\beta_k$ of one boson and $F^{(\ell)}_{kq}$ of a pair in a flat vector.

    $F_{kq} = \langle 0 \vert b_k b_q \vert \psi \rangle$, for one magnetic sublevel, takes the place of the anomalous
    correlations of a Gaussian state. The vector holds $\beta_0$, $\beta_k$ and
    $\alpha^{(\ell)}_{kq} = F^{(\ell)}_{kq} \sqrt{(2\ell + 1) / 2}$, which makes its norm that of the state.
    """
    alpha = v[1 + n :].reshape(-1, n, n)
    return v[0], v[1 : 1 + n], (alpha + alpha.mT) / jnp.sqrt(2.0 * _multiplicity(alpha))


def _vector(b0: Array, b1: Array, F: Array) -> Array:
    """Inverse of `_amplitudes`."""
    alpha = F * jnp.sqrt(0.5 * _multiplicity(F))
    return jnp.concatenate([jnp.reshape(b0, 1), b1, alpha.ravel()])


def _pair_energy(v: Array, H: _Hamiltonian) -> Array:
    r"""$\langle \psi \vert H - E_0 \vert \psi \rangle$ for up to two bosons (`2306.09075` Eqs. 89–91)."""
    b0, b1, F = _amplitudes(v, len(H.f))
    bessel, m = H.kernels.bessel, _multiplicity(F)
    h = H.h + jnp.diag(2.0 * H.shift)
    b1_r, F_r = bessel[0] @ b1 / math.sqrt(4.0 * math.pi), bessel @ F @ bessel.mT
    source = 2.0 * H.f @ (b0 * b1 + F[0] @ b1)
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
    r"""Divide by $\max(|H_1 - E|, 0.3 |E|)$, with $H_1$ the part of $H - E_0$ that does not couple bosons to each other.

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
    r"""Residue $\beta_0^2$, $\langle b_k \rangle$ and connected $\langle b_k^\dagger b_q \rangle$ of a normalized state."""
    b0, b1, F = _amplitudes(v, len(H.f))
    mean = b0 * b1 + F[0] @ b1
    G = (F @ F).at[0].add(jnp.outer(b1, b1) - jnp.outer(mean, mean))
    return {"Z": b0**2, "mean": mean, "G": G}


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class BeyondBogoliubovBosePolaron:
    r"""Impurity in a Bose gas with finite-range attraction $V_{IB}$ and repulsion $V_{BB}$ (`2306.09075`).

    Build a model with `create`. `with_params` changes its couplings and keeps the grids and the matrix
    elements on them, which take most of the time to compute, and the compiled solvers.

    `solve_coherent`, `solve_gaussian` and `solve_double_excitation` return a `SolveResult`. Its `value` holds the
    parameters of the ansatz and is a start for `init` of a nearby model, and `objective` is the energy
    relative to the condensate without the impurity. `aux` holds

    - `"Z"`: the quasiparticle residue, the overlap with the condensate squared.
    - `"N_ex"`: the number of bosons outside of the condensate mode.
    - `"Delta_N"`: the number of extra bosons around the impurity, $\int \mathrm{d}^3 r\, [\rho(r) - n_0]$.
    - `"mean"` and `"G"`: $\langle b_k \rangle$ in the $s$ wave, and the connected correlations
      $\langle b_k^\dagger b_q \rangle - \langle b_k^\dagger \rangle \langle b_q \rangle$ of one magnetic sublevel in every
      partial wave. `radial_density` computes $\rho(r)$ from them.
    """

    M_over_m: float
    inv_a_IB: float
    n0: float
    a_B: float
    m: float
    L_g: float
    L_U: float
    grid: SphericalMomentumGrid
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
        cutoff: float | None = None,
        grid: SphericalMomentumGrid | None = None,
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
        n_grid, cutoff : int, float, optional
            Size and largest momentum (default $9 / L_g$) of the default momentum grid, which resolves the
            inverse healing length.
        grid, r_grid : SphericalMomentumGrid, QuadratureGrid, optional
            Momenta, and radii for the repulsion, instead of the default grids.
        """
        if n0 > 0.0:
            k_healing = math.sqrt(8.0 * math.pi * max(a_B, 1e-3) * n0)
            k_min = min(0.05 * k_healing, 5e-3 / L_g)
            r_max = min(5.0 / max(k_healing, 1e-3), 300.0 * L_g)
        else:
            k_min, r_max = 0.02 / max(L_g, L_U), 100.0 * L_g
        if grid is None:
            grid = SphericalMomentumGrid.log_mapped(n_grid, 9.0 / L_g if cutoff is None else cutoff, k_min)
        if r_grid is None:
            edges = [0.0, 1.5 * L_U, 4.0 * L_U, 7.0 * L_U, 10.0 * L_U]
            r_max = max(20.0 * L_U, r_max)
            while 2.5 * edges[-1] < r_max:
                edges.append(2.5 * edges[-1])
            r_grid = QuadratureGrid.composite_gauss_legendre([*edges, r_max], max(7, min(12, grid.size // 3)))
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
        k, kernels = self.grid.k, self.kernels
        waves = jnp.arange(1.0, self.l_max + 1.0)[:, None, None]
        return _Hamiltonian(
            E0=0.5 * math.pi**1.5 * self.L_g * self.g * self.n0,
            f=self.g * math.sqrt(self.n0) * kernels.source,
            h=jnp.diag(k**2 / (2.0 * self.mu_r)) + self.g * kernels.attraction,
            shift=self.n0 * U2 * kernels.fourier,
            recoil=waves * jnp.outer(k, k) / (self.M_over_m * self.m),
            cubic=math.sqrt(self.n0) * U3,
            quartic=U4,
            kernels=kernels,
        )

    def _finished(self, found: SolveResult, rtol: float = 0.0) -> SolveResult:
        r"""Add the numbers of bosons to a result that holds `"mean"` and `"G"`, and raise `NotConverged` if it is unfinished.

        The extra bosons are $\Delta N = N_\mathrm{ex} + 2 \sqrt{n_0} \int \mathrm{d}^3 r\, \langle b(r) \rangle$, and the integral
        is an amplitude at $k = 0$, which the first node gives. Integrating $\rho(r) - n_0$ instead would need radii far
        beyond the healing length of the cloud, which is $\sqrt{m / \mu_r}$ times that of the condensate.

        Rounding of $E$ can end a line search before the tolerance, so a residual below $\mathrm{rtol}\,\max(1, |E|)$
        counts as converged. The energy error is quadratic in the gradient, but $Z$ and $\Delta N$ are linear in it
        along soft low-momentum modes, so a gradient of $10^{-5}$ can already shift them by a percent.
        """
        mean, G = found.aux["mean"], found.aux["G"]
        excited = mean @ mean + jnp.trace(jnp.sum(_multiplicity(G) * G, axis=0))
        condensed = math.pi * math.sqrt(8.0 * self.n0) * mean[0] / (self.grid.k[0] * jnp.sqrt(self.grid.w[0]))
        numbers = {"N_ex": excited, "Delta_N": excited + condensed}
        rounded = found.residual < rtol * jnp.maximum(1.0, jnp.abs(found.objective))
        return replace(found, converged=found.converged | rounded, aux=found.aux | numbers).to_host().checked()

    def radial_density(self, r: Array, mean: Array, G: Array, *, alias_free: bool = True) -> tuple[Array, Array]:
        r"""Density $\rho(r)$ of the bosons and $\mathrm{d}N / \mathrm{d}R = 4 \pi r^2 [\rho(r) - n_0]$ (`2306.09075` Eq. 13).

        `mean` and `G` are those of a solver's `aux`. The momentum grid alone causes ripples at distances beyond
        the inverse of its spacing. By default the amplitudes are therefore interpolated (PCHIP) to a dense grid.
        `alias_free=False` averages the Bessel functions over the spacing instead, like the solvers do.
        """
        r = np.asarray(r)
        if alias_free:
            to_radii = self._interpolated_transform(r)
        else:
            bessel = _bessel_transform(self.grid, r, self.l_max)
            to_radii = lambda amplitudes: bessel @ amplitudes
        field = to_radii(jnp.asarray(mean)[None, :, None])[0, :, 0] / math.sqrt(4.0 * math.pi)
        occupations, orbitals = eigh(jnp.asarray(G))
        weights = _multiplicity(G)[:, 0] * occupations / (4.0 * math.pi)
        density = (math.sqrt(self.n0) + field) ** 2 + jnp.einsum("lrc,lc->r", to_radii(orbitals) ** 2, weights)
        return density, 4.0 * math.pi * r**2 * (density - self.n0)

    def _interpolated_transform(self, r: np.ndarray) -> Callable[[Array], Array]:
        r"""Transform to the radii `r` through a dense momentum grid.

        Interpolated is $\psi(k)$, the amplitude at a node over the square root of its weight. It vanishes at $k = 0$, and
        it is assumed to decay from the last node to the cutoff.
        """
        from scipy.special import spherical_jn

        k, cutoff = self.grid.k, self.grid.cutoff
        split = min(0.35, 0.25 * cutoff)
        dense = np.concatenate([np.linspace(0.0, split, 1600, endpoint=False), np.linspace(split, cutoff, 4401)])
        gaps = np.diff(dense, prepend=0.0, append=cutoff)
        trapezoid = 0.5 * (gaps[:-1] + gaps[1:])
        waves = spherical_jn(np.arange(self.l_max + 1)[:, None, None], np.outer(r, dense))
        bessel = waves * (math.sqrt(2.0 / math.pi) * trapezoid * dense)
        nodes = jnp.concatenate([jnp.zeros(1), k, jnp.full(1, cutoff)])
        decay = jnp.exp(-0.5 * (cutoff - k[-1]))
        interpolate = jax.vmap(jax.vmap(pchip_interpolate, (None, None, 1), 1), (None, None, 0))

        def to_radii(amplitudes):
            psi = amplitudes / jnp.sqrt(self.grid.w)[:, None]
            last = decay * psi[:, -1:]
            return bessel @ interpolate(dense, nodes, jnp.concatenate([jnp.zeros_like(last), psi, last], axis=1))

        return to_radii

    def solve_coherent(
        self, *, mode: str = "CS1", init: Array | None = None, max_iter: int = 80, tol: float = 1e-11
    ) -> SolveResult:
        r"""Minimize the energy of a coherent state, the Gross–Pitaevskii theory of the polaron.

        `mode` selects the repulsion (`2306.09075` Table 1): the Born coupling in all terms (`"CS1"`), the bare
        coupling only between bosons outside of the condensate (`"CS2"`), or the bare coupling in all terms (`"CS3"`).
        `value` holds $\phi_k = \langle b_k \rangle$. Without `init` the search starts from the linear response.
        Raises `NotConverged` if the norm of the gradient is above $\max(\mathrm{tol}, 10^{-8}) \max(1, |E|)$ after
        `max_iter` steps.
        """
        if mode not in ("CS1", "CS2", "CS3"):
            raise ValueError(f"mode must be 'CS1', 'CS2' or 'CS3', got {mode!r}.")
        H = self._hamiltonian(mode)
        start = _linear_response(H) if init is None else jnp.asarray(init)
        return self._finished(_solve_coherent(start, H, tol, max_iter), 1e-8)

    def solve_gaussian(
        self,
        *,
        mode: str = "GS",
        init: tuple[Array, Array] | None = None,
        branch: str = "polaron",
        fix_phi_zero: bool = False,
        max_iter: int = 3000,
        tol: float = 1e-7,
    ) -> SolveResult:
        r"""Minimize the energy of a Gaussian state, a displaced and squeezed vacuum.

        `value` holds the displacement $\phi$ and the squeezing $\xi^{(\ell)}$, with $\|\xi\| < 1$.

        Parameters
        ----------
        mode : str, optional
            Repulsion (`2306.09075` Table 1): `"GS"` with the Born coupling in the terms that contain the
            condensate, or `"GSU"` with the bare coupling in all terms.
        init : tuple[Array, Array], optional
            Start $(\phi, \xi)$. The energy has several local minima, and the search stays near its start. Only a
            minimum with a displacement out of phase with the condensate is left, for the one with $-\phi$.
        branch : str, optional
            Start without `init`: the coherent state (`"polaron"`) or a bound state of several bosons (`"cluster"`).
        fix_phi_zero : bool, optional
            Keep $\phi = 0$ and minimize in $\xi$ alone. The vacuum is then a stationary point.
        max_iter : int, optional
            Largest number of L-BFGS steps.
        tol : float, optional
            Tolerance for the largest component of the gradient in scaled coordinates. At $n_0 = 0$ extra bosons at
            $k \to 0$ cost no energy, so $N_\mathrm{ex}$ is not determined and the gradient cannot reach the
            default; $10^{-4}$ is enough for the energy.

        Raises
        ------
        NotConverged
            If the search has not reached the tolerance after `max_iter` steps, or rounding of $E$ has stopped it
            where a component of the gradient in $\phi$ and $\xi$, the `residual`, is above $10^{-7} \max(1, |E|)$.
        """
        if mode not in ("GS", "GSU") or branch not in ("polaron", "cluster"):
            raise ValueError(f"mode must be 'GS' or 'GSU' and branch 'polaron' or 'cluster', got {mode!r}, {branch!r}.")
        H = self._hamiltonian(mode)
        if init is not None:
            phi, xi = init
        elif branch == "cluster":
            profile = jnp.exp(-0.5 * (self.grid.k * self.L_g) ** 2)
            profile = profile / jnp.linalg.norm(profile)
            decay = 0.55 ** jnp.arange(1.0, self.l_max + 2.0)
            phi, xi = 2.5 * profile, decay[:, None, None] * jnp.outer(profile, profile)
        else:
            phi = jnp.zeros_like(H.f) if fix_phi_zero else self.solve_coherent(mode="CS1" if mode == "GS" else "CS3").value
            xi = jnp.zeros_like(H.h)
        displaced = 0.0 if fix_phi_zero else 1.0
        found = _solve_gaussian(phi, xi, H, displaced, tol, max_iter)
        phi, xi = found.value
        if _out_of_phase(phi, xi, H):
            found = _solve_gaussian(-phi, xi, H, displaced, tol, max_iter)
        return self._finished(found, 1e-7)

    def solve_double_excitation(
        self, *, sector: str = "full", init: Array | None = None, max_iter: int = 1000, tol: float = 1e-9
    ) -> SolveResult:
        r"""Lowest superposition of the condensate with up to two excited bosons, by LOBPCG (`geometry.krylov.eigsh`).

        The couplings are those of `"GS"`. `value` is the normalized vector of amplitudes, and `init` the one of a
        nearby model. Raises `NotConverged` if the norm of the residual is above $\mathrm{tol}\,\max(1, |E - E_0|)$ after
        about `max_iter` products with $H$, where $E_0$ is the energy of the condensate alone. Two bosons have
        energies over seven decades. The preconditioner therefore divides by the distance between $E$ and the
        energies of bosons that do not repel each other, and it is updated after 30 products, after 60 more, and so on.

        Without a condensate the number of bosons is conserved, and `sector` must select it: `"single"` for a
        dimer with the impurity, by full diagonalization, or `"pair"` for a trimer.
        """
        if sector not in (("single", "pair") if self.n0 == 0.0 else ("full",)):
            raise ValueError(f"sector must be 'full' for n0 > 0, and 'single' or 'pair' for n0 = 0, got {sector!r}.")
        H = self._hamiltonian("GS")
        k = self.grid.k
        levels, modes = eigh(H.h + jnp.diag(2.0 * H.shift))
        empty = jnp.zeros_like(H.h)
        if sector == "single":
            vector = _vector(0.0, modes[0][:, 0], empty)
            return self._finished(SolveResult(vector, 0.0, 1, True, levels[0, 0], _pair_moments(vector, H)))

        profile = jnp.exp(-0.5 * (k * self.L_g) ** 2)
        pair = empty.at[0].set(jnp.outer(profile, profile))
        pair = pair.at[1:2].set(0.2 * jnp.outer(k * profile, k * profile))
        start = _vector(0.0, jnp.zeros_like(k), pair)
        start = start / jnp.linalg.norm(start)
        if sector == "full":
            single = -H.f / jnp.maximum(k**2 / (2.0 * self.mu_r) + 2.0 * H.shift, 1e-4)
            start = start + _vector(1.0, single / jnp.linalg.norm(single), empty)
        vector = start if init is None else init + 0.01 * start
        if sector == "pair":
            vector = vector.at[: 1 + k.size].set(0.0)

        product = Partial(_pair_product, H)
        energy = vector @ product(vector) / (vector @ vector)
        steps, length, converged = 0, 30, False
        while not converged and steps < max_iter:
            precondition = Partial(_pair_precondition, levels, modes, energy)
            limit = min(length, max_iter - steps)
            # LOBPCG keeps the sector of its start and the symmetry of the pairs. With `ncv=1` it is used for small
            # matrices, too, which are diagonalized in full otherwise.
            found = eigsh(product, vector, tol=tol, max_steps=limit, precondition=precondition, ncv=1)
            energy, vector = found.value
            steps, length, converged = steps + int(found.steps), 2 * length, bool(found.converged)
        vector = jnp.where(vector[0] < 0.0, -vector, vector)
        moments = _pair_moments(vector, H)
        return self._finished(SolveResult(vector, found.residual, steps, converged, H.E0 + energy, moments))


__all__ = ["BeyondBogoliubovBosePolaron", "gaussian_attraction_mug"]
