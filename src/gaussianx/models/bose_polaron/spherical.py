r"""Bose polarons, trimers and clusters with a contact interaction, in spherical waves (`arXiv:2108.03175`).

An impurity of mass $M$ attracts bosons of mass $m$ at its position. In its frame (Lee, Low and Pines) its recoil
couples the bosons, and Bogoliubov excitations $b_k$ with energies $\omega_k$ take the place of a weakly interacting
condensate,

$$
H = \sum_k \Big( \omega_k + \frac{k^2}{2M} \Big) b_k^\dagger b_k + g\, \psi^\dagger(0) \psi(0)
  + \frac{1}{2M} \sum_{kq} \mathbf{k} \cdot \mathbf{q}\; b_k^\dagger b_q^\dagger b_q b_k ,
\qquad
\frac{1}{g} = \frac{\mu_r}{2 \pi a} - \frac{\mu_r \Lambda}{\pi^2} ,
$$

with the density $n_0$ of the condensate, the field
$\psi(0) = \sqrt{n_0} + \sum_k [x_k (b_k + b_k^\dagger) + p_k (b_k - b_k^\dagger)] / 2$ at the impurity, and the
scattering length $a$ and the reduced mass $\mu_r$ of the impurity and a boson. The momenta end at a cutoff $\Lambda$,
which sets the size of the trimers.

- `efimov_trimer_threshold` and `efimov_trimer_energy`: bound states of the impurity and two bosons, exactly.
- `solve_vacuum_cluster` and `vacuum_cluster_critical_a`: Gaussian states of a fixed mean number of bosons in vacuum.
- `SphericalBosePolaron` and `solve_bose_polaron`: Gaussian states in a condensate.

Reference: Christianen, Cirac and Schmidt, *From Efimov physics to the Bose polaron using Gaussian states*,
*Phys. Rev. A* **105**, 053302 (2022), [`arXiv:2108.03175`](https://arxiv.org/abs/2108.03175).

Use `with jax.enable_x64():`, since the energies of the bosons span many decades.
"""

from copy import replace
from dataclasses import dataclass, field
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial

from ... import solvers
from ...gaussian import bosons
from ...quadrature import QuadratureGrid
from ...results import SolveResult
from ._gaussian_states import (
    Coordinates,
    beyond_maximum,
    follow,
    minimize,
    multiplicity,
    numbers,
    recoil_energy,
    recoil_matrices,
    with_number,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalMomentumGrid:
    r"""Momenta $k_i$ and weights $w_i$ up to $\Lambda$ for the modes $b_{i, \ell m} = \sqrt{w_i}\, b_{k_i, \ell m}$."""

    k: Array  # (Nk,)
    w: Array  # (Nk,), summing to the cutoff
    cutoff: float = field(metadata={"static": True})

    @property
    def size(self) -> int:
        return int(self.k.shape[0])

    @classmethod
    def piecewise_gauss_legendre(
        cls,
        breakpoints: tuple[float, ...] = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
        n_per_segment: int = 5,
    ) -> "SphericalMomentumGrid":
        r"""Gauss–Legendre rules between the `breakpoints`, the last of which is $\Lambda$."""
        rule = QuadratureGrid.composite_gauss_legendre(breakpoints, n_per_segment)
        return cls(jnp.asarray(rule.nodes), jnp.asarray(rule.weights), float(breakpoints[-1]))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SphericalBosePolaron:
    r"""Impurity with a contact attraction in a condensate, for spherically symmetric Gaussian states (`2108.03175`).

    Energies are functions of the displacement `phi`, $\langle b_k \rangle$ in the $s$ wave, and of the connected
    correlations `G`, $\langle b_k^\dagger b_q \rangle$, and `F`, $\langle b_k b_q \rangle$, of one magnetic sublevel in
    every partial wave, with shapes `(Nk,)` and `(l_max + 1, Nk, Nk)`. `copy.replace` changes a parameter.
    """

    M_over_m: float
    a: float  # scattering length of the impurity and a boson
    n0: float = 0.0
    a_B: float = 0.0  # scattering length of two bosons
    grid: SphericalMomentumGrid = field(default_factory=SphericalMomentumGrid.piecewise_gauss_legendre)
    l_max: int = field(default=6, metadata={"static": True})
    m: float = 1.0

    @property
    def M(self) -> float:
        """Mass of the impurity."""
        return self.M_over_m * self.m

    @property
    def mu_r(self) -> float:
        """Reduced mass of the impurity and a boson."""
        return self.m / (1.0 + 1.0 / self.M_over_m)

    @property
    def g(self) -> float:
        r"""Bare coupling that gives the scattering length `a` with the cutoff (`2108.03175` Eq. 3)."""
        return 1.0 / (self.mu_r / (2.0 * math.pi * self.a) - self.mu_r * self.grid.cutoff / math.pi**2)

    def _inverse_length(self, g: float) -> float:
        r"""$1/a$ for the bare coupling `g`, the inverse of the property `g`."""
        return 2.0 * math.pi / (self.mu_r * g) + 2.0 * self.grid.cutoff / math.pi

    @property
    def omega_k(self) -> Array:
        r"""Energies $\sqrt{\epsilon_k (\epsilon_k + 8 \pi a_B n_0 / m)}$ of excitations, $\epsilon_k = k^2 / 2m$."""
        free = self.grid.k**2 / (2.0 * self.m)
        return jnp.sqrt(free * (free + 8.0 * math.pi * self.a_B * self.n0 / self.m))

    def _field(self) -> tuple[Array, Array]:
        r"""The amplitudes $x_k$ and $p_k$ in the field $\psi(0)$ at the impurity."""
        k, momentum = self.grid.k, jnp.sqrt(2.0 * self.m * self.omega_k)
        weight = jnp.sqrt(self.grid.w) / (math.sqrt(2.0) * math.pi)
        return weight * k**2 / momentum, weight * momentum

    def density(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Density of the bosons at the impurity, without the quantum depletion of the condensate."""
        x, p = self._field()
        condensed = jnp.sqrt(self.n0) + x @ phi
        return condensed**2 + 0.5 * (x @ (G[0] + F[0]) @ x + p @ (G[0] - F[0]) @ p)

    def _occupations(self, phi: Array, G: Array) -> Array:
        """Number of bosons at every momentum."""
        return phi**2 + jnp.sum(multiplicity(G)[:, 0] * jnp.diagonal(G, axis1=1, axis2=2), axis=0)

    def energy_components(self, phi: Array, G: Array, F: Array) -> dict[str, Array]:
        r"""Energies `"E_kin_bos"` of the excitations, `"E_kin_imp"` of the impurity, `"E_int"` of the attraction."""
        occupied = self._occupations(phi, G)
        recoil = recoil_energy(phi, G, F, recoil_matrices(self.grid.k, self.M, self.l_max))
        return {
            "E_kin_bos": self.omega_k @ occupied,
            "E_kin_imp": self.grid.k**2 @ occupied / (2.0 * self.M) + recoil,
            "E_int": self.g * self.density(phi, G, F),
        }

    def energy(self, phi: Array, G: Array, F: Array) -> Array:
        r"""Energy relative to the condensate without the impurity."""
        return sum(self.energy_components(phi, G, F).values())

    def _kinetic_energy(self, phi: Array, G: Array, F: Array) -> Array:
        parts = self.energy_components(phi, G, F)
        return parts["E_kin_bos"] + parts["E_kin_imp"]

    def _coordinates(self, gap: float = 0.0) -> Coordinates:
        """Coordinates for excitations with an additional energy `gap`."""
        levels = self.omega_k + self.grid.k**2 / (2.0 * self.M) + gap
        recoil = recoil_matrices(self.grid.k, self.M, self.l_max)
        return Coordinates.of(jnp.broadcast_to(levels, (self.l_max + 1, levels.size)), recoil)

    def cluster_radius(self, phi: Array, G: Array) -> Array:
        r"""Size $\sqrt{N / \langle \sum_k k^2 b_k^\dagger b_k \rangle}$ of a cloud (`2108.03175` Eq. 25)."""
        occupied = self._occupations(phi, G)
        return jnp.sqrt(jnp.sum(occupied) / (self.grid.k**2 @ occupied))

    def mean_field(self) -> dict[str, Array]:
        r"""Coherent state of lowest energy (`2108.03175` Eq. 27): `"E"`, `"N_ex"`, `"Z"`, displacement `"phi"`."""
        x, _ = self._field()
        response = x / (self.omega_k + self.grid.k**2 / (2.0 * self.M))
        condensed = jnp.sqrt(self.n0) / (1.0 + self.g * x @ response)  # the field at the impurity
        phi = -self.g * condensed * response
        N = phi @ phi
        return {"E": self.g * jnp.sqrt(self.n0) * condensed, "N_ex": N, "Z": jnp.exp(-N), "phi": phi}

    def stationary_states(
        self, stop: float = 0.0, *, growth: float = 1.12, tol: float = 1e-9, max_steps: int = 3000
    ) -> SolveResult:
        r"""Stationary Gaussian states, stable or not, from a weak attraction to beyond the breakdown of the polaron.

        The states are ordered by the density $B$ of the bosons at the impurity, which starts at $n_0$ and is held fixed
        in every minimization. As long as $1/a$ rises with $B$, they are the polaron. The largest $1/a$ is its
        breakdown, and the curve ends three states after it, or where $1/a$ exceeds `stop`. The parameter `a` is not
        used.

        Returns
        -------
        SolveResult
            Stacked results. `value` holds the states $(\phi, \eta)$, where $G = \sinh^2\eta$ and
            $F = \sinh\eta \cosh\eta$, and `aux` the arrays `"density"`, `"inv_a"`, `"E"`, the number of excitations
            `"N_ex"` and the residue `"Z"`, which `stable_branches` interpolates.

        Parameters
        ----------
        stop : float, optional
            Largest $1/a$ of interest.
        growth : float, optional
            Factor from one $B - n_0$ to the next.
        tol, max_steps : float, int, optional
            Tolerance and largest number of L-BFGS steps for every state.
        """
        return follow(
            Partial(SphericalBosePolaron._kinetic_energy, self),
            Partial(SphericalBosePolaron.density, self),
            self._coordinates(),
            math.pi**2 / (self.mu_r * self.grid.cutoff),
            self._inverse_length,
            lambda inv_a: inv_a[-1] > stop or beyond_maximum(inv_a),
            growth=growth,
            tol=tol,
            max_steps=max_steps,
        )


def solve_bose_polaron(
    M_over_m: float,
    a: float,
    n0: float,
    a_B: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 8,
    m: float = 1.0,
    tol: float = 1e-9,
    max_steps: int = 3000,
) -> SolveResult:
    r"""Polaron at the scattering length `a` $< 0$, the state that a growing attraction makes from the condensate.

    Returns a host `SolveResult` with the state $(\phi, \eta)$ of `SphericalBosePolaron.stationary_states` in `value`,
    the energy in `objective`, and `"N_ex"` and `"Z"` in `aux`. If the polaron breaks down at a weaker attraction,
    `converged` is false, `value` is `None`, and all numbers are NaN.
    """
    grid = grid or SphericalMomentumGrid.piecewise_gauss_legendre()
    model = SphericalBosePolaron(M_over_m, a, n0, a_B, grid, l_max, m)
    curve = model.stationary_states(1.0 / a, tol=tol, max_steps=max_steps).checked()
    inv_a = curve.aux["inv_a"]
    if not inv_a[-1] > 1.0 / a:
        missing = {"N_ex": math.nan, "Z": math.nan}
        return SolveResult(None, math.nan, sum(curve.steps), False, math.nan, missing)
    # Between the last two states, so that the search starts inside the basin of the polaron.
    weight = (1.0 / a - inv_a[-2]) / (inv_a[-1] - inv_a[-2])
    start = jax.tree.map(lambda x: (1.0 - weight) * x[-2] + weight * x[-1], curve.value)
    found = minimize(Partial(SphericalBosePolaron.energy, model), model._coordinates(), *start, tol, max_steps)
    N, Z = numbers(*found.value)
    return replace(found, aux={"N_ex": N, "Z": Z}).to_host()


def _energy(g: Array, T: Array, B: Array) -> Array:
    return T + g * B


def _binding_coupling(unit: Array, T: Array, B: Array) -> Array:
    """Strength of the attraction, in a given unit, for which a state has zero energy."""
    return T / (unit * B)


@jax.jit
def _minimize_cluster(objective, model, eta: Array, N: Array, tol: Array, max_steps: Array) -> SolveResult:
    r"""Minimum of `objective(T, B)`, with $E = T + g B$, over the states of $N$ bosons without displacement."""
    empty = jnp.zeros_like(model.grid.k)
    # Bosons in a cluster are bound, so those of low momentum do not cost less than about this energy.
    coordinates = model._coordinates(gap=1e-2 * model.grid.cutoff**2 / model.mu_r)

    def of_state(_, eta):
        correlations = bosons.pure_squeezing_gf(with_number(eta, N))
        return objective(model._kinetic_energy(empty, *correlations), model.density(empty, *correlations))

    found = coordinates.minimize(of_state, coordinates(empty, eta), tol, max_steps)
    return replace(found, value=with_number(coordinates.state(found.value)[1], N))


def vacuum_cluster_critical_a(
    M_over_m: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    tol: float = 1e-8,
    max_steps: int = 3000,
) -> tuple[float, Array]:
    r"""Scattering length beyond which the impurity binds a cluster of `target_N` bosons, and $\eta$ there.

    A state has the energy $T + g B$, which is negative for $g < -T / B$. So the weakest attraction that binds a cluster
    is the minimum of $T / B$. The scattering length tends to the threshold of the trimer for $N \to 0$, and to
    $a = -\pi M / (2 m \Lambda)$ for $N \to \infty$ (`2108.03175` Eq. 24).
    """
    grid = grid or SphericalMomentumGrid.piecewise_gauss_legendre()
    model = SphericalBosePolaron(M_over_m, math.inf, grid=grid, l_max=l_max, m=m)
    orbital = 1.0 / (grid.k**2 + 0.15 * grid.cutoff**2)
    start = 0.65 ** jnp.arange(l_max + 1.0)[:, None, None] * jnp.outer(orbital, orbital)
    ratio = Partial(_binding_coupling, -model.g)
    found = _minimize_cluster(ratio, model, start / (orbital @ orbital), target_N, tol, max_steps).checked()
    return 1.0 / model._inverse_length(model.g * float(found.objective)), found.value


def solve_vacuum_cluster(
    M_over_m: float,
    a: float,
    target_N: float,
    grid: SphericalMomentumGrid | None = None,
    *,
    l_max: int = 6,
    m: float = 1.0,
    tol: float = 1e-7,
    max_steps: int = 3000,
) -> SolveResult:
    r"""Squeezed vacuum of lowest energy with a mean number of `target_N` bosons (`2108.03175` Figs. 2–4).

    Returns a checked host `SolveResult` with the squeezing $\eta$ in `value` and the energy in `objective`. `aux` holds
    its parts `"E_kin_bos"`, `"E_kin_imp"` and `"E_int"`, and the radius `"R"`. Raises `ValueError` if the attraction
    does not bind the cluster. The search starts from the cluster at `vacuum_cluster_critical_a`, because from a poor
    start the bosons escape to low momenta.
    """
    critical, start = vacuum_cluster_critical_a(M_over_m, target_N, grid, l_max=l_max, m=m, max_steps=max_steps)
    if 1.0 / a < 1.0 / critical:
        raise ValueError(f"The impurity binds {target_N} bosons only beyond a = {critical}, not at a = {a}.")
    grid = grid or SphericalMomentumGrid.piecewise_gauss_legendre()
    model = SphericalBosePolaron(M_over_m, a, grid=grid, l_max=l_max, m=m)
    found = _minimize_cluster(Partial(_energy, model.g), model, start, target_N, tol, max_steps)
    empty, (G, F) = jnp.zeros_like(grid.k), bosons.pure_squeezing_gf(found.value)
    aux = model.energy_components(empty, G, F) | {"R": model.cluster_radius(empty, G)}
    return replace(found, aux=aux).to_host().checked()


def _pair_propagator(k: Array, mu_r: Array, M: Array, E: Array, l_max: int | None) -> Array:
    r"""Component $\ell = 0$ of $(T - E)^{-1}$ for two bosons with momenta $k_i$, $k_j$ and total angular momentum zero.

    The recoil couples only neighboring $\ell$, so the partial waves up to `l_max` give a continued fraction, and all of
    them a logarithm.
    """
    diagonal = (k[:, None] ** 2 + k**2) / (2.0 * mu_r) - E
    recoil = jnp.outer(k, k) / M
    if l_max is None:
        return jnp.arctanh(recoil / diagonal) / recoil
    denominator = diagonal
    for l in range(l_max, 0, -1):
        denominator = diagonal - recoil**2 * l**2 / (4.0 * l**2 - 1.0) / denominator
    return 1.0 / denominator


def _strongest_exchange(E: Array, k: Array, w: Array, mu_r: Array, M: Array, l_max: int | None) -> Array:
    r"""Largest eigenvalue $\lambda(E)$ of the kernel of the three-body problem (`2108.03175` Eq. 11).

    A trimer of energy $E$ solves
    $\chi(k) = -g \int \mathrm{d}^3 q / (2\pi)^3\, \langle (T - E)^{-1} \rangle_{kq}\, [\chi(k) + \chi(q)]$, where
    $\chi(k)$ is the amplitude of one boson with momentum $k$ and the other one at the impurity. So $1/g = -\lambda(E)$.
    """
    u, propagator = jnp.sqrt(w) * k, _pair_propagator(k, mu_r, M, E, l_max)
    kernel = (jnp.diag(propagator @ u**2) + jnp.outer(u, u) * propagator) / (2.0 * math.pi**2)
    return jnp.linalg.eigvalsh(kernel)[-1]


@partial(jax.jit, static_argnames="l_max")
def _trimer(model: SphericalBosePolaron, l_max: int | None) -> tuple[Array, Array]:
    r"""Inverse coupling $1 / g_-$ at the threshold of the trimer, and its energy for the coupling of `model`."""

    def surplus(E):
        return _strongest_exchange(E, model.grid.k, model.grid.w, model.mu_r, model.M, l_max) + 1.0 / model.g

    strength = surplus(0.0)
    lower, upper, _ = solvers.expand_bracket(surplus, -(model.grid.cutoff**2) / model.mu_r, 0.0, direction="left")
    energy = solvers.bracketed(surplus, lower, upper, xtol=1e-14)[0]
    return 1.0 / model.g - strength, jnp.where(strength > 0.0, energy, 0.0)


def _trimer_grid() -> SphericalMomentumGrid:
    """Grid that resolves the logarithmic oscillations of the trimer down to a millionth of the cutoff."""
    return SphericalMomentumGrid.piecewise_gauss_legendre(
        breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=12
    )


def efimov_trimer_threshold(
    M_over_m: float, grid: SphericalMomentumGrid | None = None, *, l_max: int | None = None, m: float = 1.0
) -> float:
    r"""Scattering length $a_- < 0$ beyond which the impurity binds two free bosons (`2108.03175` Table I).

    `l_max` truncates the partial waves of the bosons. By default all of them are included.
    """
    model = SphericalBosePolaron(M_over_m, math.inf, grid=grid or _trimer_grid(), m=m)
    return 1.0 / model._inverse_length(1.0 / float(_trimer(model, l_max)[0]))


def efimov_trimer_energy(
    M_over_m: float, a: float, grid: SphericalMomentumGrid | None = None, *, l_max: int | None = None, m: float = 1.0
) -> float:
    r"""Energy of the lowest trimer of the impurity and two bosons, or zero if there is none."""
    return float(_trimer(SphericalBosePolaron(M_over_m, a, grid=grid or _trimer_grid(), m=m), l_max)[1])


__all__ = [
    "SphericalBosePolaron",
    "SphericalMomentumGrid",
    "efimov_trimer_energy",
    "efimov_trimer_threshold",
    "solve_bose_polaron",
    "solve_vacuum_cluster",
    "vacuum_cluster_critical_a",
]
