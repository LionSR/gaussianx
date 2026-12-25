r"""The Dicke–Ising chain and its non-Gaussian variational ground state (`arXiv:2607.17934`).

$N$ spins on a ring or an open chain couple to one photon mode and to their neighbors:

$$
H = \omega\, a^\dagger a + \varepsilon S^z + \frac{2g}{\sqrt{N}}\, S^x (a + a^\dagger)
  - J \sum_{\langle i,j \rangle} \sigma_i^z \sigma_j^z,
\qquad S^\alpha = \frac{1}{2} \sum_{j=1}^{N} \sigma_j^\alpha.
$$

$J = 0$ is the Dicke model, and $g = 0$ the Ising chain in a longitudinal field, ferromagnetic for
$J > -\varepsilon / 4$ and antiferromagnetic below.

The variational state of Mendonça, Wang and Jachymski is $U_\lambda |\delta, \xi\rangle |\phi\rangle$. Here
$|\phi\rangle$ is any state of the spins, $|\delta, \xi\rangle$ a photon state with $\langle a \rangle = \delta$
and covariance $\Gamma_b = \mathrm{diag}(e^{2\xi}, e^{-2\xi})$, and

$$
U_\lambda = \exp\!\left[-\lambda \sqrt{\kappa}\, (a^\dagger - a) S^x\right], \qquad \kappa = \frac{4 g^2}{N \omega^2},
$$

displaces the photons by an amount that depends on the spins. The average of $U_\lambda^\dagger H U_\lambda$ over the
photon state is a Hamiltonian of the spins alone, `effective_spin_hamiltonian`. `solve_dicke_ising_ngs`
finds its ground state and the best $\lambda$, $\delta$ and $\xi$ in turn. The spin solver is
`exact_dicke_spin_solver` for $J = 0$, `exact_dicke_ising_spin_solver` for short chains, or DMRG with
`tn.dicke_ising.make_dicke_ising_dmrg_spin_solver`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import fock, solvers
from ..lattice import Lattice
from ..minimizers import lbfgs
from ..operator import SpinHamiltonian
from ..operator.coupled import SpinBosonSystem
from ..operator.terms import (
    OperatorSum,
    boson_linear_word,
    boson_quadratic_word,
    local_spin_word,
    product_word,
)
from ..results import SolveResult


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class DickeIsingModel:
    r"""Parameters of $H$ for `n_sites` spins on a ring, or on an open chain with `pbc=False`.

    A ring of two spins has one bond.
    """

    n_sites: int = field(metadata={"static": True})
    g: Array | float = 0.5
    J: Array | float = 0.0
    omega: Array | float = 1.0
    eps: Array | float = 1.0
    pbc: bool = field(default=True, metadata={"static": True})

    def __post_init__(self) -> None:
        if self.n_sites < 1:
            raise ValueError(f"Expected at least one spin, got n_sites={self.n_sites}.")

    @property
    def bonds(self) -> np.ndarray:
        """Neighbors `(i, j)` with `i < j`, shape `(n_bonds, 2)`."""
        return Lattice.rectangular((self.n_sites,), pbc=self.pbc).edges()

    def to_operator_sum(self) -> OperatorSum:
        """Words on the spins and on the photon mode, as those of `operator.SpinBosonSystem`."""
        coupling = jnp.full((1, self.n_sites), self.g / math.sqrt(self.n_sites))
        op = SpinBosonSystem(self.eps, jnp.full((1, 1), self.omega), coupling).to_operator_sum()
        bonds = self.bonds
        if len(bonds):
            sigma_z = np.broadcast_to(np.diag([1.0, -1.0]), (len(bonds), 2, 2, 2))
            op = op + local_spin_word(bonds, sigma_z, jnp.full(len(bonds), -self.J))
        return op


# ---------------------------------------------------------------------------
# Product states of spins and photons
# ---------------------------------------------------------------------------
#
# Without correlations between spins and photons, the photons act on the spins as the transverse field h Σ_i σ_i^x
# with h = 2 g ⟨a⟩ / √N, and the energy per spin is ω h² / (4 g²) + e(h). Here e(h) is the ground-state energy per spin
# of the Ising chain in this field, which does not depend on g. The functions below find the best h.


def dicke_mft_observables(
    g: Array | float, *, omega: float = 1.0, eps: float = 1.0
) -> tuple[Array, Array, Array]:
    r"""Energy, photon number and $m_z = \langle S^z \rangle / N$ of the Dicke model per spin, for $N \to \infty$.

    With $g_c = \sqrt{\omega \varepsilon} / 2$ and $x = \max(|g|, g_c)$ (App. A of `arXiv:2607.17934`),

    $$
    \frac{E}{N} = -\frac{1}{\omega} \left( x^2 + \frac{g_c^4}{x^2} \right), \qquad
    \frac{\langle n \rangle}{N} = \frac{1}{\omega^2} \left( x^2 - \frac{g_c^4}{x^2} \right), \qquad
    m_z = -\frac{g_c^2}{2 x^2}.
    $$

    Eq. (A2) of the paper has the prefactor $1 / (2 \omega^2)$ in the photon number. The one given here follows from
    its Eqs. (11), (12) and (C3) and is plotted in its Fig. 2(b), where $\langle n \rangle / N = 0.542$ at $g = 0.8$.
    """
    gc2 = omega * eps / 4
    x2 = jnp.maximum(jnp.asarray(g, dtype=float) ** 2, gc2)
    ratio = gc2 / x2
    return -x2 * (1 + ratio**2) / omega, x2 * (1 - ratio**2) / omega**2, -ratio / 2


def dicke_ising_fm_critical_g(J: Array | float, *, omega: float = 1.0, eps: float = 1.0) -> Array:
    r"""Coupling above which the ferromagnetic ring has photons, $g_c = \sqrt{\omega (\varepsilon / 4 + J)}$ (Eq. (19)).

    The transition is continuous for $-\varepsilon / 4 < J \le \varepsilon / 2$, where
    $e(h) = e(0) - h^2 / (\varepsilon + 4 J) + O(h^4)$ decides.
    """
    return jnp.sqrt(jnp.maximum(omega * (eps / 4 + jnp.asarray(J, dtype=float)), 0.0))


def dicke_ising_tricritical_point(*, omega: float = 1.0, eps: float = 1.0) -> tuple[float, float]:
    r"""End $(J, g) = (\varepsilon / 2, \sqrt{3 \omega \varepsilon} / 2)$ of the line `dicke_ising_fm_critical_g`.

    The term of order $h^4$ in $e(h)$ is proportional to $3 - 4 (\varepsilon + 4J) / (2 \varepsilon + 4J)$. It vanishes
    at this point, and for larger $J$ the transition is of first order (Sec. IV.B.1).
    """
    return eps / 2, math.sqrt(3 * omega * eps) / 2


def dicke_ising_afm_spinodal_g(J: Array | float, *, omega: float = 1.0, eps: float = 1.0) -> Array:
    r"""Coupling above which the Néel state of the ring is unstable against photons, NaN unless $J < -\varepsilon / 4$.

    To second order in the field, $e(h) = e(0) - \chi h^2 / 2$ with
    $\chi = (4|J| - \varepsilon)^{-1} + (4|J| + \varepsilon)^{-1}$, so that

    $$
    g = \sqrt{\frac{\omega}{2 \chi}} = \sqrt{\omega \left( |J| - \frac{\varepsilon^2}{16 |J|} \right)}.
    $$
    """
    J = jnp.asarray(J, dtype=float)
    return jnp.where(J < -eps / 4, jnp.sqrt(omega * (eps**2 / (16 * J) - J)), jnp.nan)


def gaussian_effective_energy_curve(
    h_x_grid: Array, e_spin_grid: Array, g_values: Array, *, omega: float = 1.0
) -> tuple[Array, Array, Array, Array]:
    r"""Lowest energy per spin $\omega h^2 / (4 g^2) + e(h)$ over a grid of fields $h$, for every coupling $g$.

    One calculation of $e(h)$ thus serves all couplings, and the lowest point of the whole grid is the ground state on
    either side of a first-order transition.

    Parameters
    ----------
    h_x_grid, e_spin_grid : Array
        The fields $h$, among them $h = 0$, and the energies $e(h)$ of the spins.
    g_values : Array
        Couplings $g$.

    Returns
    -------
    index, h_x, energy, n_per_spin : Array
        For every $g$, the best grid point, its field and energy, and the photons per spin
        $\langle n \rangle / N = h^2 / (4 g^2)$.
    """
    h, e_spin, g = (jnp.asarray(x, dtype=float).reshape(-1) for x in (h_x_grid, e_spin_grid, g_values))
    photons = jnp.where(h == 0, 0.0, (h / (2 * g[:, None])) ** 2)  # without coupling, a field costs infinite energy
    energy = omega * photons + e_spin
    best = jnp.argmin(energy, axis=1)
    rows = jnp.arange(g.size)
    return best, h[best], energy[rows, best], photons[rows, best]


# ---------------------------------------------------------------------------
# Variational state: spins dressed by photons
# ---------------------------------------------------------------------------


# `(coefficients, start) -> SolveResult`, see `solve_dicke_ising_ngs`.
SpinSolver = Callable[[dict[str, float], Any], SolveResult]


class DickeIsingNGS(NamedTuple):
    r"""The variational state: $\lambda$, $\xi$, $\langle\phi|S^x|\phi\rangle$ and the spin state $|\phi\rangle$.

    The displacement of the photons is $\delta = -(1 - \lambda)\sqrt{\kappa}\,\langle S^x \rangle$, the best one for the
    other parameters.
    """

    lam: float
    xi: float
    Sx: float
    spin: Any = None


def _energy_scales(model: DickeIsingModel) -> tuple[Array, ...]:
    r"""$\omega$, $\varepsilon$, $J$ and $\kappa = 4g^2/(N\omega^2)$, which alone brings the size into the energy."""
    kappa = 4 * model.g**2 / (model.n_sites * model.omega**2)
    return tuple(jnp.asarray(x, dtype=float) for x in (model.omega, model.eps, model.J, kappa))


def _rotation_averages(lam, xi, kappa) -> tuple[Array, Array]:
    r"""Averages of $\cos\theta$ and $\cos 2\theta$ for the angle $\theta$ by which $U_\lambda$ turns the spins."""
    variance = kappa * lam**2 * jnp.exp(-2 * xi)
    return jnp.exp(-variance / 2), jnp.exp(-2 * variance)


def _effective_hamiltonian(lam, xi, Sx, omega, eps, J, kappa) -> tuple[Array, dict[str, Array]]:
    cos, cos2 = _rotation_averages(lam, xi, kappa)
    displaced = omega * kappa * (1 - lam) ** 2
    constant = omega * jnp.sinh(xi) ** 2 + displaced * Sx**2
    return constant, {
        "Sz": eps * cos,
        "Sx": -2 * displaced * Sx,
        "Sx2": omega * kappa * (lam**2 - 2 * lam),
        "zz": -J * (1 + cos2) / 2,
        "yy": -J * (1 - cos2) / 2,
    }


def effective_spin_hamiltonian(
    model: DickeIsingModel, lam: float, xi: float, Sx: float
) -> tuple[Array, dict[str, Array]]:
    r"""Photon average of $U_\lambda^\dagger H U_\lambda$ as a constant and the coefficients of spin operators.

    The operators are `"Sz"` $= S^z$, `"Sx"` $= S^x$, `"Sx2"` $= (S^x)^2$, and the sums over all bonds
    $\langle i,j \rangle$ of $\sigma_i^z \sigma_j^z$, `"zz"`, and of $\sigma_i^y \sigma_j^y$, `"yy"`. `Sx` is the
    $\langle S^x \rangle$ that sets the displacement $\delta$ of the photons. At the $\langle S^x \rangle$ of the
    spin state itself, the constant plus the average of the operators is the variational energy.
    """
    return _effective_hamiltonian(lam, xi, Sx, *_energy_scales(model))


@partial(jax.jit, static_argnames="dressed")
def _optimize_photons(
    x: Array, moments: dict[str, Array], scales: tuple[Array, ...], dressed: bool
) -> tuple[SolveResult, Array]:
    r"""Minimize the energy over $x = (\lambda, \xi, \langle S^x \rangle)$ for a spin state, and its gradient at `x`.

    The spin state enters through the averages `moments` of the operators. $|\xi| \le 6$, and $\lambda$ and $\xi$ do
    not change unless `dressed`.
    """

    def energy(x: Array) -> Array:
        constant, coefficients = _effective_hamiltonian(*x, *scales)
        return constant + sum(coefficients[name] * moments[name] for name in moments)

    def best_displacement(photons: Array) -> Array:
        return jnp.array([photons[0], jnp.clip(photons[1], -6.0, 6.0), moments["Sx"]])

    gradient = jax.grad(energy)(x)
    if not dressed:
        best = best_displacement(x[:2])
        return SolveResult(best, 0.0, 0, True, energy(best)), gradient.at[:2].set(0.0)
    result = lbfgs(lambda photons: energy(best_displacement(photons)), x[:2], gtol=1e-13, max_steps=200)
    best = best_displacement(result.value)
    return replace(result, value=best, objective=energy(best)), gradient


def _dressed_observables(
    state: DickeIsingNGS, n_sites: int, kappa: float, moments: dict[str, float]
) -> dict[str, float]:
    """Observables of the variational state from the `moments` of its spin state."""
    lam, xi, Sx, _ = state
    cos, cos2 = (float(x) for x in _rotation_averages(lam, xi, kappa))
    observables = {
        "n_photons": math.sinh(xi) ** 2 + kappa * ((1 - lam**2) * Sx**2 + lam**2 * moments["Sx2"]),
        "mz": cos * moments["Sz"] / n_sites,
    }
    if "ms2_z" in moments:
        observables["ms2"] = (1 + cos2) / 2 * moments["ms2_z"] + (1 - cos2) / 2 * moments["ms2_y"]
    return observables


def solve_dicke_ising_ngs(
    model: DickeIsingModel,
    spin_solver: SpinSolver,
    start: DickeIsingNGS | None = None,
    *,
    dressed: bool = True,
    tol: float = 1e-10,
    x_tol: float = 1e-4,
    max_steps: int = 60,
    accelerate: bool = True,
) -> SolveResult:
    r"""Variational ground state, from the best spin state and the best photon parameters in turn.

    Parameters
    ----------
    model : DickeIsingModel
        Hamiltonian.
    spin_solver : Callable
        `spin_solver(coefficients, spin)` returns the ground state of $\sum_k c_k O_k$, with the names of
        `effective_spin_hamiltonian`, as a `SolveResult`. `spin` is a start state, or `None`. `aux` holds the
        averages of the same operators and, if the solver resolves single spins, `"ms2_z"` and `"ms2_y"`, the
        averages of $\frac{1}{N^2} \sum_{ij} (-1)^{i-j} \sigma_i^\alpha \sigma_j^\alpha$.
    start : DickeIsingNGS, optional
        For example the `value` of a solve at a nearby coupling. By default the result of lowest energy from a
        normal start with $\langle S^x \rangle = 0$ and a superradiant one, since a first-order transition
        has a minimum of the energy for each phase.
    dressed : bool, optional
        With `False`, $\lambda = \xi = 0$: a Gaussian photon state without entanglement with the spins.
    tol, x_tol : float, optional
        Converged when a step changes the energy by at most `tol` relative to the larger of 1 and its size, and
        $\lambda$, $\xi$ and $\langle S^x \rangle$ by at most `x_tol`.
    max_steps : int, optional
        Largest number of steps, each with one call of `spin_solver`.
    accelerate : bool, optional
        Predict the parameters of the next step from the last ones, see `solvers.alternate`.

    Returns
    -------
    SolveResult
        `value` is a `DickeIsingNGS` and `objective` the total energy. `aux` holds the photon number
        `"n_photons"`, the magnetization per spin `"mz"` $= \langle S^z \rangle / N$, the staggered one `"ms2"`
        $= \frac{1}{N^2} \sum_{ij} (-1)^{i-j} \langle \sigma_i^z \sigma_j^z \rangle$ (if the spin solver gives it), the
        bond dimension `"max_bond"` of a tensor-network solver, the energies `"history"` of all steps, and
        whether every spin solve and every photon optimization converged, `"spins_converged"` and
        `"photons_converged"`.
    """
    options = dict(tol=tol, x_tol=x_tol, max_steps=max_steps)
    if start is None:
        starts = DickeIsingNGS(0.5, 0.0, 0.0), DickeIsingNGS(0.15, 0.0, 0.45 * model.n_sites)
        options |= dict(dressed=dressed, accelerate=accelerate)
        return solvers.lowest([solve_dicke_ising_ngs(model, spin_solver, s, **options) for s in starts])

    spin_flags, photon_flags = [], []

    def step(x, state):
        _, coefficients = _effective_hamiltonian(*x, *scales)
        solve = spin_solver({name: float(c) for name, c in coefficients.items()}, state[0])
        spin_flags.append(bool(solve.converged))
        moments = {name: jnp.asarray(solve.aux[name], dtype=float) for name in coefficients}
        photons, gradient = _optimize_photons(x, moments, scales, dressed)
        photon_flags.append(bool(photons.converged))
        return photons.value, (solve.value, solve.aux), float(photons.objective), gradient if accelerate else None

    with jax.enable_x64():
        scales = _energy_scales(model)
        x0 = np.array([start.lam, start.xi, start.Sx] if dressed else [0.0, 0.0, start.Sx])
        result = solvers.alternate(step, x0, (start.spin, None), **options)
        x, (spin, moments) = result.value
        state = DickeIsingNGS(*x.tolist(), spin)
        aux = result.aux | _dressed_observables(state, model.n_sites, float(scales[3]), moments)
    aux |= {"spins_converged": all(spin_flags), "photons_converged": all(photon_flags)}
    if "max_bond" in moments:
        aux["max_bond"] = moments["max_bond"]
    return replace(result, value=state, aux=aux)


# ---------------------------------------------------------------------------
# Exact solvers: one spin N/2 for J = 0, N spins 1/2 otherwise
# ---------------------------------------------------------------------------


def _exact_spin_solver(operators: dict[str, fock.FockOperator]) -> SpinSolver:
    """Exact ground state of a sum of the `operators`, and their averages."""

    def solver(coefficients: dict[str, float], spin: Array | None = None) -> SolveResult:
        del spin  # a start of another symmetry could hide the ground state
        with jax.enable_x64():
            H = sum(op * coefficients[name] for name, op in operators.items() if name in coefficients)
            energy, psi = fock.ground_state(H)
            aux = {name: fock.expect(op, psi) for name, op in operators.items()}
            return SolveResult(psi, 0.0, 0, True, energy, aux).to_host()

    return solver


def exact_dicke_spin_solver(n_sites: int) -> SpinSolver:
    r"""Exact spin solver for $J = 0$, on the $N + 1$ states of a collective spin $S = N/2$."""
    with jax.enable_x64():
        space = fock.SpinFock(1, spin=0.5 * n_sites)
        Sx, _, Sz = space.local_spin_ops(dtype=jnp.float64)
        matrices = {"Sz": Sz, "Sx": Sx, "Sx2": Sx @ Sx}
        solve = _exact_spin_solver({name: fock.compile_operator(op, space) for name, op in matrices.items()})

    def solver(coefficients: dict[str, float], spin: Array | None = None) -> SolveResult:
        if coefficients["zz"] or coefficients["yy"]:
            raise ValueError("A collective spin has no neighbors: exact_dicke_spin_solver needs J = 0.")
        result = solve(coefficients, spin)
        return replace(result, aux=result.aux | {"zz": 0.0, "yy": 0.0})

    return solver


def exact_dicke_ising_spin_solver(n_sites: int, *, pbc: bool = True) -> SpinSolver:
    r"""Exact spin solver on all $2^N$ states of a chain of at most 14 spins."""
    if n_sites > 14:
        raise ValueError(f"exact_dicke_ising_spin_solver supports at most 14 spins, got {n_sites}.")
    signs = (-1.0) ** np.arange(n_sites)
    staggered = 2 * np.outer(signs, signs) / n_sites**2

    def pauli_sum(axis: int, *, field: float = 0.0, pairs: Array | float = 0.0) -> fock.FockOperator:
        r"""$f \sum_i \sigma_i^a + \frac{1}{2} \sum_{i \ne j} w_{ij} \sigma_i^a \sigma_j^a$ for the axis $a$."""
        h, J = np.zeros((n_sites, 3)), np.zeros((n_sites, n_sites, 3, 3))
        h[:, axis] = -field
        J[:, :, axis, axis] = -pairs * (1 - np.eye(n_sites))
        return fock.compile_operator(SpinHamiltonian(jnp.asarray(J), jnp.asarray(h)), fock.SpinFock(n_sites))

    x, y, z = range(3)
    with jax.enable_x64():
        neighbors = Lattice.rectangular((n_sites,), pbc=pbc).adjacency_matrix()
        return _exact_spin_solver(
            {
                "Sz": pauli_sum(z, field=0.5),
                "Sx": pauli_sum(x, field=0.5),
                "Sx2": pauli_sum(x, pairs=0.5) + n_sites / 4,
                "zz": pauli_sum(z, pairs=neighbors),
                "yy": pauli_sum(y, pairs=neighbors),
                "ms2_z": pauli_sum(z, pairs=staggered) + 1 / n_sites,
                "ms2_y": pauli_sum(y, pairs=staggered) + 1 / n_sites,
            }
        )


def _solve_in_fock_space(H: OperatorSum, space: fock.ProductSpace, n_sites: int) -> SolveResult:
    """Exact ground state of the spins, the first factor of `space`, and the photon mode."""
    energy, psi = fock.ground_state(fock.compile_operator(H, space))
    probability = (psi**2).reshape(space.factor_dims)
    p_spin, p_photon = probability.sum(axis=1), probability.sum(axis=0)
    sz = space.factors[0].cartan_diag()
    aux = {
        "n_photons": p_photon @ jnp.arange(p_photon.size),
        "mz": p_spin @ sz.sum(axis=1) / n_sites,
        "cutoff_tail": p_photon[-1],
    }
    if sz.shape[1] == n_sites:
        aux["ms2"] = p_spin @ (2 * sz @ (-1.0) ** jnp.arange(n_sites) / n_sites) ** 2
    return SolveResult(psi, 0.0, 0, True, energy, aux).to_host()


def solve_dicke_exact(model: DickeIsingModel, *, n_max: int = 80) -> SolveResult:
    r"""Exact ground state for $J = 0$ and at most `n_max` photons, with a collective spin $S = N/2$.

    `aux` holds `"n_photons"` and `"mz"` as in `solve_dicke_ising_ngs` and the weight `"cutoff_tail"` of the
    states with `n_max` photons.
    """
    if model.J != 0:
        raise ValueError(f"The collective spin is conserved for J = 0 only, got J={model.J}.")
    with jax.enable_x64():
        spin = fock.SpinFock(1, spin=0.5 * model.n_sites)
        Sx, _, Sz = spin.local_spin_ops(dtype=jnp.float64)
        x = boson_linear_word(jnp.array([1.0, 0.0]))
        H = OperatorSum(
            (
                product_word((model.eps * Sz, None), sector=("spin", None)),
                boson_quadratic_word(jnp.full((1, 1), model.omega)),
                product_word((Sx, x), 2 * model.g / math.sqrt(model.n_sites), sector=("spin", "boson")),
            )
        )
        return _solve_in_fock_space(H, fock.ProductSpace((spin, fock.BosonFock(1, n_max + 1))), model.n_sites)


def solve_dicke_ising_fock_exact(model: DickeIsingModel, *, n_max: int = 30) -> SolveResult:
    r"""Exact ground state of at most 10 spins and `n_max` photons.

    `aux` is that of `solve_dicke_exact` with the staggered magnetization `"ms2"`.
    """
    if model.n_sites > 10:
        raise ValueError(f"solve_dicke_ising_fock_exact supports at most 10 spins, got {model.n_sites}.")
    with jax.enable_x64():
        space = fock.ProductSpace((fock.SpinFock(model.n_sites), fock.BosonFock(1, n_max + 1)))
        return _solve_in_fock_space(model.to_operator_sum(), space, model.n_sites)


__all__ = [
    "DickeIsingModel",
    "DickeIsingNGS",
    "dicke_ising_afm_spinodal_g",
    "dicke_ising_fm_critical_g",
    "dicke_ising_tricritical_point",
    "dicke_mft_observables",
    "effective_spin_hamiltonian",
    "exact_dicke_ising_spin_solver",
    "exact_dicke_spin_solver",
    "gaussian_effective_energy_curve",
    "solve_dicke_exact",
    "solve_dicke_ising_fock_exact",
    "solve_dicke_ising_ngs",
]
