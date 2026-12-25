r"""Hubbard–Holstein models: ground states and real-time evolution of electrons dressed by phonons.

With $x = a + a^\dagger$, $p = i(a^\dagger - a)$ and $n_i = n_{i\downarrow} + n_{i\uparrow}$, the Hamiltonian is

$$
H = \sum_{ij\sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma} + \sum_i U_i n_{i\downarrow} n_{i\uparrow}
+ \tfrac{1}{4} \bigl(x^{\mathsf{T}} K x + p^{\mathsf{T}} K p\bigr) - \tfrac{1}{2} \mathrm{tr}\, K + x^{\mathsf{T}} B n .
$$

$K = \omega_0 I$ and $B = g I$ give the Holstein phonons $\omega_0 \sum_i a_i^\dagger a_i + g \sum_i x_i n_i$ with the
dimensionless coupling $\lambda = g^2 / (t \omega_0)$. The variational states are

$$
|\Psi\rangle = \exp\bigl(i (p^{\mathsf{T}} W_x - x^{\mathsf{T}} W_p) n\bigr)
\bigl(|\psi_e\rangle \otimes |\Delta_R, \Gamma_b\rangle\bigr) .
$$

The phonons are in a Gaussian state with means $\Delta_R$ and covariance $\Gamma_b$, and the transformation
`WeylLangFirsov` entangles them with the electrons. The average over the phonons is known in closed form. It leaves
an extended Hubbard model for $|\psi_e\rangle$, which the `MatterBackend` of the caller solves:
`gaussianx.ed.QuSpinEDBackend` with exact diagonalization (NGSED) or `gaussianx.tn.QuimbMPSBackend` with matrix
product states (NGSMPS).

- `solve_ngsed_ground` and `evolve_td_ngsed` treat a periodic lattice with translation-invariant phonon parameters
  ([`arXiv:1910.01792`](https://arxiv.org/abs/1910.01792), [`arXiv:2101.03495`](https://arxiv.org/abs/2101.03495)).
- `solve_ngsmps_realspace_ground` treats any matrices $t$, $K$ and $B$, for example on open chains and cylinders,
  with a matrix $W_x$ of free parameters and $W_p = 0$ ([`arXiv:2607.08176`](https://arxiv.org/abs/2607.08176)).
- `exact_hubbard_holstein_ed` solves electrons and phonons together on two or four sites, as a reference.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import replace
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import dynamics, fock, solvers
from ..gaussian.bosons import real_time_rhs, retract_pure_covariance, squeezed_variances
from ..geometry.tangent import symmetric_function
from ..lattice import PeriodicLattice, bipartition
from ..minimizers import lbfgs
from ..observable import mean_field
from ..observable.pairing import bond_form_factor, dressed_pair_correlations, positive_bonds
from ..operator.terms import (
    OperatorWord,
    bose_fermi_density_word,
    boson_quadratic_word,
    factor_word,
    fermion_quadratic_word,
)
from ..results import SolveResult
from ..transformations.displacement import WeylLangFirsov
from ..vqs.exact_sector import SpinSectorSpace, annihilation_tables
from ..vqs.gaussian import BosonGaussian
from ..vqs.matter_backend import EffectiveHubbardHamiltonian, MatterBackend, MatterMoments, hubbard_couplings


def peierls_test_field(lattice: PeriodicLattice) -> Array:
    r"""Return $A_j = \sqrt{j+2}/7$ for $0 \le j < d$ to test hopping symmetries before a drive."""
    return jnp.sqrt(jnp.arange(2.0, 2.0 + lattice.dim)) / 7.0


def gaussian_peierls_pulse(
    A0: float,
    Omega: float,
    sigma: float,
    *,
    t0: float = 0.0,
    pol: tuple[float, ...] = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
) -> Callable[[Array | float], Array]:
    """Return a JIT-friendly Gaussian-enveloped Peierls vector potential $A(t)$."""
    pol_arr = jnp.asarray(pol, dtype=jnp.float64)
    nrm = jnp.linalg.norm(pol_arr)
    pol_unit = pol_arr / jnp.where(nrm > 0, nrm, 1.0)

    def A_fn(t: Array | float) -> Array:
        dt = jnp.asarray(t, dtype=jnp.float64) - t0
        return (A0 * jnp.exp(-0.5 * (dt / sigma) ** 2) * jnp.cos(Omega * dt)) * pol_unit

    return A_fn


# ---------------------------------------------------------------------------
# Hamiltonian and states
# ---------------------------------------------------------------------------


class _Model(NamedTuple):
    """Couplings of the Hamiltonian for `N` sites and `M` phonon modes."""

    hopping: Array  # (N, N)
    U: Array  # scalar or (N,)
    K: Array  # (M, M)
    B: Array  # (M, N)

    def effective(
        self, weyl: WeylLangFirsov, bosons: BosonGaussian, dW_x: Array | None = None, dW_p: Array | None = None
    ) -> EffectiveHubbardHamiltonian:
        r"""Average of the Hamiltonian over the phonons, in the moving frame if $\dot W_x$ and $\dot W_p$ are given.

        The phases that depend on the densities vanish: either $W_p = 0$, or $W_x$ and $W_p$ are
        translation invariant and even, so that they commute.
        """
        H = EffectiveHubbardHamiltonian.from_weyl(
            weyl, bosons.Delta_R, bosons.Gamma_b, self.hopping, self.K, self.K, self.B, U=self.U, dW_x=dW_x, dW_p=dW_p
        )
        return replace(H, peierls_omega=None)


def _coupling_spectrum(lattice: PeriodicLattice, g: float | Array) -> Array:
    """Couplings $g_q = g_{-q}$ of all momenta, from one number or one value per momentum."""
    return lattice.symmetrize_q(jnp.broadcast_to(jnp.asarray(g, dtype=jnp.float64), (lattice.n_sites,)))


def _periodic_model(
    lattice: PeriodicLattice, U: float, omega: float, g: float | Array, t: float = 1.0, A_vec: Array | None = None
) -> _Model:
    return _Model(
        hopping=lattice.hopping_matrix(t, A_vec=A_vec),
        U=jnp.asarray(U, dtype=jnp.float64),
        K=omega * jnp.eye(lattice.n_sites),
        B=lattice.momentum_to_real_matrix(_coupling_spectrum(lattice, g)),
    )


@dataclass(frozen=True, slots=True, eq=False)
class HubbardHolsteinNGSState:
    r"""State with translation-invariant phonon parameters on a periodic lattice.

    $W_x$ and $W_p$ have the eigenvalues $u_q = u_{-q}$ and $v_q = v_{-q}$ on plane waves. `Gamma_q` of shape
    `(N, 2, 2)` holds the covariances of $(x_q, p_q)$, and `Delta_R0` the mean $(x_0, p_0)$ of every site.
    """

    matter_state: Any
    u_q: Array
    v_q: Array
    Gamma_q: Array
    Delta_R0: Array
    lattice: PeriodicLattice
    n_dn: int
    n_up: int

    @property
    def weyl(self) -> WeylLangFirsov:
        """Transformation in real space."""
        return _real_space(self.lattice, self.u_q, self.v_q, self.Gamma_q, self.Delta_R0)[0]

    @property
    def bosons(self) -> BosonGaussian:
        """Gaussian state of the phonons in real space."""
        return _real_space(self.lattice, self.u_q, self.v_q, self.Gamma_q, self.Delta_R0)[1]


@dataclass(frozen=True, slots=True, eq=False)
class RealSpaceNGSState:
    r"""General real-space non-Gaussian state (`WeylLangFirsov` + `BosonGaussian` + matter state)."""

    matter_state: Any
    weyl: WeylLangFirsov
    bosons: BosonGaussian
    moments: MatterMoments
    energy: float


def _real_space(
    lattice: PeriodicLattice, u_q: Array, v_q: Array, Gamma_q: Array, Delta_R0: Array
) -> tuple[WeylLangFirsov, BosonGaussian]:
    """Transformation and phonon state of the momentum-space parameters."""
    to_real = lattice.momentum_to_real_matrix
    covariance = jnp.block([[to_real(Gamma_q[:, i, j]) for j in range(2)] for i in range(2)])
    return WeylLangFirsov(to_real(u_q), to_real(v_q)), BosonGaussian(jnp.repeat(Delta_R0, lattice.n_sites), covariance)


# ---------------------------------------------------------------------------
# Ground states
# ---------------------------------------------------------------------------


def _phonons(
    form: PeriodicLattice | str, model: _Model, params: tuple[Array, Array], density: Array
) -> tuple[WeylLangFirsov, BosonGaussian]:
    r"""Transformation and phonon state of the variational parameters `params` $= (W_x, y)$.

    `form` is `"diagonal"` or `"full"` for a vector or a symmetric matrix of squeezing parameters $y$. It is the lattice
    if both parameters are given in momentum space, as arrays `(N,)`.

    The mean $\Delta_x = 2 (W_x - K^{-1} B) \langle n \rangle$ minimizes the energy at the given `density`. A constant
    added to a row of $W_x$ does not change the energy at fixed particle number. The rows are shifted to the means of
    $K^{-1} B$, which gives $\Delta_x = 0$ for a uniform density.
    """
    W_x, y = params
    if isinstance(form, PeriodicLattice):
        W_x, G_xx, G_pp = (
            form.momentum_to_real_matrix(form.symmetrize_q(v)) for v in (W_x, *squeezed_variances(y))
        )
        density = jnp.full_like(density, jnp.mean(density))
    elif form == "diagonal":
        G_xx, G_pp = map(jnp.diag, squeezed_variances(y))
    else:
        _, (G_xx, G_pp) = symmetric_function(squeezed_variances, y)
    W_lf = jnp.linalg.solve(model.K, model.B)
    W_x = W_x + jnp.mean(W_lf - W_x, axis=1, keepdims=True)
    Delta_x = 2.0 * (W_x - W_lf) @ density
    bosons = BosonGaussian(jnp.append(Delta_x, jnp.zeros_like(Delta_x)), jax.scipy.linalg.block_diag(G_xx, G_pp))
    return WeylLangFirsov(W_x, jnp.zeros_like(W_x)), bosons


@partial(jax.jit, static_argnames="form")
def _effective(form, model: _Model, params, density: Array) -> EffectiveHubbardHamiltonian:
    return model.effective(*_phonons(form, model, params, density))


@partial(jax.jit, static_argnames="form")
def _optimal_phonons(form, model: _Model, x, moments: MatterMoments):
    """Phonon parameters and density of lowest energy at fixed `moments` of the electrons, and the gradient at `x`."""

    def energy(params, density):
        return _effective(form, model, params, density).expect_from_moments(moments)

    params = lbfgs(energy, x[0], moments.density, gtol=1e-12, max_steps=100).value
    return (params, moments.density), jax.grad(energy, argnums=(0, 1))(*x)


def _free_electron_squeezing(form, model: _Model, backend: MatterBackend, W_x: Array) -> Array:
    r"""Squeezing parameters $y$ with which phonons follow free electrons, as a start for the displacements `W_x`.

    If `form` is a lattice, `W_x` holds $u_q$. The best variance of mode $l$ is
    $\Gamma_{pp} = (1 - \kappa_l / K_{ll})^{-1/2}$ with
    $\kappa_l = 2 \sum_{ij} (W_{li} - W_{lj})^2 \tilde t_{ij} \rho_{ij}$ (`2607.08176`, Eq. 9). Here
    $\tilde t_{ij} \rho_{ij}$ is the energy of free electrons with the bare hopping, shared by the bonds in proportion
    to $|t_{ij}|$. Slow phonons without squeezing suppress the hopping of the first step so strongly that the solve
    can end with electrons that do not move.
    """
    hopping = np.asarray(model.hopping - jnp.diag(jnp.diagonal(model.hopping)))
    levels, sizes = np.linalg.eigvalsh(hopping), np.abs(hopping)
    kinetic = levels[: backend.n_dn].sum() + levels[: backend.n_up].sum()
    bond_energies = kinetic / max(sizes.sum(), np.finfo(float).tiny) * sizes
    laplacian = np.diag(bond_energies.sum(axis=1)) - bond_energies
    if isinstance(form, PeriodicLattice):
        kappa = 4.0 * W_x**2 * form.real_to_momentum_corr(laplacian)
    else:
        kappa = 4.0 * jnp.einsum("li,ij,lj->l", W_x, laplacian, W_x)
    y = -0.5 * jnp.log1p(-kappa / jnp.diagonal(model.K))
    return jnp.diag(y) if form == "full" else y


def _alternate(
    form, model: _Model, backend: MatterBackend, params, density: Array, matter, *,
    tol: float, max_steps: int, accelerate: bool = True,
) -> SolveResult:
    """Alternate between the electrons at fixed phonon parameters and the parameters at fixed moments of the electrons.

    `value` is `(params, matter, moments)` and `objective` the energy of this state. The `density`, which sets the
    displacement of the phonons, counts as one of the parameters.
    """

    def step(x, electrons):
        matter, moments = backend.solve_ground(_effective(form, model, *x), tol=tol, init_state=electrons[0])
        # One state of a degenerate level can have less symmetry than the backend needs in the next step.
        average = jax.tree.map(lambda m: backend.symmetrize(m) if jnp.ndim(m) else m, moments)
        x, gradient = _optimal_phonons(form, model, x, average)
        return x, (matter, moments), float(moments.energy), gradient if accelerate else None

    result = solvers.alternate(step, (params, density), (matter, None), tol=tol, max_steps=max_steps)
    (params, _), (matter, moments) = result.value
    energy = float(_effective(form, model, params, moments.density).expect_from_moments(moments))
    return replace(result, value=(params, matter, moments), objective=energy)


def solve_ngsed_ground(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    U: float,
    omega: float,
    g: float | Array,
    *,
    backend: MatterBackend,
    t: float = 1.0,
    A_vec: Array | None = None,
    max_iter: int = 200,
    tol: float = 1e-11,
    init_state: HubbardHolsteinNGSState | None = None,
    init_lam_frac: float | Array | None = None,
    accelerate: bool = True,
) -> SolveResult:
    r"""Ground state with translation-invariant phonon parameters (`1910.01792`, Eqs. 11–22).

    `g` is the Holstein coupling or an array `(N,)` of couplings $g_q = g_{-q}$ in the order of `lattice.q_grid`.
    The electrons and the phonon parameters are optimized in turn. The parameters start from `init_state`, whose
    `matter_state` may be `None`, or from the Lang–Firsov values $g_q / \omega_0$ times `init_lam_frac`, one number or
    one for each momentum, and phonons without squeezing. With neither, the solve returns the lowest energy of four
    starts: twice from 0.95 times the Lang–Firsov values, from 0.05 times them but 0.95 at $(\pi, \pi)$, and from 0.95
    times them but 0.05 at $(\pi, \pi)$. In all but the first, the phonons are squeezed as if they followed free
    electrons, which matters for slow phonons ($\omega_0 \lesssim t$). At strong coupling the energy has many local
    minima, and these starts can miss the lowest one. Use `solvers.lowest_start` to compare more.

    The four starts also vary by up to 10 percent from momentum to momentum; the last two are lowered where the first
    two are raised. A solve that starts with the symmetry of the lattice keeps it, but on doped lattices the lowest
    solution often has less symmetry. The solution always keeps the symmetries on which `backend` relies.

    Returns the `SolveResult` of `solvers.alternate` with a `HubbardHolsteinNGSState` as `value` and its energy as
    `objective`; `aux["history"]` holds the energy of every step. The iteration of the paper is `accelerate=False`.
    """
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    model = _periodic_model(lattice, U, omega, g, t, A_vec)
    lang_firsov = _coupling_spectrum(lattice, g) / omega
    filling = jnp.full(N, (n_dn + n_up) / N)

    def run(u_q, y, matter=None) -> SolveResult:
        params = u_q.at[q0].set(lang_firsov[q0]), y
        result = _alternate(
            lattice, model, backend, params, filling, matter, tol=tol, max_steps=max_iter, accelerate=accelerate
        )
        (u_q, y), matter, _ = result.value
        variances = jnp.stack(squeezed_variances(lattice.symmetrize_q(y)), axis=-1)
        state = HubbardHolsteinNGSState(
            matter_state=matter,
            u_q=lattice.symmetrize_q(u_q),
            v_q=jnp.zeros(N),
            Gamma_q=variances[:, :, None] * jnp.eye(2),
            Delta_R0=jnp.zeros(2),
            lattice=lattice,
            n_dn=n_dn,
            n_up=n_up,
        )
        return replace(result, value=state)

    if init_state is not None:
        return run(init_state.u_q, jnp.log(init_state.Gamma_q[:, 1, 1]), init_state.matter_state)
    if init_lam_frac is None and not jnp.any(lang_firsov):  # all starts agree
        init_lam_frac = 0.0
    if init_lam_frac is not None:
        return run(init_lam_frac * lang_firsov, jnp.zeros(N))
    uneven = backend.symmetrize(lattice.momentum_to_real_matrix(lattice.symmetrize_q(solvers.uneven(N))))
    uneven = lattice.real_to_momentum_corr(uneven)
    opposite = 2.0 - uneven  # one pattern can lead every start to the same one of two symmetric solutions
    at_pi = jnp.arange(N) == (-1 if lattice.q_idx_pi is None else lattice.q_idx_pi)
    fractions = {
        "strong": 0.95 * uneven,
        "staggered": jnp.where(at_pi, 0.95, 0.05) * opposite,
        "not staggered": jnp.where(at_pi, 0.05, 0.95) * opposite,
    }
    starts = {"strong, not squeezed": (fractions["strong"] * lang_firsov, jnp.zeros(N))}
    for name, fraction in fractions.items():
        u_q = fraction * lang_firsov
        starts[name] = u_q, _free_electron_squeezing(lattice, model, backend, u_q)
    return solvers.lowest_start({name: partial(run, *start) for name, start in starts.items()})


def _as_matrix(values: float | Array, size: int) -> Array:
    """The matrix itself, or a diagonal matrix from one number or a vector."""
    values = jnp.asarray(values, dtype=jnp.float64)
    return values if values.ndim == 2 else jnp.diag(jnp.broadcast_to(values, (size,)))


def _phonon_couplings(n_sites: int, g_eph: float | Array, omega_0: float | Array) -> tuple[Array, Array]:
    """Matrices `K` of shape `(M, M)` and `B` of shape `(M, N)`."""
    B = _as_matrix(g_eph, n_sites)
    K = _as_matrix(omega_0, B.shape[0])
    return 0.5 * (K + K.T), B


def ngsmps_realspace_seeds(
    t_bare: Array, g_eph: float | Array, omega_0: float | Array, filling: float
) -> dict[str, dict[str, Any]]:
    r"""The starts that `solve_ngsmps_realspace_ground` compares by default, as keyword arguments of that function.

    They scale the Lang–Firsov matrix $K^{-1} B$ and lead to different kinds of solutions:

    - `"strong"`: 0.95 times the matrix, for electrons that hardly move.
    - `"strong, not squeezed"`: 0.75 times the matrix and phonons without squeezing, for slow phonons that localize
      the electrons.
    - `"one side"`: 0.75 times the matrix, for electrons that gather in one part of the lattice. The density falls
      from the first site to the last around `filling`, the number of electrons per site.
    - `"cdw"`: 0.25 times the matrix, for charge order. The density alternates around `filling` between the two
      sublattices of the hopping graph, or from site to site if the graph is not bipartite.

    An empty or full lattice has only the first two starts, and a hopping matrix without bonds has no `"cdw"`. Pass one
    of them to the solver to follow a single branch.

    $W_x$ also varies by up to 10 percent from site to site. A solve that starts with equal sites keeps them equal
    unless rounding errors grow, but at strong coupling the lowest solution often has fewer symmetries than the
    lattice.
    """
    N = len(t_bare)
    uneven, lang_firsov = solvers.uneven(N), jnp.linalg.solve(*_phonon_couplings(N, g_eph, omega_0))
    starts = {
        "strong": {"init_W_x": 0.95 * uneven * lang_firsov},
        "strong, not squeezed": {"init_W_x": 0.75 * (2.0 - uneven) * lang_firsov, "init_squeezed": False},
    }
    signs = bipartition(N, *np.nonzero(np.triu(np.abs(np.asarray(t_bare)) > 1e-12, 1)))
    if signs is None:
        signs = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)
    amplitude = min(0.45 * filling, 0.45 * (2.0 - filling), 0.35)
    for name, scale, pattern in (("one side", 0.75, np.linspace(1.0, -1.0, N)), ("cdw", 0.25, signs)):
        pattern = pattern - np.mean(pattern)
        if amplitude > 1e-6 and np.any(pattern):
            density = jnp.asarray(filling + amplitude * pattern)
            starts[name] = {"init_W_x": scale * uneven * lang_firsov, "init_density": density}
    return starts


def solve_ngsmps_realspace_ground(
    t_bare: Array,
    U: float | Array,
    g_eph: float | Array,
    omega_0: float | Array,
    backend: MatterBackend,
    *,
    max_iter: int = 200,
    tol: float = 1e-9,
    squeezing: str = "diagonal",
    init_W_x: Array | None = None,
    init_matter: Any = None,
    init_density: Array | None = None,
    init_squeezed: bool = True,
) -> SolveResult:
    r"""Ground state for any hopping matrix `t_bare`, such as an open chain or a cylinder (`arXiv:2607.08176`).

    `g_eph` and `omega_0` are the matrices $B$ and $K$. A vector stands for a diagonal matrix, and a number for a
    multiple of the identity. All entries of $W_x$ are free, and `squeezing` allows each mode its own squeezing
    (`"diagonal"`) or any real covariance (`"full"`).

    The electrons and these parameters are optimized in turn. They start from `init_W_x`, from the electronic state
    `init_matter`, from `init_density` (uniform by default), and from phonons that are squeezed as if they followed
    free electrons, unless `init_squeezed` is false. Without `init_W_x`, the solve returns the lowest energy of the
    starts of `ngsmps_realspace_seeds`, some of which set `init_density` or `init_squeezed` themselves. At strong
    coupling other starts can end lower.

    Returns the `SolveResult` of `solvers.alternate` with a `RealSpaceNGSState` as `value` and its energy as
    `objective`; `aux["history"]` holds the energy of every step, and `aux["failed_starts"]` names the starts whose
    electronic problem did not converge.
    """
    if squeezing not in ("diagonal", "full"):
        raise ValueError(f"Unknown squeezing {squeezing!r}; expected 'diagonal' or 'full'.")
    N = len(t_bare)
    if N != backend.n_sites:
        raise ValueError(f"t_bare has {N} sites, but backend has {backend.n_sites}.")
    K, B = _phonon_couplings(N, g_eph, omega_0)
    model = _Model(jnp.asarray(t_bare), jnp.asarray(U, dtype=jnp.float64), K, B)
    filling = (backend.n_dn + backend.n_up) / N

    def run(init_W_x, init_density=init_density, init_squeezed=init_squeezed) -> SolveResult:
        density = jnp.broadcast_to(filling if init_density is None else init_density, (N,))
        y = _free_electron_squeezing(squeezing, model, backend, init_W_x)
        params = init_W_x, y if init_squeezed else jnp.zeros_like(y)
        result = _alternate(squeezing, model, backend, params, density, init_matter, tol=tol, max_steps=max_iter)
        params, matter, moments = result.value
        weyl, bosons = _phonons(squeezing, model, params, moments.density)
        return replace(result, value=RealSpaceNGSState(matter, weyl, bosons, moments, result.objective))

    if init_W_x is not None:
        starts = {"given": {"init_W_x": init_W_x}}
    elif jnp.any(B):
        starts = ngsmps_realspace_seeds(t_bare, B, K, filling)
    else:
        starts = {"no coupling": {"init_W_x": jnp.zeros_like(B)}}
    return solvers.lowest_start({name: partial(run, **start) for name, start in starts.items()})


def ngsed_excitation_gap(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float,
    omega: float,
    g: float | Array,
    t: float = 1.0,
    A_vec: Array | None = None,
) -> float:
    r"""First electronic excitation energy $E_1 - E_0$ at the phonon parameters of the ground state `state`.

    `backend` must provide `lowest_levels`, as `gaussianx.ed.QuSpinEDBackend` does, and covers
    the excitations inside its sectors. The gap of a degenerate ground state is zero. Raises
    `RuntimeError` if a level does not converge, or if the lowest one lies below `state`.
    """
    H = _periodic_model(lattice, U, omega, g, t, A_vec).effective(state.weyl, state.bosons)
    e0, e1 = backend.lowest_levels(H)
    excess = float(backend.expect_operator(state.matter_state, H)) - e0
    if excess > 1e-8 * max(1.0, abs(e0)):  # levels closer than 1e-9 of the energy count as degenerate in `backend`
        raise RuntimeError(f"`state` is not the ground state: its energy is {excess:.3e} above the lowest level.")
    return max(0.0, e1 - e0)


def adiabatic_mft_solve(
    lam: float,
    eps_k: np.ndarray,
    beta: float = 100.0,
) -> tuple[float, float, float]:
    r"""Solve the exact adiabatic ($\omega_0 \to 0$) CDW mean-field equations (`1910.01792`, App. B).

    Solves Eq. (B7) via `gaussianx.observable.mean_field.thermal_gap` and returns
    `(delta, N_pi, e_site)` corresponding to the staggered CDW gap $\Delta$,
    the $(\pi, \pi)$ charge structure factor $N(\pi, \pi)$ (Eq. B8), and the
    energy per site $E / N$ (Eq. B4).
    """
    eps = np.asarray(eps_k, dtype=np.float64)
    n_sites = len(eps)
    delta = float(mean_field.thermal_gap(eps, 2.0 * float(lam), float(beta))) if lam > 1e-8 else 0.0

    E = np.hypot(eps, delta)
    rho_Q = -float(np.mean((delta / np.maximum(E, 1e-14)) * np.tanh(0.5 * beta * E)))
    x = np.clip(0.5 * beta * E, 0.0, 300.0)
    sech2 = 1.0 / (np.cosh(x) ** 2)
    ratio = (delta**2 * 0.5 * sech2 + (eps**2) * (1.0 - 0.5 * sech2)) / np.maximum(E**2, 1e-24)
    ratio = np.where(E < 1e-12, 0.5, ratio)
    N_pi = n_sites * (rho_Q**2) + float(np.mean(ratio))
    e_elec = -float(np.mean(E * np.tanh(0.5 * beta * E)))
    e_ph_stag = (delta**2) / (4.0 * lam) if lam > 1e-12 else 0.0
    e_site = e_elec - float(lam) + e_ph_stag
    return delta, N_pi, e_site


# ---------------------------------------------------------------------------
# Real-time evolution (2101.03495, Appendix A)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames="lattice")
def _phonon_rates(lattice: PeriodicLattice, model: _Model, phonons, moments: MatterMoments, dC: Array):
    r"""Rates of `phonons` $= (u_q, v_q, \Gamma_q, \Delta_R)$, and the Hamiltonian of the electrons in the moving frame.

    `dC` is the derivative of $\langle n_i n_j \rangle$, with the structure factor $\dot N_q$. The hopping acts on the
    phonons like the quadratic Hamiltonian $\frac{1}{4} \alpha_q w_q w_q^{\mathsf{T}}$ with $w_q = (v_q, -u_q)$, where
    $\alpha_q = 4 (E_q - E_0)$ follows from the Fourier transform $E_q$ of the kinetic energies of the bonds. Then

    $$
    \partial_t (u_q, v_q) = \omega_0 w_q + (0, g_q)
    + \frac{\frac{1}{2} \alpha_q \Gamma_q w_q - \dot N_q (u_q, v_q)}{2 N_q}, \qquad q \ne 0 .
    $$
    """
    u_q, v_q, Gamma_q, Delta_R = phonons
    q0, omega = lattice.q_idx_zero, model.K[0, 0]
    weyl, bosons = _real_space(lattice, *phonons)

    def spectrum(C):
        return lattice.symmetrize_q(lattice.real_to_momentum_corr(C))

    g_q, N_q, dN_q = spectrum(model.B), spectrum(moments.density_density), spectrum(dC)
    E_q = spectrum(model.effective(weyl, bosons).bond_energies(moments))
    alpha_q = 4.0 * (E_q - E_q[q0])

    w_q = jnp.stack([v_q, -u_q], axis=-1)
    stiffness = omega * jnp.eye(2) + alpha_q[:, None, None] * w_q[:, :, None] * w_q[:, None, :]
    force = 0.5 * alpha_q[:, None] * jnp.einsum("qij,qj->qi", Gamma_q, w_q) - dN_q[:, None] * jnp.stack([u_q, v_q], -1)
    rates = omega * w_q + force / (2.0 * jnp.maximum(N_q, 1e-12)[:, None])
    rates = rates.at[:, 1].add(g_q)
    moving = (jnp.arange(lattice.n_sites) != q0) & (N_q > 1e-12)
    du_q, dv_q = jnp.where(moving[:, None], rates, 0.0).T

    n_bar = jnp.mean(moments.density)
    x, p = Delta_R - 2.0 * n_bar * jnp.stack([u_q[q0], v_q[q0]])
    dDelta_R = jnp.stack([omega * p, -omega * x - 2.0 * n_bar * g_q[q0]])

    to_real = lattice.momentum_to_real_matrix
    H = model.effective(weyl, bosons, to_real(du_q), to_real(dv_q))
    return (du_q, dv_q, real_time_rhs(Gamma_q, stiffness), dDelta_R), H


def _coupled_step(rhs, propagate, matter, phonons, time: float, dt: float):
    r"""Fourth-order step with commutator-free exponentials for the electrons and Gauss–Legendre stages for the phonons.

    `rhs(matter, phonons, time)` returns the rates of the phonons and the Hamiltonian of the electrons, and
    `propagate(matter, H, dt)` applies $\exp(-i H \mathrm{d}t)$.
    """
    gl4 = dynamics.GL4_COEFFS
    t1, t2 = time + gl4.c1 * dt, time + gl4.c2 * dt

    def propagate_pair(matter, w1, H1, w2, H2, dt):
        return propagate(matter, jax.tree.map(lambda a, b: w1 * a + w2 * b, H1, H2), dt)

    def stage(w1, first, w2, second):
        (rates1, H1), (rates2, H2) = first, second
        moved = jax.tree.map(lambda y, a, b: y + dt * (w1 * a + w2 * b), phonons, rates1, rates2)
        return propagate_pair(matter, w1, H1, w2, H2, dt), moved

    start = rhs(matter, phonons, time)
    stage1, stage2 = stage(gl4.c1, start, 0.0, start), stage(gl4.c2, start, 0.0, start)
    for _ in range(2):
        first, second = rhs(*stage1, t1), rhs(*stage2, t2)
        stage1, stage2 = stage(gl4.a11, first, gl4.a12, second), stage(gl4.a21, first, gl4.a22, second)
    (rates1, H1), (rates2, H2) = rhs(*stage1, t1), rhs(*stage2, t2)
    phonons = jax.tree.map(lambda y, a, b: y + 0.5 * dt * (a + b), phonons, rates1, rates2)
    return dynamics.cf4_step(matter, H1, H2, dt, propagate_pair), phonons


def evolve_td_ngsed(
    lattice: PeriodicLattice,
    state0: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float,
    omega: float,
    g: float | Array,
    A_fn: Callable[[Array | float], Array] | None = None,
    t: float = 1.0,
    t0: float = 0.0,
    dt: float = 0.02,
    n_steps: int = 200,
    observe: Callable[[Array, HubbardHolsteinNGSState], object] | None = None,
    stride: int = 1,
    gl4_iters: int = 6,
) -> tuple[HubbardHolsteinNGSState, Array, Any]:
    r"""Evolve a state in the vector potential `A_fn(t)` with fourth-order time steps `dt` (`2101.03495`).

    Returns the final state, the times `t0` and after every `stride` steps, and the stacked values of
    `observe(time, state)` at these times.

    With a backend that provides `sector_matrices`, such as `gaussianx.ed.QuSpinEDBackend`, the whole evolution is
    compiled and `observe` is traced. The stages of each Gauss–Legendre step are then evaluated `gl4_iters` times. For
    a drive, choose the initial sector with `gaussianx.ed.plan` at `A_vec=peierls_test_field(lattice)`, so that it
    remains valid throughout the pulse. Any other `MatterBackend` is stepped from Python with
    `backend.step_real_time`.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    phonons0 = state0.u_q, state0.v_q, state0.Gamma_q, state0.Delta_R0
    times = t0 + dt * stride * jnp.arange(n_steps // stride + 1, dtype=jnp.float64)

    def model_at(time):
        return _periodic_model(lattice, U, omega, g, t, None if A_fn is None else A_fn(time))

    def retract(phonons):
        u_q, v_q, Gamma_q, Delta_R = phonons
        even = lattice.symmetrize_q
        return even(u_q), even(v_q), retract_pure_covariance(even(Gamma_q), min_eig=1e-7), Delta_R

    def pack(matter, phonons):
        return HubbardHolsteinNGSState(matter, *phonons, lattice, state0.n_dn, state0.n_up)

    if not hasattr(backend, "sector_matrices"):

        def matter_rhs(matter, phonons, time):
            state, moments = matter
            model = model_at(time)
            dC = backend.density_density_time_derivative(state, model.effective(*_real_space(lattice, *phonons)))
            return _phonon_rates(lattice, model, phonons, moments, dC)

        def propagate(matter, H, dt):
            return backend.step_real_time(matter[0], H, dt)

        matter, phonons = (state0.matter_state, backend.moments(state0.matter_state)), phonons0
        samples = [] if observe is None else [observe(times[0], state0)]
        for k in range(1, n_steps + 1):
            matter, phonons = _coupled_step(matter_rhs, propagate, matter, phonons, t0 + (k - 1) * dt, dt)
            phonons = retract(phonons)
            if observe is not None and k % stride == 0:
                samples.append(observe(times[k // stride], pack(matter[0], phonons)))
        trajectory = jax.tree.map(lambda *xs: jnp.stack(xs), *samples) if samples else None
        return pack(matter[0], phonons), times, trajectory

    test_field = None if A_fn is None else peierls_test_field(lattice)
    hopping = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(t, A_vec=test_field))
    matrices = backend.sector_matrices(state0.matter_state, hopping)

    def rhs(carry, time):
        psi, phonons = carry
        model = model_at(time)
        hops, _ = matrices.coefficients(hubbard_couplings(model.effective(*_real_space(lattice, *phonons))))
        T_psi = matrices.hops.apply(hops, psi)
        dC = matrices.density_density_time_derivative(psi, T_psi)
        rates, H = _phonon_rates(lattice, model, phonons, matrices.moments(psi), dC)
        _, diagonal = matrices.coefficients(hubbard_couplings(H))  # the hopping is the same in the moving frame
        H_psi = T_psi + diagonal * psi
        energy = jnp.real(jnp.vdot(psi, H_psi)) / jnp.real(jnp.vdot(psi, psi))
        return -1j * (H_psi - energy * psi), rates

    def step(timed, k):
        psi, phonons = dynamics.gl4_step_t(rhs, timed[0], t0 + k * dt, dt, fixed_iters=max(gl4_iters - 1, 0))
        return (psi / jnp.linalg.norm(psi), retract(phonons)), t0 + (k + 1) * dt

    def pack_carry(carry):
        psi, phonons = carry
        return pack(replace(state0.matter_state, psi=psi, energies=(), degenerate=False), phonons)

    def sample(timed):
        return None if observe is None else observe(timed[1], pack_carry(timed[0]))

    @jax.jit
    def run(start):
        steps, tail = dynamics.strided(n_steps, stride)
        (carry, _), samples = dynamics.record_steps(step, start, steps, sample, tail=tail)
        return carry, samples

    psi0 = jnp.asarray(state0.matter_state.psi, dtype=jnp.complex128)
    carry, trajectory = run(((psi0, phonons0), times[0]))
    return pack_carry(carry), times, trajectory


# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------


def phonon_number(weyl: WeylLangFirsov, bosons: BosonGaussian, moments: MatterMoments) -> Array:
    r"""Number of phonons $\sum_l \langle a_l^\dagger a_l \rangle$, from the energy of modes of unit frequency."""
    M, N = weyl.W_x.shape
    oscillators = _Model(jnp.zeros((N, N)), jnp.zeros(()), jnp.eye(M), jnp.zeros((M, N)))
    return oscillators.effective(weyl, bosons).expect_from_moments(moments)


def ngsed_observables(
    lattice: PeriodicLattice,
    state: HubbardHolsteinNGSState,
    *,
    backend: MatterBackend,
    U: float = 0.0,
    omega: float = 1.0,
    g: float | Array = 0.0,
    t: float = 1.0,
    A_vec: Array | None = None,
) -> dict[str, Array]:
    r"""Energy, structure factors and pair correlations (`1910.01792`, Eqs. 24–26; `2101.03495`, Eqs. A26–A28).

    Arrays follow `lattice.q_grid`, and the structure factor of $O$ is
    $\frac{1}{N} \sum_{ij} e^{iq(r_i - r_j)} \langle O_i^\dagger O_j \rangle$. The dictionary holds

    - `E`, `E_per_site`, `E_kin`: total energy, energy per site and total kinetic energy;
    - `N_q`, `S_q`: structure factors of $n_{i\downarrow} + n_{i\uparrow}$ and $n_{i\downarrow} - n_{i\uparrow}$, with
      the values `N_pi`, `S_pi` at $(\pi, \pi)$, or zero on lattices without this momentum;
    - `n_d`, `m_z2`, `n_ph`: averages over the sites of $n_{i\downarrow} n_{i\uparrow}$,
      $(n_{i\downarrow} - n_{i\uparrow})^2$ and the number of phonons;
    - `P_s_q`: structure factor of on-site pairs $c_{i\downarrow} c_{i\uparrow}$, with the value `P_s` at $q = 0$;
    - `P_d_k`: structure factor of the $d$-wave pairs of `observable.pairing.bond_form_factor` in two dimensions, with
      the value `P_d` at $q = 0$, the same value `P_d_bare` without the dressing by phonons, and the correlation length
      `xi_d` (all zero in other dimensions);
    - `P_sstar`: the value at $q = 0$ for extended $s$-wave pairs, also zero in other dimensions;
    - `U_eff_q`: $U$ plus the interaction mediated by the phonons.
    """
    N, q0 = lattice.n_sites, lattice.q_idx_zero
    weyl, bosons = _real_space(lattice, state.u_q, state.v_q, state.Gamma_q, state.Delta_R0)
    H = _periodic_model(lattice, U, omega, g, t, A_vec).effective(weyl, bosons)
    moments = backend.moments(state.matter_state)
    bonds = positive_bonds(lattice)
    bare = backend.pair_correlations(state.matter_state, bonds=bonds)
    dressed = dressed_pair_correlations(weyl, bosons, bare, bonds=bonds)

    spectrum = lattice.real_to_momentum_corr
    energy = H.expect_from_moments(moments)
    N_q, S_q, P_s_q = spectrum(moments.density_density), spectrum(moments.spin_spin), spectrum(dressed.P_s_ij)
    if lattice.dim == 2:
        d, s = bond_form_factor(lattice), bond_form_factor(lattice, "extended_s")
        P_d_k, bare_k, P_sstar_k = (
            spectrum(form @ pairs.P_bond @ form.T) for form, pairs in ((d, dressed), (d, bare), (s, dressed))
        )
        xi_d = lattice.correlation_length(P_d_k, q0)
    else:
        P_d_k = bare_k = P_sstar_k = jnp.zeros(N)
        xi_d = jnp.zeros(())

    def at_pi(values):
        return jnp.zeros(()) if lattice.q_idx_pi is None else values[lattice.q_idx_pi]

    return {
        "E": energy,
        "E_per_site": energy / N,
        "E_kin": jnp.sum(H.bond_energies(moments)),
        "N_q": N_q,
        "N_pi": at_pi(N_q),
        "S_q": S_q,
        "S_pi": at_pi(S_q),
        "n_d": moments.double_occ,
        "m_z2": jnp.mean(jnp.diag(moments.spin_spin)),
        "n_ph": phonon_number(weyl, bosons, moments) / N,
        "P_s_q": P_s_q,
        "P_s": P_s_q[q0],
        "P_d_k": P_d_k,
        "P_d": P_d_k[q0],
        "P_d_bare": bare_k[q0],
        "xi_d": xi_d,
        "P_sstar": P_sstar_k[q0],
        "U_eff_q": U + spectrum(H.V_nn),
    }


# ---------------------------------------------------------------------------
# Exact diagonalization of electrons and phonons on small clusters
# ---------------------------------------------------------------------------


def exact_hubbard_holstein_ed(
    lattice: PeriodicLattice,
    n_up: int,
    n_dn: int,
    *,
    U: float,
    omega: float,
    g: float | Array,
    t: float = 1.0,
    n_ph_max: int = 8,
    A_fn: Callable[[float], Array] | None = None,
    dt: float = 0.02,
    n_steps: int = 0,
    stride: int = 1,
) -> dict[str, object]:
    r"""Exact ground state and evolution of electrons and phonons on two sites or a $2 \times 2$ lattice.

    Every momentum of the lattice must equal $-q$, so that the phonon modes are real. The mode $q = 0$ couples only to
    the particle number and is solved in closed form. The other modes hold at most `n_ph_max` phonons together.

    Returns the ground-state energy (`E`, `E_per_site`) and `N_pi`, `S_pi`, `n_d`, `m_z2`, `n_ph`, `P_s`, `P_d` as
    defined in `ngsed_observables`. With `n_steps > 0`, the ground state then evolves in the vector potential `A_fn`
    from $t = 0$, and `traj` holds these observables except the energy at the `times` 0 and after every `stride` steps.
    """
    N, N_e = lattice.n_sites, n_dn + n_up
    modes = np.delete(np.arange(N), lattice.q_idx_zero)
    if np.any(lattice.q_neg_idx[modes] != modes):
        raise ValueError("exact_hubbard_holstein_ed requires real self-conjugate q ≠ 0 modes (e.g. dimer or 2×2).")
    waves = np.real(np.asarray(lattice.F_qr))  # plane waves with values +-1/sqrt(N)
    g_q = np.asarray(_coupling_spectrum(lattice, g))
    g_0 = g_q[lattice.q_idx_zero]

    electrons = SpinSectorSpace.create(N, n_dn, n_up)
    phonons = fock.BosonFock(len(modes), n_ph_max, total_cutoff=True)
    space = fock.ProductSpace((fock.FermionFock.from_spin_sector(electrons), phonons))
    onsite = OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.asarray(U, dtype=jnp.float64))
    oscillators = boson_quadratic_word(omega * jnp.eye(len(modes)), kind="boson_hopping", sector="boson")
    interactions = (
        factor_word(0, onsite, sector=space.sector)
        + factor_word(1, oscillators, sector=space.sector)
        + bose_fermi_density_word(jnp.asarray(g_q[modes, None] * waves[modes]))
        + -float((g_0 * N_e) ** 2 / (N * omega))
    )

    def hamiltonian(hopping: Array) -> fock.FockOperator:
        kinetic = fermion_quadratic_word(hopping, kind="fermion_hopping", sector="fermion")
        return fock.compile_operator(factor_word(0, kinetic, sector=space.sector) + interactions, space, mode="matvec")

    def annihilators(n: int) -> np.ndarray:
        """Matrices $c_j$ from `n` to `n - 1` electrons of one spin, shape `(N, D_{n-1}, D_n)`."""
        source, sign = map(np.asarray, annihilation_tables(N, n))
        matrices = np.zeros((*source.shape, math.comb(N, n)))
        np.put_along_axis(matrices, source[:, :, None], sign[:, :, None], axis=2)
        return matrices

    d_wave = np.zeros((N, N))
    if lattice.dim == 2:
        # The sum over all sites of the pairs of bond_form_factor holds every bond with weight +-1.
        for (i, j), weight in zip(positive_bonds(lattice), bond_form_factor(lattice).sum(axis=0), strict=True):
            d_wave[[i, j], [j, i]] += weight / math.sqrt(2.0)
    s_pairs, d_pairs = (
        np.einsum("ij,iax,jby->axby", pairs, annihilators(n_dn), annihilators(n_up)) for pairs in (np.eye(N), d_wave)
    )
    down, up = (np.asarray(occupations) for occupations in (electrons.occ_dn, electrons.occ_up))
    down_pi, up_pi = ((occupations @ waves[lattice.q_idx_pi]) for occupations in (down, up))
    quanta = jnp.sum(phonons.occupations, axis=1)

    def measure(psi: Array) -> dict[str, Array]:
        psi = psi.reshape(*electrons.shape, phonons.dim)
        weights = psi.real**2 + psi.imag**2
        p = jnp.sum(weights, axis=2)
        n_d = jnp.sum(p * (down @ up.T)) / N

        def pair_weight(pairs):
            removed = jnp.einsum("axby,xyn->abn", pairs, psi)
            return jnp.sum(removed.real**2 + removed.imag**2) / N

        return {
            "N_pi": jnp.sum(p * (down_pi[:, None] + up_pi) ** 2),
            "S_pi": jnp.sum(p * (down_pi[:, None] - up_pi) ** 2),
            "n_d": n_d,
            "m_z2": N_e / N - 2.0 * n_d,
            "P_s": pair_weight(s_pairs),
            "P_d": pair_weight(d_pairs),
            "n_ph": (jnp.sum(weights @ quanta) + (g_0 * N_e / omega) ** 2 / N) / N,
        }

    energy, psi = fock.ground_state(hamiltonian(lattice.hopping_matrix(t)), tol=1e-11, dense_threshold=0)
    result: dict[str, object] = {"E": float(energy), "E_per_site": float(energy) / N}
    result |= jax.tree.map(float, measure(psi))
    if n_steps == 0:
        return result

    def propagate_pair(psi, w1, hopping1, w2, hopping2, dt):  # w1 + w2 = 1/2
        H = hamiltonian(2.0 * (w1 * hopping1 + w2 * hopping2))
        return fock.expm_step(H, psi, 0.5 * dt, m=18, dense_threshold=0)

    def step(psi, k):
        gl4 = dynamics.GL4_COEFFS
        first, second = (
            lattice.hopping_matrix(t, A_vec=None if A_fn is None else A_fn((k + c) * dt)) for c in (gl4.c1, gl4.c2)
        )
        psi = dynamics.cf4_step(psi, first, second, dt, propagate_pair)
        return psi / jnp.linalg.norm(psi)

    steps, _ = dynamics.strided(n_steps, stride)
    evolve = jax.jit(lambda psi: dynamics.record_steps(step, psi, steps, measure)[1])
    samples = jax.device_get(evolve(psi.astype(jnp.complex128)))
    result["times"] = dt * stride * np.arange(len(steps) + 1)
    result["traj"] = [dict(zip(samples, map(float, row), strict=True)) for row in zip(*samples.values(), strict=True)]
    return result


__all__ = [
    "HubbardHolsteinNGSState",
    "RealSpaceNGSState",
    "adiabatic_mft_solve",
    "evolve_td_ngsed",
    "exact_hubbard_holstein_ed",
    "gaussian_peierls_pulse",
    "ngsed_excitation_gap",
    "ngsed_observables",
    "ngsmps_realspace_seeds",
    "peierls_test_field",
    "phonon_number",
    "solve_ngsed_ground",
    "solve_ngsmps_realspace_ground",
]
