r"""Fermionic wire with local dephasing and particle reservoirs (`arXiv:2004.07797`).

Fermions hop along a ring or an open chain. The density of site $x$ is dephased at the rate
$\gamma_x$, and reservoirs add and remove particles there at the rates $\Gamma_x^\pm$:

$$
\frac{d\hat\rho}{dt} = -i[\hat H_0, \hat\rho] + \sum_x \left(
  \gamma_x \mathcal{D}[\hat n_x] + \Gamma_x^+ \mathcal{D}[\hat c_x^\dagger] + \Gamma_x^- \mathcal{D}[\hat c_x]
\right)\hat\rho,
\qquad
\hat H_0 = -\sum_x J_x \left(\hat c_x^\dagger \hat c_{x+1} + \mathrm{h.c.}\right).
$$

Dephasing drives the state out of the Gaussian manifold, but the equations of motion of the
two-point function $C_{ij} = \langle\hat c_i^\dagger\hat c_j\rangle$ and of the connected four-point function

$$
\mathcal{G}_{ijkl} = \langle\hat c_i^\dagger\hat c_j^\dagger\hat c_k\hat c_l\rangle - C_{il}C_{jk} + C_{ik}C_{jl}
$$

close, and this module integrates them and solves them for the steady state. For a ring with a
single dephased site, the model of Dolgirev, Marino, Sels and Demler, it also has a split-step
solver in momentum space, the average over stochastic trajectories, and the steady state of the
infinite chain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import lineax as lx
import numpy as np

from .. import dynamics, lattice, quadrature


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class DephasingWireParams:
    r"""Hopping and rates of a wire, with one entry per site in every field.

    Attributes
    ----------
    J : Array
        Hopping $J_x$ between the sites $x$ and $x + 1$. The last entry closes the ring and
        vanishes for an open chain.
    gamma : Array
        Dephasing rates $\gamma_x$.
    gamma_plus, gamma_minus : Array
        Rates $\Gamma_x^+$ and $\Gamma_x^-$ at which a reservoir adds and removes particles.
    """

    J: Array
    gamma: Array
    gamma_plus: Array
    gamma_minus: Array

    @classmethod
    def local_dephasing_chain(cls, n_sites: int, *, J: float = 1.0, gamma: float | Array = 1.0) -> DephasingWireParams:
        r"""Ring with dephasing at site 0 (`arXiv:2004.07797`)."""
        zero = jnp.zeros(n_sites)
        return cls(J=zero + J, gamma=zero.at[0].set(gamma), gamma_plus=zero, gamma_minus=zero)

    @classmethod
    def boundary_driven_chain(
        cls,
        n_sites: int,
        *,
        J: float = 1.0,
        gamma: float | Array = 1.0,
        gamma_L_plus: float = 1.0,
        gamma_L_minus: float = 0.0,
        gamma_R_plus: float = 0.0,
        gamma_R_minus: float = 1.0,
    ) -> DephasingWireParams:
        r"""Open chain with uniform dephasing and a particle reservoir at each end."""
        zero = jnp.zeros(n_sites)
        return cls(
            J=(zero + J).at[-1].set(0.0),
            gamma=zero + gamma,
            gamma_plus=zero.at[0].add(gamma_L_plus).at[-1].add(gamma_R_plus),
            gamma_minus=zero.at[0].add(gamma_L_minus).at[-1].add(gamma_R_minus),
        )

    @property
    def n_sites(self) -> int:
        return self.J.shape[-1]

    @property
    def h(self) -> Array:
        r"""Matrix of $\hat H_0 = \sum_{ij} h_{ij}\hat c_i^\dagger\hat c_j$."""
        x = jnp.arange(self.n_sites)
        # On two sites both bonds of the ring join the same pair and add up.
        forward = jnp.zeros((self.n_sites,) * 2).at[x, (x + 1) % self.n_sites].add(-self.J)
        return forward + forward.T

    @property
    def damping(self) -> Array:
        r"""Decay rate $\gamma_x + \Gamma_x^+ + \Gamma_x^-$ of the coherences with site $x$, up to the factor 1/2."""
        return self.gamma + self.gamma_plus + self.gamma_minus

    def lindblad_operators(self, c: Sequence[Any]) -> tuple[Any, list[Any]]:
        r"""Return $\hat H_0$ and all jump operators as polynomials in the operators `c`.

        `c` holds one annihilation operator per site, for example
        `[qutip.fdestroy(L, j) for j in range(L)]`, whose basis order is that of `fock.FermionFock(L)`.
        """
        L, h = range(self.n_sites), np.asarray(self.h)
        H = sum(float(h[i, j]) * c[i].dag() * c[j] for i in L for j in L if h[i, j] != 0)
        jumps = []
        for x, dephasing, gain, loss in zip(c, self.gamma, self.gamma_plus, self.gamma_minus, strict=True):
            channels = (dephasing, x.dag() * x), (gain, x.dag()), (loss, x)
            jumps += [math.sqrt(rate) * op for rate, op in channels if rate > 0]
        return H, jumps


# ---------------------------------------------------------------------------
# Equations of motion of the two- and four-point functions
# ---------------------------------------------------------------------------


# XLA evaluates a cheap expression again for each of its uses unless it passes this barrier.
_once = jax.lax.optimization_barrier


def _drift(wire: DephasingWireParams, T: Array) -> Array:
    r"""Apply $W = i h^{\mathsf T} - \frac{1}{2}\mathrm{diag}(\gamma + \Gamma^+ + \Gamma^-)$ to the first index of `T`."""
    rows, J = T.reshape(T.shape[0], -1), wire.J[:, None]
    hops = jnp.roll(J * rows, 1, axis=0) + J * jnp.roll(rows, -1, axis=0)
    return _once(-1j * hops - 0.5 * wire.damping[:, None] * rows).reshape(T.shape)


def two_point_rhs(C: Array, wire: DephasingWireParams) -> Array:
    r"""Rate of change of the Hermitian matrix $C$ (`arXiv:2004.07797`, Eq. 3).

    With the generator $W = i h^{\mathsf T} - \frac{1}{2}\mathrm{diag}(\gamma + \Gamma^+ + \Gamma^-)$,

    $$
    \dot C = W C + C W^\dagger + \mathrm{diag}(\gamma_x C_{xx} + \Gamma_x^+).
    $$
    """
    x = jnp.arange(wire.n_sites)
    half = _drift(wire, C)
    return (half + half.conj().T).at[x, x].add(wire.gamma * density(C) + wire.gamma_plus)


def four_point_rhs(C: Array, G: Array, wire: DephasingWireParams) -> Array:
    r"""Rate of change of $\mathcal{G}$ (`arXiv:2004.07797`, Eq. S25).

    The generator $W$ of `two_point_rhs` acts on the two creation indices and $W^*$ on the two
    annihilation indices. Dephasing in addition feeds the elements in which a creation and an
    annihilation index share a site, with

    $$
    \gamma_i \delta_{ik} \left(\mathcal{G}_{ijil} + C_{il} C_{ji}\right)
    $$

    and its images under $i \leftrightarrow j$ and $k \leftrightarrow l$, which carry a minus sign
    each. The products of $C$ are the source of the non-Gaussian correlations. `G` must be
    antisymmetric under both exchanges and obey $\mathcal{G}_{ijkl}^* = \mathcal{G}_{lkji}$, like
    every four-point function. The result has the same symmetries, so only the terms of the index
    $i$ are computed.
    """
    x = jnp.arange(wire.n_sites)
    fed = 0.5 * wire.gamma[:, None, None] * (G[x, :, x, :] + C.T[:, :, None] * C[:, None, :])
    first = _once(_drift(wire, G).at[x, :, x, :].add(fed).at[x, :, :, x].add(-fed))
    half = _once(first - first.swapaxes(0, 1))
    return half + half.transpose(3, 2, 1, 0).conj()


def density(state) -> Array:
    r"""Density $n_x = C_{xx}$ of a two-point function `C` or of a pair `(C, G)`."""
    C = state[0] if isinstance(state, tuple) else state
    return jnp.diagonal(C, axis1=-2, axis2=-1).real


def density_cumulant(state) -> Array:
    r"""Non-Gaussian part $\mathcal{G}_{ijji}$ of the density correlations $\langle\hat n_i\hat n_j\rangle$ of a pair `(C, G)`."""
    return jnp.einsum("...ijji->...ij", state[1]).real


def bond_current(C: Array, wire: DephasingWireParams) -> Array:
    r"""Particle current $2 J_x\,\mathrm{Im}\,C_{x,x+1}$ from site $x$ to $x + 1$; the last entry closes the ring."""
    x = jnp.arange(wire.n_sites)
    return 2.0 * wire.J * C[..., x, (x + 1) % wire.n_sites].imag


@partial(jax.jit, static_argnames=("n_steps", "observe", "integrator", "stride"))
def evolve(
    wire: DephasingWireParams, state, dt: float, n_steps: int, *, observe=density, integrator: str = "rk4", stride: int = 1
) -> tuple[Array, Any, Any]:
    r"""Integrate `two_point_rhs` for a state `C`, or both equations for a pair `(C, G)`.

    `observe` maps a state to the quantities to record, such as `density` or `density_cumulant`,
    at the start and after every `stride` steps of length `dt`. Returns `(times, samples, last)`,
    where `last` is the state after `n_steps` steps. A step costs $O(L^2)$ operations for `C` and
    $O(L^4)$ for the pair. The compiled program is shared by all wires of the same length.
    """

    def rhs(y, t, wire):
        if isinstance(y, tuple):
            return two_point_rhs(y[0], wire), four_point_rhs(*y, wire)
        return two_point_rhs(y, wire)

    xs, tail = dynamics.strided(n_steps, stride)
    last, samples = dynamics.record_steps(
        lambda y, _: dynamics.step(integrator, rhs, y, 0.0, dt, wire),
        jax.tree.map(lambda a: jnp.asarray(a, dtype=complex), state),
        xs,
        observe,
        tail=tail,
    )
    return jnp.arange(len(xs) + 1) * (stride * dt), samples, last


# Names under which docs/benchmarks/open_systems/dolgirev_2020_dephasing.yml cites `evolve`.
evolve_local_dephasing_chain_two_point = evolve
evolve_local_dephasing_chain_four_point = evolve
evolve_four_point_cumulant = evolve


def solve_two_point_ness(wire: DephasingWireParams) -> Array:
    r"""Two-point function of the steady state of a wire with at least one reservoir.

    A particle released at site $x$ moves with the generator $W$ of `two_point_rhs` until a
    reservoir or the dephasing removes it. The two-point functions $X_x$ of its path, integrated
    over time, solve the Lyapunov equation $W X_x + X_x W^\dagger = -|x\rangle\langle x|$. In the
    steady state, site $x$ releases particles at the rate $s_x = \gamma_x n_x + \Gamma_x^+$, so the
    densities follow from the $L$ linear equations $n_y = \sum_x (X_x)_{yy} s_x$, and
    $C = \sum_x s_x X_x$.
    """
    from scipy.linalg import solve_continuous_lyapunov

    gamma, gain = np.asarray(wire.gamma), np.asarray(wire.gamma_plus)
    W = 1j * np.asarray(wire.h) - 0.5 * np.diag(np.asarray(wire.damping))

    def released(rates):
        return solve_continuous_lyapunov(W, -np.diag(rates))

    sites = np.eye(wire.n_sites)
    response = np.stack([np.diagonal(released(site)).real for site in sites], axis=1)
    n = np.linalg.solve(sites - response * gamma, response @ gain)
    return jnp.asarray(released(gamma * n + gain))


@jax.jit
def solve_four_point_cumulant_ness(
    wire: DephasingWireParams, C: Array, *, rtol: float = 1.0e-11, atol: float = 1.0e-12
) -> Array:
    r"""Connected four-point function of the steady state with the two-point function `C` of `solve_two_point_ness`.

    Solves `four_point_rhs` for zero with GMRES on the $L^4$ elements, by default to an accuracy that
    needs double precision. The compiled program is shared by all wires of the same length.
    """
    C = jnp.asarray(C, dtype=complex)

    def rate(C, parts):
        # The equation relates each element to a complex conjugate one: it is linear over the real numbers.
        dG = four_point_rhs(C, jax.lax.complex(*parts), wire)
        return dG.real, dG.imag

    zero = (jnp.zeros((wire.n_sites,) * 4),) * 2
    source = rate(C, zero)
    operator = lx.FunctionLinearOperator(lambda parts: rate(jnp.zeros_like(C), parts), jax.eval_shape(lambda: zero))
    solver = lx.GMRES(rtol=rtol, atol=atol, restart=64, max_steps=4096)
    return -jax.lax.complex(*lx.linear_solve(operator, source, solver=solver).value)


# ---------------------------------------------------------------------------
# Ring with one dephased site
# ---------------------------------------------------------------------------


def _ring_fermi_sea(n_sites: int, k_F: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Momenta of a ring in ascending order, and which of them a sea of $\mathrm{round}(N k_F/\pi)$ fermions fills.

    A sea with an even number of fermions is an open shell, in which the last fermion has $k < 0$.
    """
    ks = 2.0 * np.pi * np.arange(-(n_sites // 2), n_sites - n_sites // 2) / n_sites
    occupied = np.zeros(n_sites, dtype=bool)
    occupied[np.argsort(-np.cos(ks), kind="stable")[: round(n_sites * k_F / math.pi)]] = True
    return ks, occupied


def fermi_sea(n_sites: int, *, k_F: float = math.pi / 4.0) -> Array:
    r"""Two-point function of the Fermi sea of $\mathrm{round}(N k_F/\pi)$ fermions on a ring."""
    ks, occupied = _ring_fermi_sea(n_sites, k_F)
    waves = np.exp(-1j * np.outer(np.arange(n_sites), ks[occupied])) / math.sqrt(n_sites)
    return jnp.asarray(waves @ waves.conj().T, dtype=complex)


@partial(jax.jit, static_argnames=("n_sites", "n_steps", "k_F", "stride"))
def evolve_local_dephasing_momentum_strang(
    n_sites: int,
    gamma: float | Array,
    dt: float,
    n_steps: int,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    stride: int = 1,
) -> tuple[Array, Array, Array, Array]:
    r"""Evolve a Fermi sea on a ring with dephasing at site 0 by operator splitting in momentum space.

    Every step rotates the two-point function $\Gamma_{kk'}$ by $e^{i(\xi_k - \xi_{k'})\Delta t}$,
    $\xi_k = -2J\cos k$, between two half steps of the exact dephasing map

    $$
    \Gamma \mapsto \Gamma - (1 - e^{-\gamma\tau/2})(P\Gamma + \Gamma P - 2P\Gamma P),
    \qquad P_{kk'} = \frac{1}{N}, \quad \tau = \frac{\Delta t}{2}.
    $$

    The step is stable and conserves the particle number for all rates and step sizes, with an
    error of order $\Delta t^2$. Returns `(times, n0, ks, nk)`: the density at site 0, the momenta
    in ascending order, and the momentum distribution, sampled at the start and after every `stride`
    steps.
    """
    ks, occupied = _ring_fermi_sea(n_sites, k_F)
    phase = jnp.exp(-2j * J * dt * jnp.cos(ks))
    rotation = jnp.outer(phase, phase.conj())
    lost = -jnp.expm1(-0.25 * gamma * dt)

    def dephase(G):
        row = jnp.mean(G, axis=0)
        return G - lost * (row + row.conj()[:, None] - 2.0 * jnp.mean(row).real)

    xs, _ = dynamics.strided(n_steps, stride)
    _, (n0, nk) = dynamics.record_steps(
        lambda G, _: dephase(rotation * dephase(G)),
        jnp.diag(jnp.asarray(occupied, dtype=complex)),
        xs,
        lambda G: (n_sites * jnp.mean(G).real, density(G)),
    )
    return jnp.arange(len(xs) + 1) * (stride * dt), n0, jnp.asarray(ks), nk


@partial(jax.jit, static_argnames=("n_sites", "n_steps", "n_traj", "k_F", "l_window", "stride", "chunk_size", "n_store_trajs"))
def evolve_local_dephasing_sse(
    n_sites: int,
    gamma: float | Array,
    dt: float,
    n_steps: int,
    n_traj: int,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    l_window: int = 5,
    stride: int = 1,
    chunk_size: int = 256,
    n_store_trajs: int = 0,
    seed: int | Array = 0,
) -> tuple[Array, Array, Array, Array]:
    r"""Average a Fermi sea on a ring over fluctuating potentials at site 0 (`arXiv:2004.07797`, Eq. 5).

    White noise at site 0 reproduces the dephasing on average. One realization stays a Slater
    determinant, whose orbitals follow the steps

    $$
    e^{-\frac{i}{2}\hat H_0 \Delta t}\, e^{-i\,\delta W\,\hat n_0}\, e^{-\frac{i}{2}\hat H_0 \Delta t},
    \qquad \langle\delta W^2\rangle = \gamma\,\Delta t,
    $$

    at a cost of $O(N N_{\mathrm{occ}})$ in momentum space, where the kinetic factors are diagonal
    and the kick has rank one. Returns `(times, C, D, n0)`, sampled at the start and after every
    `stride` steps:

    - `C` and `D`, of shape `(n_samples, 2 * l_window + 1, 2 * l_window + 1)`: two-point function
      and density covariance $\langle\delta\hat n_i\,\delta\hat n_j\rangle$ of the averaged state on
      the sites $|x| \le$ `l_window`. In a Gaussian state, Wick's theorem fixes `D` by `C`
      (`gaussian.fermions.density_correlations`).
    - `n0`, of shape `(n_store_trajs, n_samples)`: density at site 0 in the first single realizations.

    The `n_traj` realizations run in batches of `chunk_size`. Calls that differ in `gamma`, `dt`,
    `J` or `seed` share one compiled program.
    """
    ks, occupied = _ring_fermi_sea(n_sites, k_F)
    x = np.arange(-l_window, l_window + 1)
    # The orbitals are stored half a kinetic step ahead, so that a step applies one phase per momentum.
    half = jnp.exp(1j * J * dt * jnp.cos(ks))
    window = jnp.exp(1j * np.outer(x, ks)) / math.sqrt(n_sites) * half.conj()
    orbitals = half[:, None] * np.eye(n_sites)[:, occupied]
    phase = half[:, None] ** 2
    xs, _ = dynamics.strided(n_steps, stride)

    def observe(U):
        psi = window @ U
        C = psi.conj() @ psi.T
        n = density(C)
        return C, jnp.outer(n, n) - (C.real**2 + C.imag**2)

    def realization(key):
        noise = jax.vmap(lambda k: jax.random.normal(k, (stride,)))(jax.random.split(key, len(xs)))
        return dynamics.record_steps(
            lambda U, dW: phase * (U + jnp.expm1(-1j * dW) * jnp.mean(U, axis=0)),
            orbitals,
            jnp.sqrt(gamma * dt) * noise,
            observe,
        )[1]

    def add_batch(total, batch):
        keys, counted = batch
        samples = jax.vmap(realization)(keys)
        return jax.tree.map(lambda t, s: t + jnp.tensordot(counted, s, 1), total, samples), None

    chunk = min(chunk_size, n_traj)
    n_chunks = -(-n_traj // chunk)
    keys = jax.random.split(jax.random.key(seed), n_chunks * chunk)
    counted = (np.arange(n_chunks * chunk) < n_traj) / n_traj
    zero = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(realization, keys[0]))
    (C, pairs), _ = jax.lax.scan(add_batch, zero, (keys.reshape(n_chunks, chunk), counted.reshape(n_chunks, chunk)))
    n = density(C)
    same_site = (x[:, None] - x) % n_sites == 0  # A window longer than the ring repeats sites.
    D = pairs + n[:, :, None] * (same_site - n[:, None, :])
    n0 = jax.vmap(lambda key: density(realization(key)[0])[:, l_window])(keys[:n_store_trajs])
    return jnp.arange(len(xs) + 1) * (stride * dt), C, D, n0


# ---------------------------------------------------------------------------
# Steady state of the infinite chain with one dephased site
# ---------------------------------------------------------------------------


def steady_density(
    x: Array | int, gamma: float | Array, *, k_F: float = math.pi / 4.0, J: float = 1.0, n_quad: int | None = None
) -> Array:
    r"""Density at distance `x` from the dephased site in the steady state (`arXiv:2004.07797`, Eqs. S18 and S19).

    The chain starts from a Fermi sea and is infinite before the time is. The coherent part of an
    incoming plane wave is scattered with the transmission amplitude $t_k = \sin k/(\alpha + \sin k)$,
    $\alpha = \gamma/4J$. Averaged over both directions of incidence, its density is

    $$
    w_k(x) = t_k^2 + 2(1 - t_k)\sin^2 kx.
    $$

    The dephased site re-emits what is missing with a density $n_0\,e(x)$. The function $e(x)$ does
    not depend on the filling, and in a full band nothing changes, so
    $e(x) = 1 - \int_0^\pi w_k(x)\,dk/\pi$. With $w_k(0) = t_k^2$ this gives

    $$
    n_0 = \frac{\int_0^{k_F} t_k^2\,dk}{\int_0^{\pi} t_k^2\,dk}, \qquad
    n_x = n_0 + \int_0^\pi \frac{dk}{\pi} \left(\theta(k_F - k) - n_0\right) w_k(x).
    $$

    `x` and `gamma` broadcast. `n_quad` is the number of Gauss–Legendre nodes on each side of
    $k_F$. The default resolves the oscillation in `x` and rates down to about $0.01 J$, where the
    error at `x = 0` is $10^{-11}$.
    """
    x, gamma = np.asarray(x), jnp.asarray(gamma, dtype=float)
    n_quad = 160 + 2 * int(np.max(np.abs(x), initial=0)) if n_quad is None else n_quad
    # One rule, scaled to both sides of k_F. An empty or a full band leaves one side without width.
    rule = quadrature.QuadratureGrid.gauss_legendre(n_quad)
    k = np.append(k_F * rule.nodes, k_F + (math.pi - k_F) * rule.nodes)
    weights = np.append(k_F * rule.weights, (math.pi - k_F) * rule.weights)
    filled = np.arange(2 * n_quad) < n_quad

    t = jnp.sin(k) / (gamma[..., None] / (4.0 * J) + jnp.sin(k))
    n0 = jnp.sum(weights * filled * t**2, axis=-1) / jnp.sum(weights * t**2, axis=-1)
    waves = t**2 + 2.0 * (1.0 - t) * np.sin(k * x[..., None]) ** 2
    return n0 + jnp.sum(weights * (filled - n0[..., None]) * waves, axis=-1) / jnp.pi


def local_dephasing_retarded_greens(
    omega: float | Array, gamma: float | Array, *, J: float = 1.0, mu: float = 0.0
) -> Array:
    r"""Retarded Green's function at the dephased site (`arXiv:2004.07797`, Eq. S12).

    In terms of the function $G_0^R$ of the infinite chain with $\xi_k = -2J\cos k - \mu$,

    $$
    G^R_\omega = \frac{G^R_{0,\omega}}{1 + \frac{i\gamma}{2} G^R_{0,\omega}},
    $$

    and $-\mathrm{Im}\,G^R_\omega/\pi$ is the local density of states.
    """
    # The branch square root is 1 / G_0^R and stays finite at the band edges.
    return 1.0 / (lattice.chain_branch_sqrt(jnp.asarray(omega, dtype=float) + mu, J) + 0.5j * gamma)


def local_dephasing_keldysh_greens(
    omega: float | Array, gamma: float | Array, *, k_F: float = math.pi / 4.0, J: float = 1.0
) -> Array:
    r"""Keldysh Green's function at the dephased site in the steady state (`arXiv:2004.07797`, Eq. S15).

    $$
    G^K_\omega = \frac{G^K_{0,\omega} + i\gamma(2n_0 - 1)\,|G^R_{0,\omega}|^2}
                      {\left|1 + \frac{i\gamma}{2} G^R_{0,\omega}\right|^2},
    $$

    with the functions $G_0$ of a Fermi sea with $\mu = -2J\cos k_F$ and the density $n_0$ of `steady_density`.
    """
    omega = jnp.asarray(omega, dtype=float)
    s = lattice.chain_branch_sqrt(omega - 2.0 * J * math.cos(k_F), J)
    # With s = 1 / G_0^R, the sea has G_0^K = (G_0^R - G_0^A) sgn(omega) = -2i Im(s) sgn(omega) / |s|^2.
    refilled = gamma * (2.0 * steady_density(0, gamma, k_F=k_F, J=J) - 1.0)
    return 1j * (refilled - 2.0 * s.imag * jnp.sign(omega)) / jnp.abs(s + 0.5j * gamma) ** 2


__all__ = [
    "DephasingWireParams",
    "bond_current",
    "density",
    "density_cumulant",
    "evolve",
    "evolve_four_point_cumulant",
    "evolve_local_dephasing_chain_four_point",
    "evolve_local_dephasing_chain_two_point",
    "evolve_local_dephasing_momentum_strang",
    "evolve_local_dephasing_sse",
    "fermi_sea",
    "four_point_rhs",
    "local_dephasing_keldysh_greens",
    "local_dephasing_retarded_greens",
    "solve_four_point_cumulant_ness",
    "solve_two_point_ness",
    "steady_density",
    "two_point_rhs",
]
