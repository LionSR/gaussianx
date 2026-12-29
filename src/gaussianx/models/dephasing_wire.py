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
single dephased site, the model of Dolgirev, Marino, Sels and Demler, it also has the two-point
function as a functional of the density at this site, the exact density correlations around the
site, the average over stochastic trajectories, and the steady state of the infinite chain.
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


def _filled(k: np.ndarray, k_F: float) -> np.ndarray:
    r"""Which momenta $k \ge 0$ a Fermi sea fills. The bound also holds for a $k$ that equals $k_F$ up to rounding."""
    return k <= k_F + 1e-12


def fermi_sea(n_sites: int, *, k_F: float = math.pi / 4.0) -> Array:
    r"""Two-point function of the Fermi sea on a ring, in which all momenta $|k| \le k_F$ are filled.

    For $k_F < \pi$ this is a closed shell of $2\lfloor N k_F/2\pi\rfloor + 1$ fermions.
    """
    m = np.arange(n_sites)
    k = 2.0 * np.pi * np.minimum(m, n_sites - m) / n_sites
    return lattice.circulant_matrix(jnp.asarray(np.fft.ifft(_filled(k, k_F))))


def _even_modes(n_sites: int, k_F: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Momenta $k$, occupations in the Fermi sea, and amplitudes at the sites `x`, of the modes $\cos kx$ of a ring.

    Site 0 is a superposition of these modes alone. The modes $\sin kx$ vanish there and keep their occupation.
    """
    m = np.arange(n_sites // 2 + 1)
    k = 2.0 * np.pi * m / n_sites
    norm = np.sqrt(np.where(2 * m % n_sites == 0, 1.0, 2.0) / n_sites)
    return k, _filled(k, k_F), norm * np.cos(np.outer(x, k))


@partial(jax.jit, static_argnames=("n_sites", "n_steps", "k_F"))
def evolve_local_dephasing_momentum_strang(
    n_sites: int, gamma: float | Array, dt: float, n_steps: int, *, k_F: float = math.pi / 4.0, J: float = 1.0
) -> tuple[Array, Array, Array]:
    r"""Evolve a Fermi sea on a ring with dephasing at site 0, whose density alone fixes the two-point function.

    Every step of length $\Delta t$ applies the hopping $\Gamma \mapsto F\,\Gamma F^\dagger$ to the two-point function
    $\Gamma_{ij} = \langle c_i^\dagger c_j\rangle$, between two half steps of the exact dephasing map. The matrix
    $F = e^{i\xi\Delta t}$ is diagonal in the momenta, with $\xi_k = -2J\cos k$. With $p = e^{-\gamma\Delta t/2}$, the
    projector $P$ on site 0 and the density $n_0 = \Gamma_{00}$, the half step is

    $$
    \Gamma \mapsto E\,\Gamma E + (1 - p)\,n_0 P, \qquad E = 1 - (1 - \sqrt{p})\,P.
    $$

    Dephasing thus damps the orbitals of the Fermi sea and releases the missing fermions at site 0. A released
    fermion has the amplitudes $a_1 = F|0\rangle$ after the next hopping and $a_{m+1} = F E^2 a_m$ after the later
    ones, where $|0\rangle$ is the orbital at site 0. Therefore the density there follows from its own past,

    $$
    n_0(t_n) = \sum_{|k| \le k_F} |\langle k|E|a_n\rangle|^2
      + \sum_{j<n} w_j\,n_0(t_j)\,|\langle 0|a_{n-j}\rangle|^2, \qquad
    w_0 = 1 - p, \quad w_{j>0} = 1 - p^2.
    $$

    The first sum is the density of the damped Fermi sea, with the plane waves $|k\rangle$, and the second one that of
    the released fermions that have come back. For $\Delta t \to 0$ this is the integral equation for $n_0(t)$ in the
    supplement of `arXiv:2004.07797`. The steps are stable for all rates and conserve the particle number, with an
    error of order $\Delta t^2$. Returns `(times, n0, C)`: the density at site 0 at the start and after every step, and
    the two-point function of all sites after the last step.
    """
    if n_steps < 1:
        raise ValueError(f"Need at least one step, got {n_steps}.")
    k, filled, waves = _even_modes(n_sites, k_F, np.arange(n_sites))
    site = waves[0]
    # 1 - sqrt(p), 1 - p and 1 - p^2, accurate for short steps and with finite derivatives for long ones
    half, w0, w = (-jnp.expm1(-x * gamma * dt) for x in (0.25, 0.5, 1.0))

    def damp(v, lost):
        """Remove the fraction `lost` of the amplitude of the vectors `v` at site 0."""
        return v - lost * (v @ site)[..., None] * site

    hops = jnp.exp(-2j * J * dt * np.cos(k) * jnp.arange(1, n_steps + 1)[:, None])  # F, F^2, ...
    paths = jax.lax.scan(lambda a, _: (hops[0] * damp(a, w0), a), hops[0] * site, length=n_steps)[1]
    # The waves of the Fermi sea move freely, except for what every step removes at site 0.
    sea = jnp.diag(hops[-1]) - w0 * (hops[-2::-1] * site).T @ paths[:-1]
    sea = damp(damp(sea, half).T, half)
    back = paths @ site
    paths = damp(paths, half)
    from_sea = (paths.real**2 + paths.imag**2) @ filled
    # From position n_steps - n on, this holds the probabilities to be back after n, ..., 1 steps, and then zeros.
    back = jnp.append((back.real**2 + back.imag**2)[::-1], jnp.zeros(n_steps))

    def renew(released, n):
        n0 = from_sea[n - 1] + jax.lax.dynamic_slice_in_dim(back, n_steps - n, n_steps) @ released[:-1]
        return released.at[n].set(w * n0), n0

    start = site**2 @ filled
    released = jnp.zeros(n_steps + 1).at[0].set(w0 * start)
    released, n0 = jax.lax.scan(renew, released, jnp.arange(1, n_steps + 1))
    released = released.at[-1].set(w0 * n0[-1])  # by the last half step

    # At the end, the state is a mixture of the damped waves and of the paths of the released fermions.
    vectors = jnp.concatenate([sea, paths[::-1], site[None]])
    weights = jnp.append(1.0 * filled, released)
    change = (vectors.T * weights) @ vectors.conj() - jnp.diag(1.0 * filled)
    C = fermi_sea(n_sites, k_F=k_F) + waves @ change @ waves.T
    return jnp.arange(n_steps + 1) * dt, jnp.append(start, n0), C


def _window(n_sites: int, k_F: float, l_window: int):
    r"""Even modes at the sites $|x| \le$ `l_window`, and the part of the two-point function that never changes there.

    Returns the momenta, occupations and amplitudes of `_even_modes`, the contribution of the odd modes to the
    two-point function, which is this constant part, and a mask of the pairs of positions that are the same site.
    """
    if not 0 <= l_window <= n_sites // 2:
        raise ValueError(f"The window must lie between 0 and {n_sites // 2} sites, got {l_window}.")
    x = np.arange(-l_window, l_window + 1)
    k, filled, waves = _even_modes(n_sites, k_F, x)
    still = fermi_sea(n_sites, k_F=k_F)[x[:, None], x] - waves[:, filled] @ waves[:, filled].T
    same_site = (x[:, None] - x) % n_sites == 0  # The two ends of a window of n_sites + 1 sites are one site.
    return k, filled, waves, still, same_site


@partial(jax.jit, static_argnames=("n_sites", "n_steps", "k_F", "l_window", "stride"))
def evolve_local_dephasing_pairs(
    n_sites: int,
    gamma: float | Array,
    dt: float,
    n_steps: int,
    *,
    k_F: float = math.pi / 4.0,
    J: float = 1.0,
    l_window: int = 5,
    stride: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Two-point function and density covariance around the dephased site of a ring, without an average over noise.

    The reduced density matrix $\rho$ of $n$ fermions obeys the master equation of $n$ particles. If $N_0$ projects on
    the states with a fermion at site 0, dephasing for the time $\Delta t$ maps $\rho$ to

    $$
    \rho - (1 - e^{-\gamma\Delta t/2})\left[N_0\,\rho\,(1 - N_0) + (1 - N_0)\,\rho\,N_0\right].
    $$

    This function applies the map between two half steps of the hopping to the matrices of one and of two fermions,
    which is the average of the steps of `evolve_local_dephasing_sse`. The connected correlations of the ring are
    those of its $L = \lfloor N/2\rfloor + 1$ even modes, so that the larger matrix has the dimension $L(L-1)/2$,
    5,050 for 200 sites. A step costs $O(L^5)$ operations.

    Returns `(times, C, D)` with the meaning they have in `evolve_local_dephasing_sse`.
    """
    k, filled, waves, still, same_site = _window(n_sites, k_F, l_window)
    xi, site, near = -2.0 * J * np.cos(k), waves[l_window], waves[l_window:]
    lost = -jnp.expm1(-0.5 * gamma * dt)
    xs, _ = dynamics.strided(n_steps, stride)

    def evolve_bodies(energies, remove, occupied, states):
        """Evolve n fermions and return the density matrix in the given `states`. `remove` takes one from site 0."""
        phase = jnp.exp(1j * dt * energies)[:, None]
        # The matrix is stored half a step of the hopping ahead, so that a step applies one phase per state.
        states = states * jnp.exp(-0.5j * dt * energies)

        def step(rho, _):
            removed = remove @ rho
            coherence = remove.T @ (removed - (removed @ remove.T) @ remove)
            return phase * (rho - lost * (coherence + coherence.conj().T)) * phase.conj().T

        rho = jnp.diag(jnp.asarray(occupied, dtype=complex))
        return dynamics.record_steps(step, rho, xs, lambda rho: states @ rho @ states.conj().T)[1]

    C = evolve_bodies(xi, site[None], filled, waves)
    n = density(C)[:, l_window:]

    i, j = np.triu_indices(len(k), 1)
    remove = np.zeros((len(k), len(i)))
    remove[j, np.arange(len(i))], remove[i, np.arange(len(i))] = site[i], -site[j]
    # Two fermions of the even modes at the distances a < b from site 0
    a, b = np.triu_indices(l_window + 1, 1)
    states = near[a][:, i] * near[b][:, j] - near[a][:, j] * near[b][:, i]
    both = density(evolve_bodies(xi[i] + xi[j], remove, filled[i] & filled[j], states))
    # The connected part of <n_a n_b> is what Wick's theorem does not give. It vanishes for a = b, because an orbital
    # holds at most one fermion.
    exchange = C[:, l_window + a, l_window + b]
    connected = both - n[:, a] * n[:, b] + exchange.real**2 + exchange.imag**2
    connected = jnp.zeros((len(both), l_window + 1, l_window + 1)).at[:, a, b].add(connected).at[:, b, a].add(connected)

    C = still + C
    distance = np.abs(np.arange(-l_window, l_window + 1))  # fixes the part of a site in the even modes
    D = same_site * density(C)[:, :, None] - (C.real**2 + C.imag**2) + connected[:, distance[:, None], distance]
    return jnp.arange(len(xs) + 1) * (stride * dt), C, D


@partial(
    jax.jit,
    static_argnames=("n_sites", "n_steps", "n_traj", "k_F", "l_window", "stride", "chunk_size", "n_store_trajs"),
)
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
    r"""Average a Fermi sea on a ring over fluctuating potentials at site 0 (`arXiv:2004.07797`, Eq. 4).

    White noise at site 0 reproduces the dephasing on average. One realization stays a Slater
    determinant, whose orbitals follow the steps

    $$
    e^{-\frac{i}{2}\hat H_0 \Delta t}\, e^{-i\,\delta W\,\hat n_0}\, e^{-\frac{i}{2}\hat H_0 \Delta t},
    \qquad \langle\delta W^2\rangle = \gamma\,\Delta t.
    $$

    Only the even modes $\cos kx$ take part. In momentum space, the kinetic factors are diagonal and
    the kick has rank one. Returns `(times, C, D, n0)`, sampled at the start and after every
    `stride` steps:

    - `C` and `D`, of shape `(n_samples, 2 * l_window + 1, 2 * l_window + 1)`: two-point function
      and density covariance $\langle\delta\hat n_i\,\delta\hat n_j\rangle$ of the averaged state on
      the sites $|x| \le$ `l_window`. In a Gaussian state, Wick's theorem fixes `D` by `C`
      (`gaussian.fermions.density_correlations`).
    - `n0`, of shape `(n_store_trajs, n_samples)`: density at site 0 in the first single realizations.

    The `n_traj` realizations run in batches of `chunk_size`. Calls that differ in `gamma`, `dt`,
    `J` or `seed` share one compiled program.
    """
    k, filled, waves, still, same_site = _window(n_sites, k_F, l_window)
    site = waves[l_window]
    # The orbitals are stored half a kinetic step ahead, so that a step applies one phase per momentum.
    half = jnp.exp(1j * J * dt * np.cos(k))
    window = waves * half.conj()
    orbitals = half[:, None] * np.eye(len(k))[:, filled]
    phase = half[:, None] ** 2
    xs, _ = dynamics.strided(n_steps, stride)

    def observe(U):
        psi = window @ U
        C = still + psi.conj() @ psi.T
        n = density(C)
        return C, jnp.outer(n, n) - (C.real**2 + C.imag**2)

    def realization(key):
        noise = jax.vmap(lambda k: jax.random.normal(k, (stride,)))(jax.random.split(key, len(xs)))
        return dynamics.record_steps(
            lambda U, dW: phase * (U + jnp.expm1(-1j * dW) * jnp.outer(site, site @ U)),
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
    "evolve_local_dephasing_pairs",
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
