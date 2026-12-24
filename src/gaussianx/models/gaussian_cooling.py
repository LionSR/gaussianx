r"""Cooling of a fermion chain by a bath that is reset after every cycle (`2503.24330`).

The chain $H_S$ and the bath sites form a ladder with two orbitals $(a_n, b_n)$ per cell,

$$
H_{SB} = \sin\theta \sum_n \left(a_n^\dagger a_n - \tfrac{1}{2}\right)
+ \tfrac{1}{2}\cos\theta \sum_n \left[a_n^\dagger (a_{n+1} + i a_{n+1}^\dagger) + \mathrm{h.c.}\right]
+ \Delta \sum_n \left(b_n^\dagger b_n - \tfrac{1}{2}\right)
+ g \sum_n \left[a_n^\dagger b_n + i a_n b_n + \mathrm{h.c.}\right].
$$

Each cycle evolves the ladder for a time $t$ and returns the bath leg to its vacuum. The
Hamiltonian is quadratic and invariant under translations along the legs, so a cycle is one
`gaussian.lindblad.GaussianChannel` per momentum, acting on $(a_k, a_{-k}^\dagger)$.
In multifrequency cooling the bath frequency alternates between $\Delta_1, \dots, \Delta_R$ and
every cycle time is random. The randomized protocol of `2606.20551` also draws the frequency of
every cycle at random (`mean_cycle`).

The coupling can also reach other cells, with amplitudes $\lambda_j, \mu_j$ that are optimized together
with $\Delta$ and $t$ (Sec. VI of `2503.24330`),

$$
V_{SB} = g \sum_{n,j} \left[\lambda_j a_n^\dagger b_{n+j} + i \mu_j a_n b_{n+j} + \mathrm{h.c.}\right].
$$

They are passed as `rungs`, an array of shape `(2, m)` that holds $(\lambda_j, \mu_j)$ for the $m$ cells
$j = -\lfloor (m-1)/2 \rfloor, \dots, \lfloor m/2 \rfloor$. An even $m$ is the half-integer range $(m-1)/2$ of the paper.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import lindblad
from ..gaussian.lindblad import GaussianChannel, MeanChannel
from ..geometry import eigh
from ..lattice import Lattice
from ..operator import QuadraticFermion

SYSTEM, BATH = 0, 1


def ladder(n_cells: int, n_rungs: int = 1) -> Lattice:
    r"""Periodic ladder with the bath site above the system site; bonds are the system leg, then the rungs.

    The rungs connect cell $n$ of the chain to the bath cells $n + j$ in the order of the module docstring.
    """
    first = -((n_rungs - 1) // 2)
    return Lattice.from_unit_cell(
        np.eye(2),
        (n_cells, 1),
        basis=[[0.0, 0.0], [0.0, 0.5]],
        bonds=[(SYSTEM, SYSTEM, (1, 0))] + [(SYSTEM, BATH, (first + i, 0)) for i in range(n_rungs)],
        name=f"cooling_ladder_{n_cells}_{n_rungs}",
    )


def half_momenta(n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Momenta $q = 2\pi k/N$ in $[0, \pi]$, and the number of momenta $\pm q$ that each stands for.

    The modes $\pm q$ have the same energy and the same channel. The number is 2, except for $q=0$ and
    $q=\pi$, which are their own partners.
    """
    k = np.arange(n_cells // 2 + 1)
    return 2 * np.pi * k / n_cells, np.where(2 * k % n_cells == 0, 1.0, 2.0)


def couplings(
    theta: Array | float,
    g: Array | float,
    Delta: Array | float,
    rungs: Array | None = None,
    system: Array | float = 1.0,
) -> dict[str, Array]:
    r"""Couplings of the ladder in the conventions of `QuadraticFermion`: `t`, `mu` and `pairing`.

    `system` multiplies $H_S$. Dissipative state preparation evolves with `system=0`.
    """
    half = 0.5 * system * jnp.cos(theta)
    lam, mu = jnp.ones((2, 1)) if rungs is None else rungs
    legs = jnp.atleast_1d(half)
    return {
        "t": -jnp.concatenate([legs, g * lam]),
        "pairing": 1j * jnp.concatenate([legs, g * mu]),
        "mu": -jnp.stack([system * jnp.sin(theta), jnp.asarray(Delta, half.dtype)]),
    }


def bloch_hamiltonian(
    theta: Array | float,
    g: Array | float,
    Delta: Array,
    q: Array,
    rungs: Array | None = None,
    system: Array | float = 1.0,
) -> Array:
    r"""Blocks $h_f(q)$ over $(a_q, b_q, a_{-q}^\dagger, b_{-q}^\dagger)$, shape `Delta.shape + q.shape + (4, 4)`.

    `q` $= 2\pi k/N$ is the momentum along the legs. `rungs` and `system` are as in `couplings`.
    """
    k = jnp.stack([q, jnp.zeros_like(q)], axis=-1)
    lattice = ladder(1, 1 if rungs is None else rungs.shape[-1])
    h = QuadraticFermion.bloch_matrices(lattice, k, **couplings(theta, g, 0.0, rungs, system))
    bath_number = jnp.diag(jnp.array([0.0, 1.0, 0.0, -1.0], dtype=h.real.dtype))
    Delta = jnp.asarray(Delta, h.real.dtype)
    return h + Delta.reshape(Delta.shape + (1,) * (q.ndim + 2)) * bath_number


def system_hamiltonian(theta: Array | float, q: Array) -> Array:
    r"""Blocks of $H_S$ over $(a_q, a_{-q}^\dagger)$, with levels $\pm\epsilon(q)$."""
    return bloch_hamiltonian(theta, 0.0, jnp.zeros(()), q)[..., ::2, ::2]


def dispersion(theta: Array | float, q: Array) -> Array:
    r"""Mode energy $\epsilon(q) = \sqrt{1 + \sin 2\theta \cos q}$ (Eq. 10)."""
    return jnp.sqrt(jnp.maximum(1.0 + jnp.sin(2.0 * jnp.asarray(theta)) * jnp.cos(q), 0.0))


def energy(theta: Array | float, q: Array, Gamma_f: Array) -> Array:
    r"""Energy $E(q)$ of the modes $\pm q$ together, $-\epsilon(q)$ in the ground state (Sec. IV.2)."""
    h = system_hamiltonian(theta, q)
    return -jnp.einsum("...ij,...ji->...", h, Gamma_f).real


def relative_energy(theta: Array | float, q: Array, Gamma_f: Array) -> Array:
    r"""Relative energy $e(q) = 1 + E(q)/\epsilon(q)$: 0 in the ground state, 2 in the state of highest energy.

    A mode of zero energy ($\theta=\pi/4$, $q=\pi$) gives 1.
    """
    epsilon = dispersion(theta, q)
    gapped = epsilon > 0
    return 1.0 + jnp.where(gapped, energy(theta, q, Gamma_f), 0.0) / jnp.where(gapped, epsilon, 1.0)


def chain_energy(theta: Array | float, q: Array, count: Array, e: Array) -> Array:
    r"""Relative energy $\sum_q n_q \epsilon(q) e(q) / \sum_q n_q \epsilon(q)$ of the chain, from the $e(q)$ of its modes.

    `q` and the weights $n_q$ = `count` are those of `half_momenta`. The last axis of `e` runs over `q`.
    """
    weight = jnp.asarray(count) * dispersion(theta, jnp.asarray(q))
    return (weight * e).sum(-1) / weight.sum(-1)


def _flat_hamiltonian(theta: Array | float, q: Array) -> Array:
    r"""$h_S(q)/\epsilon(q)$ with eigenvalues $\pm1$, and zero where the energy vanishes."""
    epsilon = dispersion(theta, q)
    gapped = epsilon**2 > 8 * jnp.finfo(epsilon.dtype).eps
    return system_hamiltonian(theta, q) * jnp.where(gapped, 1 / jnp.where(gapped, epsilon, 1.0), 0.0)[..., None, None]


def highest_state(theta: Array | float, q: Array) -> Array:
    r"""Covariance of the state of highest energy, the initial state of the paper.

    A mode of zero energy ($\theta=\pi/4$, $q=\pi$) is taken half filled.
    """
    flat = _flat_hamiltonian(theta, q)
    return 0.5 * (jnp.eye(2, dtype=flat.dtype) - flat)


def bath_covariance(occupation: Array | float) -> Array:
    r"""Nambu covariance of $(b_k, b_{-k}^\dagger)$ with $\langle b_k^\dagger b_k\rangle$ given, shape `(..., 2, 2)`."""
    occupation = jnp.asarray(occupation, float)
    return jnp.stack([1.0 - occupation, occupation], axis=-1)[..., None] * jnp.eye(2)


@jax.jit
def cooling_channel(
    theta: Array | float,
    g: Array | float,
    Deltas: Array,
    times: Array,
    q: Array,
    kappa: Array | float = 0.0,
    order: Array | None = None,
    rungs: Array | None = None,
    system: Array | float = 1.0,
) -> GaussianChannel:
    r"""Channel of the chain over all cycles of `times`, one $2 \times 2$ block per momentum in `q`.

    Parameters
    ----------
    theta, g : Array | float
        Angle of $H_S$ and system–bath coupling.
    Deltas : Array
        Bath frequencies $\Delta_r$ of shape `(R,)`, used in turn.
    times : Array
        Cycle times $t_{m,r}$ of shape `(L, R)`. The cycle $(m, r)$ is number $mR + r$.
        With `order`, any two-dimensional shape, applied in row-major order.
    q : Array
        Momenta $2\pi k/N$, shape `(K,)`.
    kappa : Array | float
        Rate at which each site of both legs loses and gains fermions (Eq. 19).
    order : Array or None
        Index $r$ of the frequency of each cycle, same shape as `times`, when the frequencies are not used in turn.
    rungs, system : Array or None, Array | float
        Couplings to other cells and factor of $H_S$ during the cycles, as in `couplings`.
    """
    if order is None:
        order = jnp.broadcast_to(jnp.arange(Deltas.shape[0]), times.shape)
    E, U = eigh(bloch_hamiltonian(theta, g, Deltas, q, rungs, system))
    vacuum = bath_covariance(0.0).astype(U.dtype)

    def cycle(step):
        r, t = step
        # The noise commutes with the evolution, so it can act on the chain alone after the reset.
        evolved = lindblad.spectral_channel(E[r], U[r], t).reset([SYSTEM], vacuum)
        return evolved.then(lindblad.depolarizing_channel(kappa * t, 1))

    return lindblad.compose(cycle, (order.ravel(), times.ravel()))


@jax.jit
def mean_cycle(
    theta: Array | float,
    g: Array | float,
    Deltas: Array,
    t: Array | float,
    q: Array,
    kappa: Array | float = 0.0,
    bath_occupation: Array | float = 0.0,
) -> MeanChannel:
    r"""Mean of one randomized cycle (`2606.20551`), exact in $g$ and $\kappa$, one block per momentum in `q`.

    Every cycle draws its frequency uniformly from `Deltas` and its time uniformly from $[0, 2t]$,
    independently of the other cycles. The steady state of this channel is the mean state after many cycles.
    A given sequence of draws is a `cooling_channel` with a random `order`.

    `bath_occupation`, a scalar or one value per frequency, is the probability $\nu$ that a bath mode is
    filled at the start of a cycle. With $\nu(\Delta) = 1/(e^{\beta\Delta}+1)$ the steady state approaches the
    Gibbs state at inverse temperature $\beta$ for long cycles at weak coupling.
    """
    E, U = eigh(bloch_hamiltonian(theta, g, Deltas, q))
    occupation = jnp.broadcast_to(bath_occupation, Deltas.shape)
    bath = bath_covariance(occupation.reshape(Deltas.shape + (1,) * q.ndim))
    return lindblad.random_time_channel(E, U, t, kappa, [SYSTEM], bath.astype(U.dtype)).mean(0)


@jax.jit
def driven_cycle(
    theta: Array | float,
    gs: Array,
    Deltas: Array,
    dt: Array | float,
    q: Array,
    kappa: Array | float = 0.0,
    bath_occupation: Array | float = 0.0,
) -> GaussianChannel:
    r"""Channel of one cycle in which the coupling and the bath frequency vary in time.

    `gs` and `Deltas` of shape `(steps,)` hold $g$ and $\Delta$ at the midpoints of steps of length `dt`, for
    example a sweep of the bath frequency through the band. `bath_occupation`, a scalar, is the
    probability that a bath mode is filled at the start of the cycle.
    """
    evolved = lindblad.driven_channel(lambda x: bloch_hamiltonian(theta, x[0], x[1], q), (gs, Deltas), dt)
    bath = bath_covariance(bath_occupation).astype(evolved.X.dtype)
    duration = jnp.sum(jnp.broadcast_to(dt, gs.shape))
    # The noise commutes with the evolution, so it can act on the chain alone after the reset.
    return evolved.reset([SYSTEM], bath).then(lindblad.depolarizing_channel(kappa * duration, 1))


def averaged_rates(
    epsilon: Array, g: Array | float, Deltas: Array, t: Array | float, kappa: Array | float = 0.0
) -> tuple[Array, Array]:
    r"""Cooling and heating rates per cycle at weak coupling, for cycle times uniform in $[0, 2t]$.

    Averages over the frequencies in `Deltas` the approximate rates of Eqs. 44, 45 and 52,

    $$
    \gamma^c = \frac{2g^2}{(\Delta-\epsilon)^2 + \gamma_0^2} + \kappa t, \qquad
    \gamma^h = \frac{2g^2}{(\Delta+\epsilon)^2} + \kappa t, \qquad \gamma_0^2 = \frac{3}{2t^2}.
    $$

    The steady state has $e = 2\gamma^h/(\gamma^c+\gamma^h)$ and is reached at the rate $\gamma^c+\gamma^h$.
    """
    eps = jnp.asarray(epsilon)[..., None]
    cooling = 2.0 * g**2 / ((Deltas - eps) ** 2 + 1.5 / t**2)
    heating = 2.0 * g**2 / (Deltas + eps) ** 2
    return jnp.mean(cooling, axis=-1) + kappa * t, jnp.mean(heating, axis=-1) + kappa * t


def cycle_rates(
    theta: Array | float,
    g: Array | float,
    Delta: Array | float,
    t: Array | float,
    q: Array,
    kappa: Array | float = 0.0,
    rungs: Array | None = None,
    system: Array | float = 1.0,
) -> tuple[Array, Array]:
    r"""Cooling and heating rates of the modes `q` in one cycle of fixed $\Delta$ and $t$, to second order in $g$.

    With the amplitudes $A_q$ and $B_q$ of the bath mode in the eigenbasis of $H_S$ (Eqs. 65, 66 of `2503.24330`),

    $$
    \gamma^c = g^2 |A_q|^2 \left|\int_0^t e^{i(\epsilon-\Delta)\tau} d\tau\right|^2 + \kappa t, \qquad
    \gamma^h = g^2 |B_q|^2 \left|\int_0^t e^{i(\epsilon+\Delta)\tau} d\tau\right|^2 + \kappa t.
    $$

    The steady state has $e = 2\gamma^h/(\gamma^c+\gamma^h)$. With `system=0` the phases have $\epsilon=0$ and the
    result is dissipative state preparation: $e$ then depends on `rungs` alone when $\kappa=0$.
    """
    # The bath mode couples to the excited level, onto which (1 + h_S / epsilon) / 2 projects.
    # A mode of zero energy has no excited level. The rates there are a convention, and it has no weight in the energy.
    coupling = bloch_hamiltonian(theta, 1.0, jnp.zeros(()), q, rungs)[..., ::2, 1::2]
    excited = 0.5 * (coupling + _flat_hamiltonian(theta, q) @ coupling)
    strength = (excited.real**2 + excited.imag**2).sum(-2)
    epsilon = system * dispersion(theta, q)[..., None]
    detuning = epsilon - jnp.stack([Delta, -jnp.asarray(Delta)])
    # jnp.sinc(x) is sin(pi x)/(pi x).
    phase = t * jnp.sinc(detuning * t / (2 * jnp.pi))
    rates = g**2 * strength * phase**2 + kappa * t
    return rates[..., 0], rates[..., 1]
