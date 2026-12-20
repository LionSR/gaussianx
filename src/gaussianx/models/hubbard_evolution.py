r"""Real-time Hartree–Fock–Bogoliubov evolution for the Hubbard model.

Two reductions follow from symmetries of the Hamiltonian and initial state.
At half filling the uniform paired and Néel solutions reduce to Anderson
pseudospins. A trap breaks translation invariance but still allows the
$(c_\downarrow,c_\uparrow^\dagger)$ block when the initial state commutes
with the spin imbalance. Neither reduction imposes a ground-state condition
during the dynamics.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from ..geometry.tangent import symmetric_function
from ..observable.mean_field import thermal_gap


class UniformRamp(NamedTuple):
    r"""Total energy, pairing per mode, and maximal pseudospin length error."""

    energy: Array
    pairing: Array
    length_error: Array


@partial(jax.jit, static_argnames=("substeps",))
def half_filled_ramp(
    eps: Array, interaction: Array, duration: float | Array, *, substeps: int = 1
) -> UniformRamp:
    r"""Evolve a half-filled paired or Néel state along a piecewise linear ramp.

    `eps` contains all one-particle energies of a bipartite lattice. Each
    energy $\varepsilon$ must occur together with $-\varepsilon$. The
    initial interaction must be nonzero. Its sign chooses the uniform
    paired state (negative) or the collinear Néel state (positive). The
    latter maps to the former by a particle–hole transformation on one
    spin, which reverses the interaction and leaves the shifted energy
    unchanged. The reported pairing of that number-conserving state is zero.

    Tabulate the interaction at equally spaced times including both ends
    of `duration`. In the paired frame, $r_x$ is even in $\varepsilon$
    and $r_y,r_z$ are odd. Thus the mean of $r_y$ vanishes and

    $$
    \dot r_k=2(\Delta,0,\varepsilon_k)\times r_k,\qquad
    \Delta=-\tfrac12 u(t)\langle r_x\rangle .
    $$

    Evolve the positive representatives with fourth-order Runge–Kutta.
    The energy includes $u(n_\uparrow-1/2)(n_\downarrow-1/2)$ and the
    pairing is $\langle r_x^2+r_y^2\rangle/2$ in the paired branch.
    Compare successive step sizes as well as the spin lengths.
    """
    if interaction.ndim != 1 or len(interaction) < 2 or substeps < 1:
        raise ValueError("Expected a time grid and a positive substep count.")
    e = jnp.abs(jnp.ravel(eps))
    paired = interaction[0] < 0
    u = jnp.where(paired, interaction, -interaction).astype(e.dtype)
    gap = thermal_gap(e, -u[0] / 2)
    norm = jnp.hypot(e, gap)
    initial = jnp.stack([gap / norm, jnp.zeros_like(e), e / norm])
    dt = duration / ((len(u) - 1) * substeps)

    def rhs(spin, t, start, slope):
        x, y, z = spin
        delta = -0.5 * (start + t * slope) * x.mean()
        return 2 * jnp.stack([-e * y, e * x - delta * z, delta * y])

    def step(state, i):
        r, _ = state
        a, b = i // substeps, i % substeps
        left = u[a] + (u[a + 1] - u[a]) * (b / substeps)
        inc = (u[a + 1] - u[a]) / substeps
        spin = dynamics.rk4_step_t(rhs, r, 0.0, dt, left, inc / dt)
        return spin, left + inc

    def observe(state):
        (x, y, z), g = state
        energy = -jnp.dot(e, z) + e.size * g * x.mean() ** 2 / 4
        pairing = jnp.where(paired, 0.5 * jnp.mean(x * x + y * y), 0.0)
        error = jnp.max(abs(x * x + y * y + z * z - 1))
        return UniformRamp(energy, pairing, error)

    indices = jnp.arange((len(u) - 1) * substeps).reshape(-1, substeps)
    _, path = dynamics.record_steps(step, (initial, u[0]), indices, observe)
    return path


def _local_rotation(block, phase, action):
    r"""Exact local propagator for the integrated on-site fields.

    Write $R_i$ for the $2\times 2$ on-site covariance in the spin block.
    After removing $(v_i+u/2)\sigma_z$ by a rotation, the remaining field
    $u[(\mathrm{tr}R_i-1/2)I-R_i]$ commutes with $R_i$. This gives a
    constant generator in the rotating frame even when $u$ varies in time.
    """
    V = block.shape[-1] // 2
    i = jnp.arange(V)
    a, d = block[i, i].real, block[V + i, V + i].real
    b = block[i, V + i]
    z = (a - d) / 2
    r2 = z * z + b.real**2 + b.imag**2
    angle2 = action**2 * r2
    small = angle2 < 1e-8
    t = jnp.sqrt(jnp.where(small, 1.0, angle2))
    w = 1j * action * jnp.where(small, 1 - angle2 / 6, jnp.sin(t) / t)
    c = jnp.where(small, 1 - angle2 / 2, jnp.cos(t))
    common = action * (a + d - 1) / 2
    p, q = jnp.exp(-1j * (common + phase)), jnp.exp(-1j * (common - phase))
    return jnp.stack(
        [p * (c + w * z), p * w * b, q * w * b.conj(), q * (c - w * z)]
    ).reshape(2, 2, V)


def _onsite_step(block, phase, action):
    V = block.shape[-1] // 2
    R = _local_rotation(block, phase, action)

    def rotate(X):
        a, b = X[:V], X[V:]
        return jnp.concatenate(
            [
                R[0, 0, :, None] * a + R[0, 1, :, None] * b,
                R[1, 0, :, None] * a + R[1, 1, :, None] * b,
            ]
        )

    return rotate(rotate(block).conj().T).conj().T


class SpinBlockRamp(NamedTuple):
    r"""Trajectory with unshifted total energy, pairing and particle number."""

    energy: Array
    pairing: Array
    particles: Array
    final_block: Array


@partial(jax.jit, static_argnames=("substeps", "order"))
def spin_block_ramp(
    block: Array,
    hopping: Array,
    potentials: Array,
    interaction: Array,
    duration: float | Array,
    *,
    substeps: int = 1,
    order: int = 4,
) -> SpinBlockRamp:
    r"""Evolve the spin block of a Hubbard Gaussian under a linear drive.

    The time-independent hopping $h$ has shape $(V,V)$. The potentials
    $v_i(t)$ and uniform couplings $u(t)$ have shapes $(K,V)$ and $(K,)$,
    including both endpoints of `duration`. Interpolate linearly on each
    of the $K-1$ equal intervals. Use `FermionGaussian.spin_block` for the
    initial condition, which must commute with the spin imbalance.

    A symmetric step alternates half a hopping step, the exact on-site
    evolution and half a hopping step. The fourth-order composition uses
    the coefficients $w,1-2w,w$ with $w=1/(2-2^{1/3})$. Each subflow is
    unitary, so the spectrum of the input covariance is preserved for
    both pure and mixed inputs. The hopping propagator is evaluated as
    a matrix function. Its first derivative with respect to the Hermitian
    hopping remains regular at repeated eigenvalues.

    Return the total energy of $h+\mathrm{diag}(v)$ with the unshifted
    interaction $u\sum_i n_{i\uparrow}n_{i\downarrow}$, the pairing
    $2\Vert R_{12}\Vert_F^2/V$, the total particle number and the last
    spin block. The drive can change the energy.
    """
    n = hopping.shape[0]
    if hopping.shape != (n, n) or block.shape != (2 * n, 2 * n):
        raise ValueError("Incompatible hopping and spin block.")
    if (
        interaction.ndim != 1
        or len(interaction) < 2
        or potentials.shape != (len(interaction), n)
    ):
        raise ValueError("Use one interaction and V potentials per time.")
    if order not in (2, 4) or substeps < 1:
        raise ValueError("Use order 2 or 4 and a positive number of substeps.")
    dtype = jnp.result_type(block, hopping, potentials, interaction, 1j)
    G = block.astype(dtype)
    K = len(interaction) - 1
    dt = duration / (K * substeps)
    w = 1 / (2 - 2 ** (1 / 3))
    weights = jnp.array([w, 1 - 2 * w, w] if order == 4 else [1.0], G.real.dtype)
    offsets = jnp.cumsum(weights) - weights / 2

    def phase(energy, time):
        return jnp.exp(-1j * time * energy)

    def half(weight):
        _, a = symmetric_function(phase, hopping, weight * dt / 2)
        return jax.scipy.linalg.block_diag(a, a.conj())

    propagators = jax.vmap(half)(weights)
    fields = jnp.column_stack([interaction, potentials]).astype(G.real.dtype)

    def step(state, i):
        block, _ = state
        a, b = i // substeps, i % substeps
        inc = (fields[a + 1] - fields[a]) / substeps
        start = fields[a] + inc * b

        def stage(R, args):
            weight, offset, U = args
            f = weight * dt * (start + inc * offset)
            R = U @ R @ U.conj().T
            R = _onsite_step(R, f[1:] + f[0] / 2, f[0])
            return U @ R @ U.conj().T, None

        result, _ = jax.lax.scan(stage, block, (weights, offsets, propagators))
        return (result + result.conj().T) / 2, start + inc

    def observe(state):
        R, f = state
        P = jnp.eye(n, dtype=dtype) - R[:n, :n].T
        Q = R[n:, n:]
        F = R[:n, n:]
        density = jnp.diag(P + Q).real
        d = jnp.diag(P).real * jnp.diag(Q).real + abs(jnp.diag(F)) ** 2
        E = jnp.sum(hopping * (P + Q)).real + jnp.dot(f[1:], density) + f[0] * d.sum()
        return E, 2 * jnp.sum(abs(F) ** 2) / n, density.sum()

    indices = jnp.arange(K * substeps).reshape(K, substeps)
    (last, _), samples = dynamics.record_steps(step, (G, fields[0]), indices, observe)
    return SpinBlockRamp(*samples, last)
