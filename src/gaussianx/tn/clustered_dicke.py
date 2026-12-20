r"""One-mode TD-NGSMPS in the symmetric basis of each spin cluster.

The chart is the longitudinal version of the conditional Weyl ansatz in
the spin_boson module. For a short chain, merge all spin sites during
a TDVP update and split back into a Quimb MPS. Work space scales as a product
of cluster dimensions, so this is not a many-cluster algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple
from functools import partial
import math

import jax
from jax import Array, lax
import jax.numpy as jnp
import numpy as np

from ..dynamics import rk4_step
from .mpo_builder import _require_quimb


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ClusteredDickeState:
    r"""Merged spin center and coefficients of $D(d+\ell Z)S|0\rangle$.

    The displacement is $(x+ip)/2$; $Z_j=2S_j^z$. The squeezed vacuum
    obeys $(a-\zeta a^\dagger)S|0\rangle=0$, so purity is automatic.
    """

    spin: Array
    affine: Array
    zeta: Array


def _basis(sizes):
    dims = tuple(n + 1 for n in sizes)
    indices = np.indices(dims).reshape(len(dims), -1).T
    z = np.asarray(sizes) - 2 * indices
    design = jnp.asarray(np.column_stack((np.ones(len(z)), z)))
    # <k|S+|k+1>, with zeros at the cyclic boundaries of each axis.
    ladder = jnp.asarray(np.sqrt((indices + 1) * (np.asarray(sizes) - indices)).T)
    strides = tuple(math.prod(dims[j + 1 :]) for j in range(len(dims)))
    return design, ladder, strides


def _overlap(alpha, delta, zeta):
    r"""Return the Weyl overlap and displacement in the squeezed frame."""
    beta = (delta - zeta * delta.conj()) / jnp.sqrt(1 - abs(zeta) ** 2)
    return jnp.exp(1j * (alpha.conj() * delta).imag - 0.5 * abs(beta) ** 2), beta


def _midpoint_echo(state, samples: int, advance_first, advance_second, measure):
    """Sample `samples` midpoint echoes reusing first-half prefixes via `lax.scan`."""
    def endpoint(prefix, i):
        prefix = lax.cond(i > 0, advance_first, lambda y: y, prefix)
        final = lax.fori_loop(0, i, lambda _, y: advance_second(y), prefix)
        return prefix, measure(final)

    return lax.scan(endpoint, state, jnp.arange(samples))[1]


def _rhs(state, drive, field, omega, design, ladder, strides):
    r"""Project onto the vacuum, one- and two-quantum horizontal tangents."""
    c, lam, zeta = state.spin, state.affine, state.zeta
    alpha = design @ lam
    prob = abs(c) ** 2
    hop = jnp.zeros_like(c)
    one = jnp.zeros_like(c)
    two = 0j
    for j, stride in enumerate(strides):
        overlap, beta = _overlap(alpha, -2 * lam[j + 1], zeta)
        link = field * ladder[j] * overlap
        up = link * jnp.roll(c, -stride)
        down = jnp.roll(link.conj() * c, stride)
        hop += up + down
        one += beta * (up - down)
        two += beta**2 * jnp.vdot(c, up + down).real

    # Weighted fit of the conditional displacement velocity. The affine
    # oscillator force lies exactly in this subspace. Only spin flips need
    # projecting; undo the Bogoliubov transform after projection.
    gram = design.T @ (prob[:, None] * design)
    source = design.T @ (c.conj() * one)
    # At a spin pole the affine columns are dependent. A fixed double-
    # precision ridge rounds to zero in float32; resolve the local scale.
    ridge = jnp.maximum(1e-11, 8 * jnp.finfo(gram.dtype).eps * jnp.diag(gram))
    h = jnp.linalg.solve(gram + jnp.diag(ridge), source)
    dz = -1j * (2 * omega * zeta + (1 - abs(zeta) ** 2) * two / prob.sum())
    dl = -1j * (
        omega * lam + drive + (h - zeta * h.conj()) / jnp.sqrt(1 - abs(zeta) ** 2)
    )
    # -i D† dD contributes Im(alpha* dalpha). Remove a common scalar
    # phase, including the spin-independent squeeze connection.
    diag = (
        omega * abs(alpha) ** 2 + (alpha.conj() * (design @ (2 * drive - 1j * dl))).real
    )
    action = diag * c + hop
    dc = -1j * (action - c * jnp.vdot(c, action).real / prob.sum())
    return ClusteredDickeState(dc, dl, dz)


def _measure(state, design, ladder, strides, sizes):
    r"""Dressed magnetization and total spin, including intercluster exchange."""
    c, lam, zeta = state.spin, state.affine, state.zeta
    alpha = design @ lam
    z = design[:, 1:]
    prob = abs(c) ** 2
    total_z = z.sum(axis=1)
    s2 = sum(n * (n + 2) for n in sizes) + prob @ (total_z**2 - (z**2).sum(axis=1))
    plus = []
    for j, stride in enumerate(strides):
        overlap, _ = _overlap(alpha, -2 * lam[j + 1], zeta)
        plus.append(jnp.vdot(c, ladder[j] * overlap * jnp.roll(c, -stride)))
        for k in range(j):
            delta = 2 * (lam[k + 1] - lam[j + 1])
            overlap, _ = _overlap(alpha, delta, zeta)
            exchange = ladder[j] * jnp.roll(ladder[k], strides[k])
            s2 += (
                8
                * jnp.vdot(
                    c, exchange * overlap * jnp.roll(c, strides[k] - stride)
                ).real
            )
    n = sum(sizes)
    plus = jnp.stack(plus)
    moments = jnp.stack([2 * plus.real, 2 * plus.imag, prob @ z], axis=-1)
    photons = prob @ abs(alpha) ** 2 + abs(zeta) ** 2 / (1 - abs(zeta) ** 2)
    return ClusteredDickeObservables(
        moments.sum(axis=0) / n,
        moments / jnp.asarray(sizes)[:, None],
        s2 / (n * (n + 2)),
        photons,
    )


class ClusteredDickeObservables(NamedTuple):
    r"""Per-ion Pauli vectors (global and per cluster), normalized spin and mode number.

    The final axis of each Pauli vector is ordered X, Y, Z. The normalization
    of total spin is $4\langle S^2\rangle/[N(N+2)]$, not a sector probability.
    """

    pauli: Array
    cluster_pauli: Array
    spin_squared: Array
    photons: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ClusteredDicke:
    r"""A shared oscillator coupled to permutation-symmetric spin groups.

    $$
    H=\omega a^\dagger a + B\sum_j 2S_j^x + (a^\dagger F + \mathrm{h.c.}),
    \quad F=d+\sum_j f_j 2S_j^z.
    $$

    Parameters
    ----------
    sizes
        Static tuple of positive cluster populations. The merged spin center
        has dimension $\prod_j(N_j+1)$ even at small MPS bond dimension.
    force
        Complex creation coefficients $f_j$ of shape (clusters,). Include
        any desired size normalization here.
    omega, transverse
        Signed mode frequency and real field $B$ multiplying Pauli X.
    drive
        Independent complex force $d$. All coefficients are angular frequencies.
    """

    sizes: tuple[int, ...] = field(metadata={"static": True})
    force: Array
    omega: Array
    transverse: Array
    drive: Array = 0j

    def product_state(
        self,
        phase: Array = 0.0,
        *,
        polar: Array = math.pi / 2,
        displacement: Array = 0j,
    ) -> ClusteredDickeState:
        r"""Prepare spin coherent states and a coherent oscillator.

        Each local spinor is $(\cos(\theta/2),e^{i\varphi}\sin(\theta/2))$.
        Both angles can be scalars or vectors with one entry per cluster.
        """
        self._validate()
        theta, phi = (
            jnp.broadcast_to(jnp.asarray(x), (len(self.sizes),)) for x in (polar, phase)
        )
        c = jnp.ones(1, dtype=jnp.result_type(theta, phi, displacement, 1j))
        for j, n in enumerate(self.sizes):
            k = jnp.arange(n + 1)
            binomial = jnp.asarray([math.sqrt(math.comb(n, i)) for i in range(n + 1)])
            local = (
                binomial
                * jnp.cos(theta[j] / 2) ** (n - k)
                * (jnp.exp(1j * phi[j]) * jnp.sin(theta[j] / 2)) ** k
            )
            c = jnp.kron(c, local)
        affine = jnp.zeros(len(self.sizes) + 1, c.dtype).at[0].set(displacement)
        return ClusteredDickeState(
            c / jnp.linalg.norm(c), affine, jnp.zeros((), c.dtype)
        )

    def _validate(self, state=None):
        if (
            not isinstance(self.sizes, tuple)
            or not self.sizes
            or any(not isinstance(n, int) or n < 1 for n in self.sizes)
        ):
            raise ValueError("sizes must be a nonempty tuple of positive integers")
        if jnp.shape(self.force) != (len(self.sizes),) or any(
            jnp.shape(x) for x in (self.omega, self.transverse, self.drive)
        ):
            raise ValueError(
                "Expected one force per cluster and scalar omega, transverse and drive"
            )
        if state is not None and (
            state.spin.shape != (math.prod(n + 1 for n in self.sizes),)
            or state.affine.shape != (len(self.sizes) + 1,)
            or state.zeta.shape != ()
        ):
            raise ValueError("State dimensions do not match cluster sizes")

    def spin_mps(self, state: ClusteredDickeState, *, max_bond: int | None = None):
        r"""Split the reference spin center into a Quimb MPS.

        Site $j$ has local indices $k=0,\ldots,N_j$ counting down spins.
        A truncated result is not renormalized. Use measure for observables
        dressed by the oscillator rather than the bare MPS expectations.
        """
        self._validate(state)
        if max_bond is not None and max_bond < 1:
            raise ValueError("max_bond must be positive")
        qtn = _require_quimb()
        return qtn.MatrixProductState.from_dense(
            state.spin,
            dims=tuple(n + 1 for n in self.sizes),
            cutoff=0.0,
            max_bond=max_bond,
        )

    def measure(self, state: ClusteredDickeState) -> ClusteredDickeObservables:
        r"""Measure physical, not reference-frame, spin and mode observables."""
        self._validate(state)
        return _measure(state, *_basis(self.sizes), self.sizes)

    def energy(self, state: ClusteredDickeState) -> Array:
        r"""Total energy, with no oscillator zero point."""
        obs = self.measure(state)
        design, _, _ = _basis(self.sizes)
        alpha = design @ state.affine
        force = self.drive + design[:, 1:] @ jnp.asarray(self.force)
        return (
            self.omega * obs.photons
            + self.transverse * sum(self.sizes) * obs.pauli[0]
            + 2 * (abs(state.spin) ** 2 @ (alpha.conj() * force)).real
        )

    @partial(jax.jit, static_argnames=("steps", "max_bond", "blocks"))
    def evolve(
        self,
        state: ClusteredDickeState,
        duration: float,
        *,
        steps: int,
        max_bond: int,
        blocks: int = 1,
    ) -> ClusteredDickeState:
        r"""Advance a constant pulse, returning a restartable state up to global phase.

        Each of the equal blocks takes steps RK4 substeps, then truncates
        and normalizes a Quimb MPS. Increase both steps and max_bond to
        check convergence. Use float64 and resolve the fastest frequency;
        a nonfinite result or $|\zeta|\ge1$ indicates an unstable step.
        """
        self._validate(state)
        if min(steps, blocks, max_bond) < 1:
            raise ValueError("steps, blocks and max_bond must be positive")
        return lax.fori_loop(
            0,
            blocks,
            lambda _, y: self._block(y, duration / blocks, steps, max_bond, 1),
            state,
        )

    def _block(self, state, duration, steps, max_bond, sign):
        basis = _basis(self.sizes)
        drive = jnp.concatenate(
            (jnp.reshape(sign * self.drive, (1,)), jnp.asarray(self.force))
        )

        def step(_, y):
            return rk4_step(
                _rhs, y, duration / steps, drive, self.transverse, self.omega, *basis
            )

        y = lax.fori_loop(0, steps, step, state)
        c = y.spin
        if len(self.sizes) > 1:
            c = self.spin_mps(y, max_bond=max_bond).to_dense().reshape(-1)
        return ClusteredDickeState(c / jnp.linalg.norm(c), y.affine, y.zeta)

    @partial(jax.jit, static_argnames=("samples", "steps", "max_bond"))
    def echo(
        self,
        state: ClusteredDickeState,
        spacing: float,
        *,
        samples: int,
        steps: int,
        max_bond: int,
    ) -> ClusteredDickeObservables:
        r"""Sample separate midpoint echoes in the toggling frame.

        At each duration $i\,\mathrm{spacing}$ starting at zero, change only
        the sign of the independent drive halfway through. No readout pulse
        is applied. Use steps RK4 substeps and one MPS split per half-spacing.
        The leading axis of each output has length samples.
        """
        self._validate(state)
        if min(steps, samples, max_bond) < 1:
            raise ValueError("steps, samples and max_bond must be positive")

        # Reuse the prefix. Each endpoint needs its own second half.
        return _midpoint_echo(
            state,
            samples,
            lambda y: self._block(y, spacing / 2, steps, max_bond, 1),
            lambda y: self._block(y, spacing / 2, steps, max_bond, -1),
            self.measure,
        )
