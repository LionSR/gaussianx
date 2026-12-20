r"""Convex mixtures of Gaussian states (`GaussianMixture`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from .._base import _EnergyState
from .branches import _pairwise_batched, _stack_branches
from .kets import branch_overlap


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class GaussianMixture(_EnergyState):
    r"""Convex mixture of pure Gaussian states $\rho = \sum_{a=1}^M p_a |\psi_a\rangle\langle\psi_a|$.

    Stores unconstrained real `logits` of shape `(M,)` mapped to convex probabilities
    $p = \mathrm{softmax}(\mathrm{logits})$, paired with a batched PyTree `branches`
    (leading axis `M`).
    """

    logits: Array
    branches: Any
    _retract_ode_stages = False
    _uses_transition_contraction = True

    @classmethod
    def from_weights(cls, weights: Array, branches: Any) -> GaussianMixture:
        r"""Construct a `GaussianMixture` from nonnegative weights (normalized via softmax of log-weights)."""
        w = jnp.asarray(weights)
        if jnp.iscomplexobj(w):
            w = w.real
        floor = jnp.asarray(1.0e-300 if w.dtype == jnp.float64 else 1.0e-30, dtype=w.dtype)
        logits = jnp.log(jnp.maximum(w, floor))
        batched = _stack_branches(branches) if isinstance(branches, (list, tuple)) else branches
        return cls(logits=logits, branches=batched)

    @property
    def sector(self) -> Any:
        return getattr(self.branches, "sector", None)

    @property
    def n_branches(self) -> int:
        r"""Number of mixture components $M$."""
        return int(self.logits.shape[0])

    @property
    def probabilities(self) -> Array:
        r"""Normalized convex probabilities $p_a = \mathrm{softmax}(\mathrm{logits})_a$."""
        return jax.nn.softmax(self.logits)

    def branch(self, idx: int | Array) -> Any:
        r"""Return the single branch PyTree sliced at index `idx`."""
        return jax.tree.map(lambda x: x[idx], self.branches)

    def gram_matrix(self, chunk_size: int | None = None) -> Array:
        r"""Return the `(M, M)` Hermitian overlap Gram matrix $S_{ab} = \langle a | b \rangle$."""
        S = _pairwise_batched(branch_overlap, self.branches, chunk_size=chunk_size, hermitian=True)
        return 0.5 * (S + S.conj().mT)

    def entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact von Neumann entropy $-\mathrm{Tr}(\rho \log \rho) = -\mathrm{Tr}(G \log G)$ in nats.

        Uses the exact nonzero spectral equivalence between $\rho = A A^\dagger$ and
        the $M \times M$ weighted Gram matrix $G_{ab} = \sqrt{p_a p_b}\, S_{ab}$,
        clipping eigenvalues at $10^{-15}$ for NaN-free automatic differentiation.
        """
        p = self.probabilities
        sp = jnp.sqrt(p)
        S = self.gram_matrix(chunk_size=chunk_size)
        G = (sp[:, None] * sp[None, :]) * S
        G = 0.5 * (G + G.conj().mT)
        evals = jnp.linalg.eigvalsh(G)
        cut = jnp.asarray(1.0e-15, dtype=evals.dtype)
        safe = jnp.maximum(evals, cut)
        return -jnp.sum(jnp.where(evals > cut, evals * jnp.log(safe), jnp.zeros_like(evals)))

    def renyi2_entropy(self, chunk_size: int | None = None) -> Array:
        r"""Exact Rényi-2 entropy $-\log \mathrm{Tr}(\rho^2) = -\log\sum_{a,b} p_a p_b |S_{ab}|^2$ in nats."""
        p = self.probabilities
        S = self.gram_matrix(chunk_size=chunk_size)
        abs2_S = S.real * S.real + S.imag * S.imag
        purity = jnp.sum(jnp.outer(p, p) * abs2_S)
        floor = jnp.asarray(1.0e-300 if purity.dtype == jnp.float64 else 1.0e-30, dtype=purity.dtype)
        return -jnp.log(jnp.maximum(purity, floor))

    def is_pure(self) -> Array:
        return jnp.asarray(False)

    def is_mixed_interior(self) -> Array:
        return jnp.asarray(self.n_branches > 1)

    def retract(self) -> GaussianMixture:
        r"""Shift-normalize softmax logits and retract branches onto their pure manifold."""
        logits = (self.logits - jnp.max(self.logits)).astype(self.logits.dtype)
        return GaussianMixture(logits=logits, branches=self.branches.retract())

    def retract_step(self, tangent: GaussianMixture, step: float | Array) -> GaussianMixture:
        r"""Advance shift-normalized logits and retract branches along `tangent` by `step`."""
        nl = (self.logits + step * tangent.logits).astype(self.logits.dtype)
        nl = nl - jnp.max(nl)
        nb = self.branches.retract_step(tangent.branches, step)
        return GaussianMixture(logits=nl, branches=nb)

    def riemannian_grad(self, euc_grad: GaussianMixture) -> GaussianMixture:
        r"""Sum-zero softmax logit gradient paired with branch Riemannian gradient."""
        g_l = jnp.real(euc_grad.logits).astype(self.logits.dtype)
        g_l = g_l - jnp.mean(g_l)
        return GaussianMixture(
            logits=g_l, branches=self.branches.riemannian_grad(euc_grad.branches)
        )

    def perturb(self, key: Array, scale: float = 0.25) -> GaussianMixture:
        r"""Perturb logits and branches while staying on the branch manifold."""
        kl, kb = jax.random.split(key)
        dl = jax.random.normal(kl, self.logits.shape, dtype=self.logits.dtype) * scale
        nl = self.logits + dl
        return GaussianMixture(
            logits=(nl - jnp.max(nl)).astype(self.logits.dtype),
            branches=self.branches.perturb(kb, scale=scale),
        )
