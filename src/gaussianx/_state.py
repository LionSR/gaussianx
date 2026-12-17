"""Shared parameter and Riemannian manifold interface for variational states stored as native JAX PyTrees."""

from dataclasses import fields

import jax
import jax.numpy as jnp
from jax import Array


class VariationalState:
    """Base class for immutable variational states with named array leaves.

    Concrete states are registered JAX dataclasses without duplicate parameter
    storage. Class constants, static metadata fields, and absent optional modes
    (`None`) are excluded from the variational parameters. Provides the
    Layer-1 Riemannian manifold protocol (`retract`, `retract_step`,
    `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`,
    `perturb`) with Euclidean defaults so every variational state works
    directly with Layer-3 solvers and drivers.
    """

    __slots__ = ()
    needs_retraction: bool = False

    @property
    def parameters(self) -> dict[str, object]:
        """Return a shallow mapping of variational parameter names to array leaves without copying arrays (unlike `dataclasses.asdict`)."""
        return {
            f.name: value
            for f in fields(self)
            if not f.metadata.get("static")
            and (value := getattr(self, f.name)) is not None
        }

    @property
    def n_parameters(self) -> int:
        """Total number of stored scalar entries across all array leaves (which may exceed the number of independent tangent directions)."""
        return sum(x.size for x in jax.tree.leaves(self))

    def retract(self):
        """Project `self` back onto its variational manifold (default: identity)."""
        return self

    def retract_step(self, tangent, step):
        """Advance `self` along `tangent` by `step` and retract if `needs_retraction`."""
        moved = jax.tree.map(
            lambda y, dy: (y + step * dy).astype(y.dtype), self, tangent
        )
        return moved.retract() if self.needs_retraction else moved

    retract_step._is_default_retract_step = True

    def riemannian_grad(self, euc_grad):
        """Convert a JAX Wirtinger gradient `euc_grad` to the Riemannian gradient in $T_x M$."""
        return jax.tree.map(
            lambda x, g: (g.conj() if jnp.iscomplexobj(x) else jnp.real(g)).astype(
                x.dtype
            ),
            self,
            euc_grad,
        )

    def tangent_inner(self, u, v) -> Array:
        """Real Riemannian inner product $\\mathrm{Re}\\langle u, v \\rangle$ on $T_x M$."""
        lu = jax.tree.leaves(u)
        lv = jax.tree.leaves(v)
        if not lu:
            return jnp.asarray(0.0)
        return sum(
            jnp.real(jnp.sum(a.conj() * b)) for a, b in zip(lu, lv, strict=True)
        )

    def transport(self, tangent, to_state):
        """Vector transport of `tangent` from $T_{\\mathrm{self}} M$ to $T_{\\mathrm{to\\_state}} M$."""
        # Convert tangent to JAX Wirtinger convention before projecting via to_state.riemannian_grad.
        wirt = jax.tree.map(
            lambda x, t: (t.conj() if jnp.iscomplexobj(x) else jnp.real(t)).astype(
                x.dtype
            ),
            to_state,
            tangent,
        )
        return to_state.riemannian_grad(wirt)

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        """Project JAX gradient `euc_grad` onto an imaginary-time (descent) or real-time flow tangent."""
        if real_time:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement real-time tangent projection."
            )
        return jax.tree.map(lambda g: -g, self.riemannian_grad(euc_grad))

    def perturb(self, key, scale: float = 0.25):
        """Return a deterministic, manifold-retracted Gaussian perturbation of `self`."""
        leaves, treedef = jax.tree.flatten(self)
        if not leaves:
            return self
        keys = jax.random.split(key, len(leaves))
        perturbed = []
        for leaf, k in zip(leaves, keys, strict=True):
            if jnp.iscomplexobj(leaf):
                kr, ki = jax.random.split(k)
                rdtype = leaf.real.dtype
                noise = (
                    jax.random.normal(kr, leaf.shape, dtype=rdtype)
                    + 1j * jax.random.normal(ki, leaf.shape, dtype=rdtype)
                ) * (scale / jnp.sqrt(2.0))
            else:
                noise = jax.random.normal(k, leaf.shape, dtype=leaf.dtype) * scale
            perturbed.append(leaf + noise.astype(leaf.dtype))
        cand = jax.tree.unflatten(treedef, perturbed)
        return cand.retract()
