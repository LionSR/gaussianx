"""Shared parameter and Riemannian manifold interface for variational states stored as native JAX PyTrees."""

from dataclasses import fields

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .geometry.manifolds import tree_frob_inner, wirtinger_to_euc


def gaussian_noise_like(arr: Array, key: Array, scale: float) -> Array:
    """Draw isotropic real or complex Gaussian noise matching `arr`'s shape and dtype."""
    rdtype = arr.real.dtype
    if jnp.iscomplexobj(arr):
        kr, ki = jax.random.split(key)
        noise = (
            jax.random.normal(kr, arr.shape, dtype=rdtype)
            + 1j * jax.random.normal(ki, arr.shape, dtype=rdtype)
        ) * (scale / jnp.sqrt(2.0))
        return noise.astype(arr.dtype)
    return (jax.random.normal(key, arr.shape, dtype=rdtype) * scale).astype(arr.dtype)


def needs_complex(H, *, real_time: bool = False) -> bool:
    """Whether a real state becomes complex when it evolves under `H` in real or in imaginary time."""
    return real_time or getattr(H, "complex_frame", False) or any(map(np.iscomplexobj, jax.tree.leaves(H)))


class VariationalState:
    """Base class for immutable variational states with named array leaves.

    Concrete states are registered JAX dataclasses without duplicate parameter
    storage. Class constants, static metadata fields, and absent optional modes
    (`None`) are excluded from the variational parameters. Provides the
    Layer-1 Riemannian manifold protocol (`retract`, `retract_step`,
    `riemannian_grad`, `tangent_inner`, `project_tangent`,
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
        return jax.tree.map(wirtinger_to_euc, self, euc_grad)

    def tangent_inner(self, u, v) -> Array:
        """Real Riemannian inner product $\\mathrm{Re}\\langle u, v \\rangle$ on $T_x M$."""
        return tree_frob_inner(u, v)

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
        perturbed = [
            (leaf + gaussian_noise_like(leaf, k, scale)).astype(leaf.dtype)
            for leaf, k in zip(leaves, keys, strict=True)
        ]
        cand = jax.tree.unflatten(treedef, perturbed)
        return cand.retract()
