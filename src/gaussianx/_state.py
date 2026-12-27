"""How variational states and transformations, stored as JAX PyTrees, move on their manifolds."""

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


class ManifoldPoint:
    """A PyTree of arrays that moves on a manifold. The defaults describe a flat space.

    Solvers and drivers use states and transformations through these methods. `minimizers.minimize` needs

    | | energy | free energy at the temperature `T` |
    |---|---|---|
    | first point | `energy_start` | `interior_start` |
    | coordinates | `tangent_chart` | `thermal_chart` |
    | residual | `riemannian_grad` | `thermal_residual` |
    """

    __slots__ = ()
    needs_retraction: bool = False
    _retract_ode_stages: bool = True

    def retract(self):
        """Project `self` back onto its manifold (default: identity)."""
        return self

    def retract_step(self, tangent, step):
        """Advance `self` along `tangent` by `step` and retract if `needs_retraction`."""
        moved = jax.tree.map(lambda y, dy: (y + step * dy).astype(y.dtype), self, tangent)
        return moved.retract() if self.needs_retraction else moved

    retract_step._is_default_retract_step = True

    def riemannian_grad(self, euc_grad):
        """Convert a JAX Wirtinger gradient `euc_grad` to the Riemannian gradient in $T_x M$."""
        return jax.tree.map(wirtinger_to_euc, self, euc_grad)

    def tangent_inner(self, u, v) -> Array:
        r"""Real Riemannian inner product $\mathrm{Re}\langle u, v \rangle$ on $T_x M$."""
        return tree_frob_inner(u, v)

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

    def interior_start(self):
        """Move `self` off the boundary of the mixed states, where the entropy has no finite derivative."""
        return self

    def energy_start(self):
        """First point of a minimization without a temperature.

        The objective can still contain an entropy, so the default is `interior_start`. A state whose `tangent_chart`
        keeps the spectrum of the density matrix refuses a mixed start instead.
        """
        return self.interior_start()

    def tangent_chart(self):
        """Coordinates around `self`: a function that maps a tangent to a point, and zero to `self`."""
        return lambda v: self.retract_step(v, 1.0)

    def thermal_chart(self):
        """Coordinates around `self` in which the entropy can change."""
        return self.tangent_chart()

    def thermal_residual(self, grad, T):
        """Tangent that vanishes at a minimum of $E - TS$, from the JAX gradient `grad` of $E - TS$."""
        return self.riemannian_grad(grad)


class Composite(ManifoldPoint):
    """A point whose fields are manifold points, or tuples of them, that move independently.

    Every operation acts on each of these parts by the method of the part, unless a subclass couples them.
    """

    __slots__ = ()

    def _flatten(self):
        """List the parts, and give the structure that holds them."""
        return jax.tree.flatten(self, is_leaf=lambda x: x is not self and isinstance(x, ManifoldPoint))

    @property
    def parts(self) -> list[ManifoldPoint]:
        """The parts in the order of the fields."""
        return self._flatten()[0]

    def _each(self, operation, *trees) -> list:
        """List `operation(part, ...)` for all parts, with the counterparts of the part in `trees`."""
        parts, structure = self._flatten()
        return [operation(*group) for group in zip(parts, *map(structure.flatten_up_to, trees), strict=True)]

    def _map(self, operation, *trees):
        """Replace every part by `operation(part, ...)`."""
        return self._flatten()[1].unflatten(self._each(operation, *trees))

    def _combine(self, charts):
        """Coordinates of the whole from the charts of the parts."""
        structure = self._flatten()[1]

        def point(v):
            tangents = structure.flatten_up_to(v)
            return structure.unflatten([chart(u) for chart, u in zip(charts, tangents, strict=True)])

        return point

    @property
    def needs_retraction(self) -> bool:
        return any(part.needs_retraction for part in self.parts)

    @property
    def _retract_ode_stages(self) -> bool:
        return any(part.needs_retraction and part._retract_ode_stages for part in self.parts)

    def retract(self):
        return self._map(lambda part: part.retract())

    def retract_step(self, tangent, step):
        return self._map(lambda part, v: part.retract_step(v, step), tangent)

    def riemannian_grad(self, euc_grad):
        return self._map(lambda part, g: part.riemannian_grad(g), euc_grad)

    def tangent_inner(self, u, v) -> Array:
        return sum(self._each(lambda part, a, b: part.tangent_inner(a, b), u, v))

    def perturb(self, key, scale: float = 0.25):
        parts, structure = self._flatten()
        keys = jax.random.split(key, len(parts))
        return structure.unflatten([part.perturb(k, scale=scale) for part, k in zip(parts, keys, strict=True)])

    def interior_start(self):
        return self._map(lambda part: part.interior_start())

    def energy_start(self):
        return self._map(lambda part: part.energy_start())

    def tangent_chart(self):
        return self._combine([part.tangent_chart() for part in self.parts])

    def thermal_chart(self):
        return self._combine([part.thermal_chart() for part in self.parts])

    def thermal_residual(self, grad, T):
        return self._map(lambda part, g: part.thermal_residual(g, T), grad)


class VariationalState(ManifoldPoint):
    """Base class for immutable variational states with named array leaves.

    Concrete states are registered JAX dataclasses without duplicate parameter
    storage. Class constants, static metadata fields, and absent optional modes
    (`None`) are excluded from the variational parameters. A state inherits the
    Euclidean defaults of the manifold methods, so that it works directly with
    Layer-3 solvers and drivers.
    """

    __slots__ = ()

    @property
    def parameters(self) -> dict[str, object]:
        """Map the names of the variational parameters to their arrays, without the copies of `dataclasses.asdict`."""
        return {
            f.name: value
            for f in fields(self)
            if not f.metadata.get("static")
            and (value := getattr(self, f.name)) is not None
        }

    @property
    def n_parameters(self) -> int:
        """Number of stored scalar entries, which can exceed the number of independent tangent directions."""
        return sum(x.size for x in jax.tree.leaves(self))

    def evolution_state(self, H, *, real_time: bool):
        """Return `self`, or its complex version if a real state cannot follow the evolution under `H`."""
        return self

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        """Project JAX gradient `euc_grad` onto an imaginary-time (descent) or real-time flow tangent."""
        if real_time:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement real-time tangent projection."
            )
        return jax.tree.map(lambda g: -g, self.riemannian_grad(euc_grad))
