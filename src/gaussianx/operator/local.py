r"""Operators acting on a sampled register, evaluated from the reduced kernel of a state.

For a state with kernel $K(x,y)$ the local value is
$O_\mathrm{loc}(x)=\sum_y\langle x|O|y\rangle K(y,x)/K(x,x)$, whose mean over $K(x,x)$ is
$\mathrm{tr}(O\rho)$. `Connected` and `Hopping` use `gaussianx.vqs.conditional.kernel_ratio`,
`Kinetic` uses `log_kernel(x, y)`, `Diagonal` uses `moments(x, y)`, and `Dressed` uses
`transition(x, y)`, with `log_kernel(x, x)` and the control register if it moves $x$.
`gaussianx.vqs.conditional.Conditional` provides all of these.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian.fock_slater import single_hop_sign
from ..geometry import forward_laplacian
from ..vqs.conditional import Between, is_pure, kernel_ratio

__all__ = ["Connected", "Diagonal", "Dressed", "Hopping", "Kinetic", "Weight", "energy_gradient", "local_value", "objective"]


def _operator(cls):
    """Register an immutable PyTree whose array fields are couplings."""
    return jax.tree_util.register_dataclass(dataclass(frozen=True, eq=False)(cls))


@_operator
class Diagonal:
    r"""Operator $\sum_x|x\rangle\langle x|\otimes O_t(x)$ given by `value(x, moments)`."""

    value: Callable[[Array, dict[str, Array]], Array] = field(metadata={"static": True})
    hermitian: bool = field(default=False, metadata={"static": True})
    """Set this if `value` is that of a Hermitian operator and linear in the moments, without `.real`, `conj` or
    `abs`, so that both directions of a hop are written out. `energy_gradient` is then faster and less noisy."""

    def local(self, state: Any, x: Array) -> Array:
        """Local value at `x`."""
        return self.value(x, state.moments(x, x))


def _connected_value(state: Any, x: Any, ys: Any, elements: Array) -> Array:
    return jnp.sum(elements * jax.vmap(lambda y: kernel_ratio(state, y, x))(ys))


@_operator
class Connected:
    r"""Operator given by `rule(couplings, x)`, which returns the configurations $y$ and the elements $\langle x|O|y\rangle$.

    The configurations have one leading axis. This covers spin flips and exchanges, and jumps
    that depend on continuous coordinates.
    """

    couplings: Any
    rule: Callable[[Any, Any], tuple[Any, Array]] = field(metadata={"static": True})

    def connected(self, x: Any) -> tuple[Any, Array]:
        r"""Configurations $y$ and elements $\langle x|O|y\rangle$."""
        return self.rule(self.couplings, x)

    def local(self, state: Any, x: Any) -> Array:
        """Local value at `x`."""
        return _connected_value(state, x, *self.connected(x))


@_operator
class Hopping:
    r"""$\sum_{ij}t_{ij}c_i^\dagger c_j$ of control fermions, over the pairs `bonds` of modes $i\ne j$."""

    amplitudes: Array
    bonds: Array

    def connected(self, x: Array) -> tuple[Array, Array]:
        r"""Configurations $y$ and elements $\langle x|O|y\rangle$, one per bond; blocked bonds give $y=x$ and zero."""
        occupied = x.astype(bool)

        def bond(t, ij):
            i, j = ij
            allowed = occupied[i] & ~occupied[j]
            y = jnp.where(allowed, x.at[i].set(0).at[j].set(1), x)
            return y, jnp.where(allowed, t * single_hop_sign(x, i, j), 0)

        return jax.vmap(bond)(self.amplitudes, self.bonds)

    def local(self, state: Any, x: Array) -> Array:
        """Local value at `x`."""
        return _connected_value(state, x, *self.connected(x))


@_operator
class Weight:
    r"""Control factors $w_\alpha(x)$ that leave $x$ unchanged, one per term, for use in `Dressed`."""

    value: Callable[[Array], Array] = field(metadata={"static": True})

    def connected(self, x: Array) -> tuple[None, Array]:
        """`None` marks that every term stays at `x`."""
        return None, self.value(x)


@_operator
class Dressed:
    r"""$\sum_\alpha A_\alpha\otimes L_{\alpha1}\cdots L_{\alpha k}$ with $A_\alpha$ on the control and linear forms on the target.

    `control` provides `connected(x)`: `Hopping`, `Weight`, or any other sparse operator.
    `rows` has shape `(terms, k, 2N)` in $C=(c,c^\dagger)$ or $R=(x,p)$, or is a tuple of such
    arrays for a `Product` target. All control operators stand left of the target ones.
    Terms that keep $x$ share one covariance; terms that move $x$ use a bordered
    Pfaffian each, which is finite where the two target states are orthogonal.
    """

    control: Any
    rows: Any

    def local(self, state: Any, x: Array) -> Array:
        """Local value at `x`."""
        ys, amplitudes = self.control.connected(x)
        if ys is None:
            return jnp.sum(amplitudes * state.transition(x, x).moments(self.rows))
        norm = state.log_kernel(x, x) - state.control.log_kernel(x, x)

        def term(amplitude, y, rows):
            value, scale = state.transition(y, x).product(rows)
            return amplitude * value * kernel_ratio(state.control, y, x) * jnp.exp(scale - norm)

        return jnp.sum(jax.vmap(term)(amplitudes, ys, self.rows))


@_operator
class Kinetic:
    r"""$-\sum_a w_a\,\nabla_a^2$ on a continuous register, for example the electric energy.

    $\nabla_af(x)=\frac{d}{d\epsilon}f(\mathrm{move}(x,\epsilon e_a))|_0$ with one weight per direction
    $e_a$. The default moves along the coordinates of an array. On a group manifold `move`
    multiplies the links by $\exp(i\epsilon_aT_a)$, and equal weights give the Casimir operator.

    By default the derivatives of every intermediate result along all directions are stored at once. `batch` limits the
    number of directions that are treated together. This saves memory and gives the same value up to roundoff.
    """

    weights: Array
    move: Callable[[Array, Array], Array] = field(default=jnp.add, metadata={"static": True})
    batch: int | None = field(default=None, metadata={"static": True})
    hermitian: ClassVar[bool] = True

    @eqx.filter_jit  # otherwise the loop over the batches is compiled at every call
    def local(self, state: Any, x: Array) -> Array:
        """Local value at `x`."""
        weights = self.weights.ravel()
        size = weights.size

        def log_kernel(step):
            return state.log_kernel(self.move(x, step.reshape(self.weights.shape)), x) + 0j

        def along(f, w):
            _, slope, curvature = forward_laplacian(f, jnp.zeros_like(w), w)
            return curvature + jnp.sum(w * slope**2)

        if self.batch is None or self.batch >= size:
            return -along(log_kernel, weights)
        # Rows of zeros fill the last batch and add nothing.
        count = -(-size // self.batch)
        fill = count * self.batch - size
        directions = jnp.eye(size + fill, size, dtype=weights.dtype).reshape(count, self.batch, size)
        w = jnp.pad(weights, (0, fill)).reshape(count, self.batch)

        # Without the checkpoint, a derivative of the value would store the intermediate results of all batches.
        @jax.checkpoint
        def part(v):
            rows, w = v
            return along(lambda e: log_kernel(e @ rows), w)

        return -jnp.sum(jax.lax.map(part, (directions, w)))


def local_value(operators: tuple, state: Any, x: Array) -> Array:
    """Sum of the local values of `operators` for a batch of configurations."""
    return jax.vmap(lambda z: sum(op.local(state, z) for op in operators))(x)


def objective(state: Any, operators: tuple, x: Array, T: float = 0.0, weights: Array | None = None) -> Array:
    r"""Energy, or free energy $E-TS$, whose derivative is the variational one.

    `x` are samples of $K(x,x)$ for the current parameters, or, with `weights`
    proportional to $K(x,x)$, all configurations of a small system. The value is the
    sample mean; under `jax.grad` the change of the distribution is included. $S$ is
    the entropy of the reference, so $T>0$ requires a unitary $D(x)$.
    """
    values = local_value(operators, state, x).real
    log_p = jax.vmap(state.log_probability)(x)
    if weights is None:
        weights = jnp.full(len(log_p), 1 / len(log_p))
    weights = jax.lax.stop_gradient(weights / jnp.sum(weights))
    mean = jax.lax.stop_gradient(weights @ values)
    score = log_p - jax.lax.stop_gradient(log_p)
    energy = weights @ values + weights @ (jax.lax.stop_gradient(values) * score) - mean * (weights @ score)
    return energy - T * state.entropy()


@partial(jax.jit, static_argnames="chunk")
def energy_gradient(state: Any, operators: tuple, x: Any, T: float = 0.0, chunk: int | None = None) -> tuple[Array, Any]:
    r"""Local values, and the gradient of E - TS from equally weighted samples, `chunk` of them at a time.

    The result is that of `jax.grad(objective)` for any `chunk`. If the state is pure and every operator has
    `hermitian = True`, only the bra of $\langle\Psi|H|\Psi\rangle$ is differentiated. The mean is the same, the noise
    vanishes in an eigenstate, and derivatives in $x$, such as those of `Kinetic`, are not differentiated again.
    Such an operator receives the state as a `gaussianx.vqs.conditional.Between`, where it must be linear in the kernel.
    """
    n = len(jax.tree.leaves(x)[0])
    chunk = n if chunk is None else chunk
    if n % chunk:
        raise ValueError(f"`chunk` = {chunk} must divide the number of samples, {n}.")
    one_sided = is_pure(state) and all(getattr(op, "hermitian", False) for op in operators)

    def total(moved, z):
        """Sums whose derivatives in `moved` at `state` are those of the energy and of the score."""
        if one_sided:
            between = Between(moved, state)
            values = local_value(operators, between, z)
            # Only the bra changes, so the derivative of the energy is twice the real part of this one.
            log_p = 2 * jax.vmap(between.log_kernel)(z, z)
            weighted = (2 * values + jax.lax.stop_gradient(values) * log_p).real
            log_p = log_p.real.astype(values.real.dtype)
        else:
            values = local_value(operators, moved, z)
            log_p = jax.vmap(moved.log_probability)(z).astype(values.real.dtype)
            weighted = values.real + jax.lax.stop_gradient(values.real) * log_p
        return (jnp.sum(weighted) / n, jnp.sum(log_p) / n), values

    def add(sums, z):
        _, pull, values = jax.vjp(lambda s: total(s, z), state, has_aux=True)
        one, zero = jnp.ones((), values.real.dtype), jnp.zeros((), values.real.dtype)
        return jax.tree.map(jnp.add, sums, (pull((one, zero))[0], pull((zero, one))[0])), values

    empty = jax.tree.map(jnp.zeros_like, state)
    batches = jax.tree.map(lambda v: v.reshape(n // chunk, chunk, *v.shape[1:]), x)
    (first, score), values = jax.lax.scan(add, (empty, empty), batches)
    values = values.ravel()
    entropy = jax.grad(lambda s: s.entropy())(state)
    mean = jnp.mean(values.real)
    return values, jax.tree.map(lambda a, b, s: a - mean * b - T * s, first, score, entropy)
