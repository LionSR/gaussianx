r"""States with one sampled register and one Gaussian register that is traced exactly.

A configuration $x$ of the control register, such as fermion occupations or gauge
angles, selects a Gaussian operation $D(x)$ on the target register:

$$
\rho=\sum_{xy}\rho_c(x,y)\,|x\rangle\langle y|\otimes D(x)\,\rho_t\,D(y)^\dagger .
$$

Everything follows from the kernel with the target traced out,
$K(x,y)=\rho_c(x,y)\,\mathrm{tr}[D(x)\rho_tD(y)^\dagger]$, and from the moments of the target
between $x$ and $y$. The configurations are distributed as $K(x,x)$, and

$$
\mathrm{tr}(O\rho)=\Big\langle\sum_y\langle x|O|y\rangle\,\frac{K(y,x)}{K(x,x)}\Big\rangle_x .
$$

A jump between configurations uses this ratio, and a derivative with respect to a
continuous $x$ acts on the first argument of $K$; see `gaussianx.operator.local`. With
separate variational parameters on the two sides, the same trace also gives the metric
of the variational manifold (`Conditional.geometric_tensor`). `Conditional` combines

- a control, which provides `log_kernel(x, y)`,
- a target, which provides `log_overlap(a, b)`, `transition(a, b)` for ordered products
  between two configurations by the generalized Wick theorem, `moments(a, b)`, and
  `overlap_ratio(a, b)` if the overlap can vanish,
- any map from $x$ to the parameters of $D(x)$, for instance a neural network.

`FermiGibbs` and `BoseGibbs` can take either role, so an electron-phonon state may sample
the occupations and trace the phonons, or sample the phonon coordinates and trace the
electrons. `Amplitude` is a pure control, `SlaterTarget` a pure target of fixed particle
number, `PairTarget` a paired one, `SqueezedTarget` a pure target of bosons whose displacement and squeezing depend
on $x$, and `Product` joins several registers in either role.
`Transformed` applies a normalizing flow to a register of coordinates or angles. It is a
control, or a complete state by itself: a bosonic non-Gaussian state, pure or thermal. Entries of $x$ on which no
operator acts are hidden variables: summing over them makes a pure control mixed, but
the entropy is then no longer that of the reference.

If $D(x)$ is unitary and does not act on the control, then
$\rho=U(\rho_c\otimes\rho_t)U^\dagger$ has the spectrum, and the entropy, of its Gaussian
reference for every such map.

`FermiGibbs`, `BoseGibbs` and `UniformAngles` can be sampled perfectly, and `Transformed`,
`Product` and `Conditional` inherit this through their method `sample`.
"""

import copy
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.flatten_util import ravel_pytree

from ..gaussian import bosons, fermions
from ..gaussian import generalized_wick as gw
from ..gaussian.fermion_overlap import thermal_minor
from ..gaussian.fock_slater import sample_occupations
from ..gaussian.pfaffian import det_smooth
from ..geometry.tangent import symmetric_function
from ..transformations.coordinates import pullback_log_kernel

__all__ = [
    "Amplitude",
    "Between",
    "BoseGibbs",
    "Conditional",
    "FermiGibbs",
    "PairTarget",
    "Product",
    "SlaterTarget",
    "SqueezedTarget",
    "Transformed",
    "UniformAngles",
    "is_pure",
    "kernel_ratio",
    "pure_metric",
]


def _state(cls):
    """Register an immutable PyTree whose array fields are variational parameters."""
    return jax.tree_util.register_dataclass(dataclass(frozen=True, eq=False)(cls))


def kernel_ratio(state: Any, y: Any, x: Any) -> Array:
    """$K(y,x)/K(x,x)$. A state whose kernel can vanish provides its own smooth `kernel_ratio(y, x)`."""
    if hasattr(state, "kernel_ratio"):
        return state.kernel_ratio(y, x)
    return jnp.exp(state.log_kernel(y, x) - state.log_kernel(x, x))


def _overlap_ratio(target: Any, a: Any, b: Any) -> Array:
    r"""$\mathrm{tr}[D(a)\rho_tD(b)^\dagger]/\mathrm{tr}[D(b)\rho_tD(b)^\dagger]$, from `overlap_ratio` if it can vanish."""
    if hasattr(target, "overlap_ratio"):
        return target.overlap_ratio(a, b)
    return jnp.exp(target.log_overlap(a, b) - target.log_overlap(b, b))


def _det_ratio(m: Array, reference: Array) -> Array:
    r"""$\det m/\det m_0$ with an invertible `reference` $m_0$, smooth where $\det m$ vanishes."""
    return det_smooth(jnp.linalg.solve(reference, m))


def _log_det(m: Array) -> Array:
    """Complex logarithm of the determinant."""
    sign, logabs = jnp.linalg.slogdet(m)
    return logabs + jnp.log(sign + 0j)


@_state
class FermiGibbs:
    r"""Fermions in $e^{-c^\dagger hc}/Z$, with the Hermitian part of `h`.

    As a control it is sampled in occupations. As a target it is transformed by
    $D(W)$ with $D(W)c_i^\dagger D(W)^\dagger=\sum_jW_{ji}c_j^\dagger$ for a unitary matrix $W$.
    """

    h: Array

    def _hermitian(self) -> Array:
        return (self.h + self.h.conj().T) / 2

    def _minor(self) -> Callable[[Array, Array], Array]:
        r"""Map $(x,y)$ to a matrix whose determinant is $\langle x|\rho_c|y\rangle$ for equal particle numbers."""
        occupations = lambda e: (jax.nn.sigmoid(-e), jax.nn.sigmoid(e))
        filled, empty = symmetric_function(occupations, self._hermitian())[1]
        return partial(thermal_minor, filled, empty)

    def log_kernel(self, x: Array, y: Array) -> Array:
        r"""$\ln\langle x|\rho_c|y\rangle$."""
        phase, logabs = jnp.linalg.slogdet(self._minor()(x, y))
        nonzero = (jnp.sum(x) == jnp.sum(y)) & (phase != 0)
        return jnp.where(nonzero, logabs, -jnp.inf) + jnp.log(jnp.where(nonzero, phase, 1) + 0j)

    def kernel_ratio(self, y: Array, x: Array) -> Array:
        r"""$\langle y|\rho_c|x\rangle/\langle x|\rho_c|x\rangle$, smooth where it vanishes, as for a diagonal `h`."""
        minor = self._minor()
        return jnp.where(jnp.sum(x) == jnp.sum(y), _det_ratio(minor(y, x), minor(x, x)), 0)

    def _occupation(self) -> Array:
        r"""$\langle c_j^\dagger c_i\rangle$ in the reference."""
        return symmetric_function(lambda e: jax.nn.sigmoid(-e), self._hermitian())[1]

    def sample(self, key: Array) -> Array:
        """One independent occupation pattern."""
        return sample_occupations(key, self._occupation()).astype(jnp.int32)

    def _weighted(self, a: Array, b: Array) -> tuple[Array, Array]:
        """Occupation matrix f, and 1 - f + b^dagger a f, whose determinant is the overlap."""
        f = self._occupation()
        return f, jnp.eye(len(f)) - f + b.conj().T @ a @ f

    def log_overlap(self, a: Array, b: Array) -> Array:
        r"""$\ln\mathrm{tr}[D(a)\rho_tD(b)^\dagger]$."""
        return _log_det(self._weighted(a, b)[1])

    def overlap_ratio(self, a: Array, b: Array) -> Array:
        """Overlap divided by that of `b` with itself, smooth where it vanishes."""
        return _det_ratio(self._weighted(a, b)[1], self._weighted(b, b)[1])

    def moments(self, a: Array, b: Array) -> dict[str, Array]:
        r"""`G[i, j]` is the expectation value of $c_i^\dagger c_j$ in $D(a)\rho_tD(b)^\dagger$."""
        f, m = self._weighted(a, b)
        return {"G": (a @ f @ jnp.linalg.solve(m, b.conj().T)).T}

    def transition(self, a: Array, b: Array) -> gw.FermionTransition:
        r"""Ordered products in $D(a)\rho_tD(b)^\dagger$."""
        f, m = self._weighted(a, b)
        return gw.orbitals(a @ f, m, b.conj().T)

    def entropy(self) -> Array:
        """Von Neumann entropy in nats."""
        return jnp.sum(fermions.mode_entropy(jnp.linalg.eigvalsh(self._hermitian())))


@_state
class Amplitude:
    r"""Pure state with amplitude $e^{f(\theta,x)}$, not necessarily normalized.

    It is a control, or a complete state by itself. Then $x$ may be any PyTree, for example a
    dictionary of spins and phonon coordinates.
    """

    params: Any
    log_psi: Callable[[Any, Any], Array] = field(metadata={"static": True})

    def log_kernel(self, x: Array, y: Array) -> Array:
        r"""$\ln\psi(x)+\ln\psi(y)^*$."""
        return self.log_psi(self.params, x) + jnp.conj(self.log_psi(self.params, y) + 0j)

    def log_probability(self, x: Array) -> Array:
        r"""$\ln|\psi(x)|^2$, not normalized."""
        return 2 * self.log_psi(self.params, x).real

    def moments(self, x: Array, y: Array) -> dict[str, Array]:
        """Empty, since no register is traced."""
        return {}

    def entropy(self) -> Array:
        """Zero for a pure register."""
        return jnp.zeros(())


class _ProductTransition(NamedTuple):
    """Transitions of independent registers; `rows` is a tuple with one entry per register."""

    parts: tuple

    def product(self, rows: tuple) -> tuple[Array, Array]:
        values, scales = zip(*(t.product(r) for t, r in zip(self.parts, rows, strict=True)), strict=True)
        return math.prod(values), sum(scales)

    def moments(self, rows: tuple) -> Array:
        return math.prod(t.moments(r) for t, r in zip(self.parts, rows, strict=True))


@_state
class Product:
    r"""Independent registers, sampled together or traced together.

    As a control, $x=(x_1,x_2,\dots)$ with lengths `sizes`. As a target, the parameters,
    moments and rows are tuples with one entry per register, and `sizes` is not used.
    Put a fermionic register first, because `gaussianx.operator.local.Hopping` counts its
    modes from the start of $x$.
    """

    registers: tuple
    sizes: tuple[int, ...] = field(default=(), metadata={"static": True})

    @property
    def preserves_trace(self) -> bool:
        r"""Whether $\mathrm{tr}[D(x)\rho_tD(x)^\dagger]$ is one for every register."""
        return all(getattr(r, "preserves_trace", True) for r in self.registers)

    def _split(self, x: Array) -> list[Array]:
        return jnp.split(x, list(itertools.accumulate(self.sizes))[:-1])

    def log_kernel(self, x: Array, y: Array) -> Array:
        """Sum of the kernels of the registers."""
        parts = zip(self.registers, self._split(x), self._split(y), strict=True)
        return sum(register.log_kernel(a, b) for register, a, b in parts)

    def kernel_ratio(self, y: Array, x: Array) -> Array:
        """Product of the ratios of the registers."""
        parts = zip(self.registers, self._split(y), self._split(x), strict=True)
        return math.prod(kernel_ratio(register, a, b) for register, a, b in parts)

    def sample(self, key: Array) -> Array:
        """One independent configuration of all registers."""
        keys = jax.random.split(key, len(self.registers))
        return jnp.concatenate([r.sample(k) for r, k in zip(self.registers, keys, strict=True)])

    def log_overlap(self, a: tuple, b: tuple) -> Array:
        """Sum over the registers."""
        return sum(r.log_overlap(u, v) for r, u, v in zip(self.registers, a, b, strict=True))

    def overlap_ratio(self, a: tuple, b: tuple) -> Array:
        """Product of the ratios of the registers."""
        return math.prod(_overlap_ratio(r, u, v) for r, u, v in zip(self.registers, a, b, strict=True))

    def moments(self, a: tuple, b: tuple) -> tuple:
        """Moments of each register."""
        return tuple(r.moments(u, v) for r, u, v in zip(self.registers, a, b, strict=True))

    def transition(self, a: tuple, b: tuple) -> _ProductTransition:
        """Ordered products, one factor per register."""
        return _ProductTransition(
            tuple(r.transition(u, v) for r, u, v in zip(self.registers, a, b, strict=True))
        )

    def entropy(self) -> Array:
        """Sum of the entropies of the registers."""
        return sum(register.entropy() for register in self.registers)


@_state
class BoseGibbs:
    r"""Bosons in a thermal state of independent modes.

    As a control it is sampled in the coordinates $x$. As a target it is displaced by
    $D(\lambda)=e^{ip^T\lambda}$.

    The reference has $\langle x\rangle=\langle p\rangle=0$ and
    $\Gamma_b=\mathrm{diag}(\nu s,\nu/s)$ with $\nu=\coth(e^{\eta}/2)$, $s=e^{\zeta}$, so
    $\eta$ is the logarithm of the energy over temperature and $\zeta$ a squeezing.
    """

    log_gap: Array
    log_squeeze: Array

    def _nu(self) -> Array:
        return bosons.thermal_variance(jnp.exp(self.log_gap))

    def log_kernel(self, x: Array, y: Array) -> Array:
        r"""$\ln\langle x|\rho_c|y\rangle$ in the coordinate basis, with $p=-2i\partial_x$."""
        nu, s = self._nu(), jnp.exp(self.log_squeeze)
        exponent = (x + y) ** 2 / (nu * s) + (x - y) ** 2 * nu / s
        return -jnp.sum(exponent / 8 + jnp.log(2 * jnp.pi * nu * s) / 2)

    def sample(self, key: Array) -> Array:
        """One independent set of coordinates."""
        width = jnp.sqrt(self._nu() * jnp.exp(self.log_squeeze))
        return width * jax.random.normal(key, width.shape, width.dtype)

    def log_overlap(self, a: Array, b: Array) -> Array:
        r"""$\ln\mathrm{tr}[D(a)\rho_tD(b)^\dagger]$."""
        return -jnp.sum((a - b) ** 2 * self._nu() * jnp.exp(-self.log_squeeze)) / 2

    def moments(self, a: Array, b: Array) -> dict[str, Array]:
        r"""Means and second moments of the quadratures for equal displacements `a == b`."""
        nu, s, x = self._nu(), jnp.exp(self.log_squeeze), -2 * a
        return {"x": x, "xx": nu * s + x**2, "pp": nu / s}

    def transition(self, a: Array, b: Array) -> gw.BosonTransition:
        r"""Ordered products in $D(a)\rho_tD(b)^\dagger$."""
        nu, s = self._nu(), jnp.exp(self.log_squeeze)
        return gw.displaced(a, b, nu * s, nu / s)

    def entropy(self) -> Array:
        """Von Neumann entropy in nats."""
        return jnp.sum(bosons.mode_entropy(jnp.exp(self.log_gap)))


@_state
class UniformAngles:
    """Pure control register of `size` angles with constant amplitude, the reference of a flow on U(1) links."""

    size: int = field(metadata={"static": True})

    def log_kernel(self, x: Array, y: Array) -> Array:
        """Normalized over one period of every angle."""
        return -self.size * jnp.log(2 * jnp.pi) * jnp.ones((), x.dtype)

    def sample(self, key: Array) -> Array:
        """One independent set of angles."""
        return jax.random.uniform(key, (self.size,), maxval=2 * jnp.pi)

    def entropy(self) -> Array:
        """Zero for a pure register."""
        return jnp.zeros(())


@_state
class Transformed:
    r"""The state $U_f\rho_rU_f^\dagger$ of a bijection $x=f(z)$ of the coordinates of a `reference` register.

    `flow` is a map of `gaussianx.transformations.coordinates`. $U_f$ is unitary, so the
    spectrum and the entropy are those of the reference for every flow.
    """

    reference: Any
    flow: Any

    def log_kernel(self, x: Array, y: Array) -> Array:
        r"""$\ln\langle x|U_f\rho_rU_f^\dagger|y\rangle$."""
        return pullback_log_kernel(self.reference.log_kernel, self.flow.inverse, x, y)

    def log_probability(self, x: Array) -> Array:
        r"""$\ln K(x,x)$."""
        return self.log_kernel(x, x).real

    def moments(self, x: Array, y: Array) -> dict[str, Array]:
        """Empty, since no register is traced."""
        return {}

    def sample(self, key: Array) -> Array:
        """The image of an independent sample of the reference."""
        return self.flow.forward(self.reference.sample(key))

    def entropy(self) -> Array:
        """Entropy of the reference."""
        return self.reference.entropy()


@_state
class SlaterTarget:
    r"""Fermions in the Slater determinant of an orbital frame $W(x)$ with orthonormal columns."""

    def log_overlap(self, a: Array, b: Array) -> Array:
        r"""$\ln\langle W_b|W_a\rangle$."""
        return _log_det(b.conj().T @ a)

    def overlap_ratio(self, a: Array, b: Array) -> Array:
        """Overlap divided by that of `b` with itself, smooth where it vanishes."""
        return _det_ratio(b.conj().T @ a, b.conj().T @ b)

    def moments(self, a: Array, b: Array) -> dict[str, Array]:
        r"""`G[i, j]` is $\langle W_b|c_i^\dagger c_j|W_a\rangle/\langle W_b|W_a\rangle$."""
        return {"G": (a @ jnp.linalg.solve(b.conj().T @ a, b.conj().T)).T}

    def transition(self, a: Array, b: Array) -> gw.FermionTransition:
        r"""Ordered products $\langle W_b|\cdots|W_a\rangle$."""
        return gw.orbitals(a, b.conj().T @ a, b.conj().T)

    def entropy(self) -> Array:
        """Zero for a pure register."""
        return jnp.zeros(())


@_state
class SqueezedTarget:
    r"""Bosons in a displaced and squeezed state whose mean and squeezing depend on the control.

    $D(x)$ has the parameters `(mean, root)`: the state has the real wavefunction
    $\varphi(q)\propto\exp[-\frac14(q-d)^TLL^T(q-d)]$ with the mean $d$ and an invertible matrix $L$. The vacuum is
    $d=0$, $L=1$, and $\Gamma_b=\mathrm{diag}((LL^T)^{-1},LL^T)$. A displacement linear in the occupations and a
    constant $L$ give the polaron transformation of a squeezed state; any other map, for instance a neural network,
    makes the state non-Gaussian beyond it.
    """

    @staticmethod
    def log_amplitude(a: tuple, q: Array) -> Array:
        r"""$\ln\varphi(q)$ at coordinates `q`, normalized."""
        mean, root = a
        norm = jnp.linalg.slogdet(root)[1] / 2 - len(mean) * jnp.log(2 * jnp.pi) / 4
        return norm - jnp.sum((root.mT @ (q - mean)) ** 2) / 4

    @staticmethod
    def _between(a: tuple, b: tuple) -> tuple[Array, Array, Array, Array]:
        """The two precision matrices, and the mean and covariance of the coordinates between the states."""
        (da, La), (db, Lb) = a, b
        A, B = La @ La.mT, Lb @ Lb.mT
        covariance = jnp.linalg.inv((A + B) / 2)
        return A, B, covariance @ (A @ da + B @ db) / 2, covariance

    def log_overlap(self, a: tuple, b: tuple) -> Array:
        r"""$\ln\langle\varphi_b|\varphi_a\rangle$, which is real and never vanishes."""
        (da, La), (db, Lb) = a, b
        A, B = La @ La.mT, Lb @ Lb.mT
        root = jnp.linalg.cholesky((A + B) / 2)
        # With M = (A + B) / 2 the exponent is -d^T A M^-1 B d / 8.
        solve = partial(jax.scipy.linalg.solve_triangular, root, lower=True)
        distance = solve(A @ (da - db)) @ solve(B @ (da - db)) / 8
        logdet = (jnp.linalg.slogdet(La)[1] + jnp.linalg.slogdet(Lb)[1]) / 2
        return logdet - jnp.sum(jnp.log(jnp.diagonal(root))) - distance

    def moments(self, a: tuple, b: tuple) -> dict[str, Array]:
        r"""Means and second moments of the quadratures between the two states, divided by their overlap."""
        A, B, x, covariance = self._between(a, b)
        pp = jnp.diagonal(B @ covariance @ A) - (A @ (x - a[0])) ** 2
        return {"x": x, "xx": jnp.diagonal(covariance) + x**2, "pp": pp}

    def transition(self, a: tuple, b: tuple) -> gw.BosonTransition:
        r"""Ordered products $\langle\varphi_b|\cdots|\varphi_a\rangle$."""
        A, B, x, covariance = self._between(a, b)
        xp = 1j * (covariance @ A - jnp.eye(len(x)))
        gamma = jnp.block([[covariance + 0j, xp], [xp.mT, B @ covariance @ A + 0j]])
        return gw.BosonTransition(self.log_overlap(a, b), jnp.concatenate((x + 0j, 1j * A @ (x - a[0]))), gamma)

    def entropy(self) -> Array:
        """Zero for a pure register."""
        return jnp.zeros(())


@_state
class PairTarget:
    r"""Fermions in $\exp(\frac12\sum_{ij}F_{ij}(x)c_i^\dagger c_j^\dagger)|0\rangle$ with a skew matrix $F(x)$.

    The norm is part of the ansatz: it multiplies the control amplitude. Modes on
    which no operator acts purify a mixed paired state of the others.
    """

    preserves_trace = False

    def log_overlap(self, a: Array, b: Array) -> Array:
        r"""$\ln\langle F_b|F_a\rangle$."""
        return self.transition(a, b).log_overlap()

    def overlap_ratio(self, a: Array, b: Array) -> Array:
        """Overlap divided by that of `b` with itself, smooth where it vanishes."""
        value, scale = self.transition(a, b).product(jnp.zeros((0, 2 * len(a))))
        return value * jnp.exp(scale - self.log_overlap(b, b))

    def moments(self, a: Array, b: Array) -> dict[str, Array]:
        r"""`Gamma_f` is $\langle F_b|CC^\dagger|F_a\rangle/\langle F_b|F_a\rangle$, $C=(c,c^\dagger)^T$."""
        return {"Gamma_f": self.transition(a, b).covariance()}

    def transition(self, a: Array, b: Array) -> gw.FermionTransition:
        r"""Ordered products $\langle F_b|\cdots|F_a\rangle$."""
        return gw.pairs(b, a)

    def entropy(self) -> Array:
        """Zero for a pure register."""
        return jnp.zeros(())


@_state
class Conditional:
    r"""Control and target registers joined by $D(x)$ with parameters `map(params, x)`."""

    control: Any
    target: Any
    params: Any
    map: Callable[[Any, Array], Any] = field(metadata={"static": True})

    def log_kernel(self, x: Array, y: Array) -> Array:
        r"""$\ln K(x,y)$ for single configurations."""
        overlap = self.target.log_overlap(self.map(self.params, x), self.map(self.params, y))
        return self.control.log_kernel(x, y) + overlap

    def kernel_ratio(self, y: Array, x: Array) -> Array:
        r"""$K(y,x)/K(x,x)$, smooth where either factor vanishes."""
        overlap = _overlap_ratio(self.target, self.map(self.params, y), self.map(self.params, x))
        return kernel_ratio(self.control, y, x) * overlap

    def log_probability(self, x: Array) -> Array:
        r"""$\ln K(x,x)$, up to the norm of a pure control register."""
        return self.log_kernel(x, x).real

    def moments(self, x: Array, y: Array) -> dict[str, Array]:
        r"""Moments of the target in $D(x)\rho_tD(y)^\dagger$, divided by its trace."""
        return self.target.moments(self.map(self.params, x), self.map(self.params, y))

    def transition(self, x: Array, y: Array) -> Any:
        r"""Ordered target products in $D(x)\rho_tD(y)^\dagger$, without the control kernel."""
        return self.target.transition(self.map(self.params, x), self.map(self.params, y))

    def sample(self, key: Array) -> Array:
        r"""One independent configuration, for $D(x)$ that preserve the trace of the target.

        Then the target does not change the distribution of $x$. This holds for unitary $D(x)$
        and for orthonormal orbitals, but not for `PairTarget`.
        """
        if not getattr(self.target, "preserves_trace", True):
            raise TypeError("The norm of a PairTarget depends on x, so the control cannot be sampled alone.")
        return self.control.sample(key)

    def entropy(self) -> Array:
        r"""Entropy of the Gaussian reference, which equals that of $\rho$ for unitary $D(x)$."""
        return self.control.entropy() + self.target.entropy()

    def geometric_tensor(self, x: Array, weights: Array | None = None) -> Array:
        r"""Metric of `params` in the space of purifications, with the Gaussian reference fixed.

        For $|\Phi_\theta\rangle=\sum_xD_\theta(x)\sqrt{\rho_c\otimes\rho_t}\,|\Phi^+\rangle$ this is
        $\mathrm{Re}\langle\partial_a\Phi|(1-|\Phi\rangle\langle\Phi|)|\partial_b\Phi\rangle$. Only first and mixed
        derivatives of the target overlap enter, contracted with the Jacobian of `map`.
        Rows and columns follow `jax.flatten_util.ravel_pytree(params)`; the parameters of
        $D(x)$ must be real. `x` and `weights` are as in `gaussianx.operator.local.objective`.
        """
        flat, unravel = ravel_pytree(self.params)

        def parts(z):
            values, rebuild = ravel_pytree(self.map(self.params, z))
            jacobian = jax.jacrev(lambda q: ravel_pytree(self.map(unravel(q), z))[0])(flat)

            def overlap(a, b):
                out = self.target.log_overlap(rebuild(a), rebuild(b)) + 0j
                return jnp.stack((out.real, out.imag))

            left, right = (d[0] + 1j * d[1] for d in jax.jacfwd(overlap, (0, 1))(values, values))
            mixed = jax.jacfwd(jax.jacfwd(overlap, 0), 1)(values, values)
            mixed = mixed[0] + 1j * mixed[1] + jnp.outer(left, right)
            return jacobian, mixed, left @ jacobian, right @ jacobian

        jacobian, mixed, left, right = jax.vmap(parts)(x)
        weights = jnp.full(len(left), 1 / len(left)) if weights is None else weights / jnp.sum(weights)
        second = jnp.einsum("n,nqa,nqr,nrb->ab", weights, jacobian, mixed.real, jacobian, optimize=True)
        return second - jnp.outer(weights @ left, weights @ right).real


def is_pure(state: Any) -> bool:
    """Whether `state` is an `Amplitude`, or a `Conditional` of an `Amplitude` and a target without parameters."""
    if isinstance(state, Conditional):
        return isinstance(state.control, Amplitude) and not jax.tree.leaves(state.target)
    return isinstance(state, Amplitude)


@_state
class Between:
    r"""The kernel $K(y,x)=|\Psi(y)\rangle\langle\Psi'(x)|$ of two pure states of the same kind.

    The operators of `gaussianx.operator.local` evaluate it like any state. Their local value is then
    $\langle\Psi'(x)|(O\Psi)(x)\rangle/\langle\Psi'(x)|\Psi(x)\rangle$, and its derivative in the parameters of the `bra`
    $\Psi'$ never passes through the derivatives in $x$ that $O$ contains.
    """

    bra: Any
    ket: Any

    @property
    def control(self) -> "Between":
        """The control registers of both states."""
        return Between(self.bra.control, self.ket.control)

    def _registers(self, y: Array, x: Array) -> tuple[Any, Any, Any]:
        """The target, and its parameters in the ket at `y` and in the bra at `x`."""
        return self.ket.target, self.ket.map(self.ket.params, y), self.bra.map(self.bra.params, x)

    def log_kernel(self, y: Array, x: Array) -> Array:
        r"""$\ln K(y,x)$."""
        if isinstance(self.ket, Amplitude):
            return self.ket.log_psi(self.ket.params, y) + jnp.conj(self.bra.log_psi(self.bra.params, x) + 0j)
        target, a, b = self._registers(y, x)
        return self.control.log_kernel(y, x) + target.log_overlap(a, b)

    def kernel_ratio(self, y: Array, x: Array) -> Array:
        """$K(y,x)/K(x,x)$, where the control of the bra cancels."""
        if isinstance(self.ket, Amplitude):
            return kernel_ratio(self.ket, y, x)
        target, a, b = self._registers(y, x)
        overlap = _overlap_ratio(target, a, b) / _overlap_ratio(target, self.ket.map(self.ket.params, x), b)
        return kernel_ratio(self.ket.control, y, x) * overlap

    def moments(self, y: Array, x: Array) -> Any:
        """Moments of the target between the two states, divided by their overlap."""
        if isinstance(self.ket, Amplitude):
            return {}
        return self.ket.target.moments(*self._registers(y, x)[1:])

    def transition(self, y: Array, x: Array) -> Any:
        """Ordered target products between the two states, without the control kernel."""
        return self.ket.target.transition(*self._registers(y, x)[1:])


@partial(jax.jit, static_argnames="chunk")
def pure_metric(state: Conditional, x: Any, chunk: int | None = None) -> Array:
    r"""$\mathrm{Re}\langle\partial_a\Psi|(1-|\Psi\rangle\langle\Psi|)|\partial_b\Psi\rangle$ of a pure `Conditional` in all its real parameters.

    It is the covariance of the logarithmic derivatives, as for an amplitude, plus the mean metric of
    the traced target at fixed configuration. The control must be an `Amplitude` and the target pure.
    `x` are samples of the state, of which `chunk` are treated together. Rows and columns follow
    `jax.flatten_util.ravel_pytree(state)`.
    """
    if not (isinstance(state, Conditional) and is_pure(state)):
        raise TypeError("The metric needs a pure state: an Amplitude as control and a target without parameters.")
    if any(jnp.iscomplexobj(v) for v in jax.tree.leaves(state)):
        raise TypeError("The parameters must be real; store real and imaginary parts separately.")
    flat, unravel = ravel_pytree(state)
    inner, unravel_inner = ravel_pytree(state.params)

    def parts(value):
        return jnp.stack((value.real, value.imag * jnp.ones(())))

    def ket(moved, z):
        """Logarithm of the amplitude of `moved` at `z`, projected on the target of `state`."""
        overlap = state.target.log_overlap(state.map(moved.params, z), state.map(state.params, z))
        return moved.control.log_psi(moved.control.params, z) + overlap

    def sample(z):
        score = jax.jacrev(lambda q: parts(ket(unravel(q), z)))(flat)
        overlap = lambda p, q: state.target.log_overlap(state.map(unravel_inner(p), z), state.map(unravel_inner(q), z))
        mixed = jax.jacfwd(jax.jacrev(lambda p, q: overlap(p, q).real), 1)(inner, inner)
        return score, mixed

    score, mixed = jax.lax.map(sample, x, batch_size=len(jax.tree.leaves(x)[0]) if chunk is None else chunk)
    n = len(score)
    score = (score - jnp.mean(score, axis=0)).reshape(-1, len(flat))
    metric = score.T @ score / n
    zeros = jax.tree.map(jnp.zeros_like, state)
    marked = copy.replace(zeros, params=jax.tree.map(jnp.ones_like, state.params))
    where = jnp.flatnonzero(ravel_pytree(marked)[0], size=len(inner))
    return metric.at[where[:, None], where].add(jnp.mean(mixed, axis=0))
