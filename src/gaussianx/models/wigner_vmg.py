r"""Variational Multi-Gaussian (VMG) open-system bosonic Lindblad dynamics (`arXiv:2507.14076`).

Implements Dirac–Frenkel time-dependent variational principle (TDVP) dynamics
$T(\boldsymbol{\theta})\,\dot{\boldsymbol{\theta}} = \mathbf{V}(\boldsymbol{\theta})$
in Wigner phase space for interacting driven-dissipative bosonic systems:

$$
\hat{H} = \sum_{j=1}^M \left[
    -\Delta \hat{a}_j^\dagger \hat{a}_j
    + \frac{U}{2} \hat{a}_j^{\dagger 2} \hat{a}_j^2
    + \frac{G}{2} \hat{a}_j^{\dagger 2}
    + \frac{G^*}{2} \hat{a}_j^2
\right]
- J_{\mathrm{hop}} \sum_{\langle j, k\rangle} \left(\hat{a}_j^\dagger \hat{a}_k + \hat{a}_k^\dagger \hat{a}_j\right),
$$

with single-boson losses $\sqrt{\gamma}\,\hat{a}_j$, two-boson losses
$\sqrt{\eta}\,\hat{a}_j^2$, and optional non-local jump operators
$\sqrt{\kappa}\,(\hat{a}_j + \hat{a}_k)$ on designated bonds.

Uses block-wise automatic differentiation over component pairs $(m, n)$ combined
with exact closed-form Wick contractions of the complex-Gaussian generating
function (`gaussianx.gaussian.wigner`) and exact trace-conserving KKT projection
$\sum_i \dot{c}_i = 0$.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import replace
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics
from ..gaussian import wigner
from ..lattice import Lattice, PeriodicLattice
from ..vqs.wigner_sum import WignerGaussianSum


@dataclass(frozen=True)
class KerrLatticeSpec:
    r"""Specification of a driven-dissipative Kerr / Bose–Hubbard bosonic network.

    Attributes
    ----------
    n_modes : int
        Number of bosonic modes $M$.
    U : float
        Onsite Kerr nonlinearity in $\tfrac{U}{2}\hat{a}_j^{\dagger 2}\hat{a}_j^2$.
    Delta : float
        Detuning in $-\Delta \hat{a}_j^\dagger \hat{a}_j$.
    G : complex
        Two-boson coherent drive amplitude in $\tfrac{G}{2}\hat{a}_j^{\dagger 2} + \mathrm{h.c.}$
    gamma : float
        Single-boson loss rate for $\hat{\Gamma}_{1,j} = \sqrt{\gamma}\,\hat{a}_j$.
    eta : float
        Two-boson loss rate for $\hat{\Gamma}_{2,j} = \sqrt{\eta}\,\hat{a}_j^2$.
    hop_edges : tuple[tuple[int, int], ...]
        Undirected hopping edges $\langle j, k\rangle$ with amplitude $-J_{\mathrm{hop}}$.
    J_hop : float
        Per-edge hopping amplitude (for a square lattice with coordination $z = 4$ and
        total hopping $J$ in `2507.14076` Eq. (17), set `J_hop = J / z`).
    nonlocal_edges : tuple[tuple[int, int], ...]
        Bonds $(j, k)$ carrying non-local jump operators $\sqrt{\kappa}(\hat{a}_j + \hat{a}_k)$.
    kappa : float
        Non-local two-site loss rate.
    """

    n_modes: int
    U: float = 0.0
    Delta: float = 0.0
    G: complex = 0.0 + 0.0j
    gamma: float = 0.0
    eta: float = 0.0
    hop_edges: tuple[tuple[int, int], ...] = ()
    J_hop: float = 0.0
    nonlocal_edges: tuple[tuple[int, int], ...] = ()
    kappa: float = 0.0

    @classmethod
    def from_lattice(
        cls,
        lattice: Lattice | PeriodicLattice,
        *,
        J_hop: float = 0.0,
        U: float = 0.0,
        Delta: float = 0.0,
        G: complex = 0.0,
        gamma: float = 0.0,
        eta: float = 0.0,
        kappa: float = 0.0,
    ) -> KerrLatticeSpec:
        r"""Kerr oscillators with hopping and collective loss on neighboring pairs.

        Each distinct pair $i<j$ in `lattice.edges()` carries hopping
        $-J_{\mathrm{hop}}$ and, for $\kappa>0$, one jump
        $\sqrt{\kappa}(a_i+a_j)$. Both strengths are per pair.
        """
        edges = tuple((int(i), int(j)) for i, j in lattice.edges())
        return cls(
            n_modes=lattice.n_sites,
            U=U,
            Delta=Delta,
            G=G,
            gamma=gamma,
            eta=eta,
            hop_edges=edges,
            J_hop=J_hop,
            nonlocal_edges=edges if kappa else (),
            kappa=kappa,
        )

    @classmethod
    def square_2d(
        cls,
        L: int,
        *,
        U: float,
        Delta: float,
        G: complex,
        J: float,
        gamma: float = 1.0,
        eta: float = 1.0,
    ) -> KerrLatticeSpec:
        r"""Construct a periodic $L \times L$ 2D driven-dissipative Bose–Hubbard lattice (`2507.14076` Eq. 17)."""
        if L < 2:
            raise ValueError(f"2D lattice side L must be >= 2, got {L}.")
        return cls.from_lattice(
            Lattice.rectangular((L, L)),
            U=U,
            Delta=Delta,
            G=G,
            gamma=gamma,
            eta=eta,
            J_hop=float(J) / (2 if L == 2 else 4),
        )

    @classmethod
    def nonlocal_ring(
        cls,
        n_modes: int = 3,
        *,
        U: float = 10.0,
        G: complex = 2.0,
        gamma: float = 1.0,
        eta: float = 1.0,
        kappa: float = 1.0,
    ) -> KerrLatticeSpec:
        r"""Construct a periodic ring of Kerr parametric oscillators with non-local losses $\sqrt{\kappa}(\hat{a}_j + \hat{a}_{j+1})$."""
        nl_edges = tuple((j, (j + 1) % n_modes) for j in range(n_modes))
        return cls(
            n_modes=n_modes,
            U=U,
            Delta=0.0,
            G=G,
            gamma=gamma,
            eta=eta,
            nonlocal_edges=nl_edges,
            kappa=kappa,
        )

    def lindblad_operators(self, a: Sequence[Any]) -> tuple[Any, list[Any]]:
        r"""Return the Hamiltonian and the jump operators as polynomials in the operators `a`.

        `a` holds one annihilation operator per mode, usually from QuTiP, which then solves the
        master equation in a truncated Fock space:

        ```python
        a = qutip.enr_destroy([cutoff] * spec.n_modes, excitations=cutoff - 1)
        H, jumps = spec.lindblad_operators(a)
        result = qutip.mesolve(H, rho0, times, jumps, e_ops=[a[0].dag() * a[0]])
        ```
        """
        ad = [x.dag() for x in a]
        drive = [0.5 * self.G * y * y for y in ad]
        H = sum(
            0.5 * self.U * y * y * x * x - self.Delta * y * x + g + g.dag()
            for x, y, g in zip(a, ad, drive, strict=True)
        )
        for j, k in self.hop_edges:
            H = H - self.J_hop * (ad[j] * a[k] + ad[k] * a[j])
        jumps = [
            *(math.sqrt(self.gamma) * x for x in a if self.gamma),
            *(math.sqrt(self.eta) * x * x for x in a if self.eta),
            *(math.sqrt(self.kappa) * (a[j] + a[k]) for j, k in self.nonlocal_edges if self.kappa),
        ]
        return H, jumps


def _couplings(spec: KerrLatticeSpec) -> dict[str, Any]:
    """Arguments of `wigner.liouvillian_pair`; nonlinearities and bonds that `spec` lacks are left out and not compiled."""
    couplings = {"Delta": spec.Delta, "G_re": spec.G.real, "G_im": spec.G.imag, "gamma": spec.gamma}
    for name, rate in (("U", spec.U), ("eta", spec.eta)):
        if not (isinstance(rate, (int, float)) and rate == 0):  # an array may be traced and counts as present
            couplings[name] = rate
    if spec.hop_edges:
        couplings |= {"hop_edges": jnp.asarray(spec.hop_edges), "J_hop": spec.J_hop}
    if spec.nonlocal_edges:
        couplings |= {"nonlocal_edges": jnp.asarray(spec.nonlocal_edges), "kappa": spec.kappa}
    return couplings


def _peak_shifts(state: WignerGaussianSum) -> Array:
    """`wigner.peak_beta_shift` of every component."""
    return jax.vmap(wigner.peak_beta_shift)(state.beta, state.covariances())


def _pack(state: WignerGaussianSum, peak_normalized: bool) -> Array:
    r"""Packed parameters `(N_G, p_comp)`; with `peak_normalized`, the weights are $c_i e^{\frac{1}{2}\boldsymbol{\beta}_i^{\mathsf{T}}\Sigma_i^{-1}\boldsymbol{\beta}_i}$."""
    theta = state.pack_per_component()
    return theta.at[:, 0].multiply(jnp.exp(-_peak_shifts(state))) if peak_normalized else theta


def _unpack(like: WignerGaussianSum, theta: Array, peak_normalized: bool) -> WignerGaussianSum:
    """State with the options of `like` and the packed parameters `theta` of `_pack`."""
    state = like.unpack_per_component(theta)
    return replace(state, c=state.c * jnp.exp(_peak_shifts(state))) if peak_normalized else state


def _images(like: WignerGaussianSum) -> tuple[Array, float]:
    r"""Signs $(s, s')$ of the images $s\boldsymbol{\alpha} + is'\boldsymbol{\beta}$ of a centre, and their weight.

    The product of the real parts of two components with real covariances contains the second one and its complex
    conjugate. All integrals are even under $\boldsymbol{\xi} \to -\boldsymbol{\xi}$, so even parity only adds the
    images with the opposite signs.
    """
    if like.even_parity:
        return jnp.array([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]]), 1.0
    return jnp.array([[1.0, 1.0], [1.0, -1.0]]), 0.5


def _pair_integral(like: WignerGaussianSum, integral: Callable[..., Array], row_a: Array, row_b: Array) -> Array:
    """Integral over the product of the real parts of two components with the packed parameters `row_a` and `row_b`."""
    a, b = (like.unpack_per_component(row[None]) for row in (row_a, row_b))
    signs, weight = _images(like)

    def image(s: Array) -> Array:
        mu_b = s[0] * b.alpha[0] + 1j * s[1] * b.beta[0]
        return integral(a.alpha[0] + 1j * a.beta[0], a.covariances()[0], mu_b, b.covariances()[0]).real

    # Mapping over the images traces the integral once.
    return a.c[0] * b.c[0] * weight * jnp.sum(jax.vmap(image)(signs))


def _at_pairs(f: Callable[[Array, Array], Any]) -> Callable[[Array, Array], Any]:
    """`f(row_a, row_b)` at every pair of rows of two matrices."""
    return jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))


def _metric(like: WignerGaussianSum, theta: Array, peak_normalized: bool) -> Array:
    """Metric `(P, P)` at the packed parameters `theta`, from second derivatives of the overlaps."""
    overlap = partial(wigner.pair_overlap, hilbert_schmidt=True, peak_normalized=peak_normalized)
    T = _at_pairs(jax.jacfwd(jax.grad(partial(_pair_integral, like, overlap)), argnums=1))(theta, theta)
    T = T.transpose((0, 2, 1, 3)).reshape((theta.size, theta.size))
    return 0.5 * (T + T.T)


def _force(like: WignerGaussianSum, theta: Array, couplings: dict[str, Any], peak_normalized: bool) -> Array:
    """Force `(N_G, p_comp)` at the packed parameters `theta`, from derivatives of the integrals of the generator."""
    generator = partial(wigner.liouvillian_pair, **couplings, hilbert_schmidt=True, peak_normalized=peak_normalized)
    integrals = _at_pairs(partial(_pair_integral, like, generator))
    return jax.grad(lambda rows: jnp.sum(integrals(rows, theta)))(theta)


def _shift(reg: float | Array, relative_reg: bool, trace: Array, size: int) -> float | Array:
    """Number added to the diagonal of a metric with `size` rows and the trace `trace`."""
    return reg * jnp.maximum(trace / size, 1e-30) if relative_reg else reg


def _solve_by_modes(
    like: WignerGaussianSum, theta: Array, rhs: Array, reg: float | Array, relative_reg: bool, peak_normalized: bool
) -> Array:
    r"""Solution $X$ of $(T + \lambda)X = R$ for covariances without correlations between the modes.

    The logarithm $g = \sum_m g_m$ of the overlap of two components is a sum over the modes $m$. The metric between the
    parameters of the components $a$ and $b$ is therefore, up to a sum over the images and their weight,

    $$
    T_{ab} = \mathrm{Re}\left[e^g u v^{\mathsf{T}}\right] + c_a c_b \mathrm{Re}\left[e^g \partial_a\partial_b g\right],
    \qquad u = (1, c_a \partial_a g), \qquad v = (1, c_b \partial_b g),
    $$

    where $\partial_a$ is the derivative with respect to the centre and the covariance of the component $a$. The second
    term connects only parameters of the same mode. The solutions $X$ for the weights and the numbers
    $z = v^{\mathsf{T}} X_b$ of all pairs and images form a linear system whose size does not depend on the number of
    modes. The solutions for the centres and covariances follow from them in every mode separately.
    """
    N, M, (signs, weight) = like.n_gaussians, like.n_modes, _images(like)
    mode = np.arange(M)
    columns = 2 * mode, 2 * mode + 1, 2 * (M + mode), 2 * (M + mode) + 1, 4 * M + mode, 5 * M + mode
    order = 1 + np.stack(columns, axis=1)  # the two parameters of alpha, beta and the covariance in every mode

    def log_overlap(x: Array, y: Array, s: Array) -> Array:
        """Part of $g$ from one mode, in which the two components have the parameters `x` and `y` `(6,)`."""

        def gaussian(alpha: Array, beta: Array, cov: Array) -> tuple[Array, Array]:
            return alpha + 1j * beta, replace(like, cov_params=cov[None, :, None]).covariances()[0]

        a, b = gaussian(x[:2], x[2:4], x[4:]), gaussian(s[0] * y[:2], s[1] * y[2:4], y[4:])
        return wigner.log_overlap(*a, *b, peak_normalized=peak_normalized)

    def derivatives(x: Array, y: Array, s: Array) -> tuple[Array, Array, Array, Array]:
        first = jax.jacfwd(log_overlap, (0, 1))(x, y, s)
        return log_overlap(x, y, s), *first, jax.jacfwd(jax.jacfwd(log_overlap), 1)(x, y, s)

    def parts(z: Array) -> Array:
        """Real and imaginary parts in the last axis, which counts the images."""
        return jnp.stack([z.real, z.imag], axis=-1).reshape((*z.shape[:-1], -1))

    # Indices: modes m, parameters i and j of one mode, components a to d, images s, their real and imaginary parts
    # k and l, right-hand sides n.
    c, x = theta[:, 0], jnp.moveaxis(theta[:, order], 1, 0)
    at_images = jax.vmap(derivatives, (None, None, 0))
    g, g_a, g_b, g_ab = jax.vmap(_at_pairs(lambda x, y: at_images(x, y, signs)))(x, x)
    w = weight * jnp.exp(jnp.sum(g, axis=0))
    E = parts(w.conj())
    U = parts(jnp.einsum("abs,mabsi,a->maibs", w, g_a, c).conj())
    V = parts(jnp.einsum("mabsi,b->mbias", g_b, c))
    D = jnp.einsum("abs,mabsij,a,b->maibj", w, g_ab, c, c).real
    real = jnp.tile(jnp.array([1.0, 0.0]), len(signs))  # the weights contribute only to the real parts of z
    trace = jnp.einsum("aak,k->", E, real) + jnp.einsum("maiak,maiak->", U, V) + jnp.einsum("maiai->", D)
    reg = _shift(reg, relative_reg, trace, theta.size)

    def project(weights: Array, local: Array) -> Array:
        """The numbers $z$ that belong to the solutions `weights` `(a, n)` and `local` `(m, a, i, n)`."""
        return jnp.einsum("bn,a,k->abkn", weights, jnp.ones(N), real) + jnp.einsum("mbiak,mbin->abkn", V, local)

    def residual(weights: Array, local: Array) -> tuple[Array, Array]:
        z = project(weights, local)
        of_weights = rhs[:, 0] - reg * weights - jnp.einsum("abk,abkn->an", E, z)
        coupled = jnp.einsum("maibj,mbjn->main", D, local) + jnp.einsum("maibk,abkn->main", U, z)
        return of_weights, jnp.moveaxis(rhs[:, order], 1, 0) - reg * local - coupled

    size, n_z = 6 * N, E.size
    inverse = jnp.linalg.inv(D.reshape((M, size, size)) + reg * jnp.eye(size)).reshape(D.shape)
    response = jnp.einsum("maicj,mcjbk->maicbk", inverse, U)
    from_weights = project(jnp.eye(N), jnp.zeros((M, N, 6, N))).reshape((n_z, N))
    from_z = jnp.einsum("mbiak,mbicdl->abkcdl", V, response).reshape((n_z, n_z))
    system = [
        [reg * jnp.eye(N), jax.scipy.linalg.block_diag(*E.reshape((N, -1)))],
        [-from_weights, jnp.eye(n_z) + from_z],
    ]
    factor = jax.scipy.linalg.lu_factor(jnp.block(system))

    def solve(weights: Array, local: Array) -> tuple[Array, Array]:
        local = jnp.einsum("maibj,mbjn->main", inverse, local)
        z = project(jnp.zeros_like(weights), local).reshape((n_z, -1))
        z = jax.scipy.linalg.lu_solve(factor, jnp.concatenate([weights, z]))
        return z[:N], local - jnp.einsum("maicbk,cbkn->main", response, z[N:].reshape((*E.shape, -1)))

    # One step of iterative refinement: components that nearly coincide make the metric almost singular.
    x = solve(rhs[:, 0], jnp.moveaxis(rhs[:, order], 1, 0))
    weights, local = jax.tree.map(jnp.add, x, solve(*residual(*x)))
    return jnp.zeros_like(rhs).at[:, 0].set(weights).at[:, order].set(jnp.moveaxis(local, 0, 1))


def _solve(
    like: WignerGaussianSum, theta: Array, rhs: Array, reg: float | Array, relative_reg: bool, peak_normalized: bool
) -> Array:
    r"""Solution of $(T + \lambda)X = R$ for right-hand sides `(N_G, p_comp, n)`."""
    signs, _ = _images(like)
    # The linear system of `_solve_by_modes` has N_G + 2 len(signs) N_G^2 rows, and the metric has N_G (1 + 6 M) rows.
    if like.is_block_diag and len(signs) * like.n_gaussians < 3 * like.n_modes:
        return _solve_by_modes(like, theta, rhs, reg, relative_reg, peak_normalized)
    T = _metric(like, theta, peak_normalized)
    shifted = T + _shift(reg, relative_reg, jnp.trace(T), len(T)) * jnp.eye(len(T))
    factor = jax.scipy.linalg.cho_factor(shifted, lower=True)
    return jax.scipy.linalg.cho_solve(factor, rhs.reshape((len(T), -1))).reshape(rhs.shape)


def _velocity(
    like: WignerGaussianSum,
    theta: Array,
    couplings: dict[str, Any],
    *,
    reg: float | Array,
    relative_reg: bool,
    preserve_trace: bool,
    peak_normalized: bool,
) -> Array:
    """Regularized Dirac–Frenkel velocity `(N_G, p_comp)` at the packed parameters `theta`."""
    solve = partial(_solve, like, theta, reg=reg, relative_reg=relative_reg, peak_normalized=peak_normalized)
    force = _force(like, theta, couplings, peak_normalized)
    if not preserve_trace:
        return solve(force[..., None])[..., 0]
    # The velocity is orthogonal to the gradient of the trace, which adds one right-hand side and a Lagrange multiplier.
    a = jax.grad(lambda x: jnp.sum(_unpack(like, x, peak_normalized).c))(theta)
    u, w = jnp.moveaxis(solve(jnp.stack([force, a], axis=-1)), -1, 0)
    overlap = jnp.vdot(a, w)
    return u - jnp.vdot(a, u) / jnp.where(jnp.abs(overlap) > 1e-30, overlap, 1.0) * w


@partial(
    jax.jit,
    static_argnames=(
        "n_save", "sub_steps", "integrator", "max_steps", "throw", "relative_reg", "preserve_trace", "peak_normalized"
    ),
)
def _trajectory(
    state: WignerGaussianSum,
    couplings: dict[str, Any],
    t_final: float | Array,
    dt: float | Array,
    *,
    n_save: int,
    sub_steps: int,
    integrator: str,
    rtol: float | Array,
    atol: float | Array,
    max_steps: int,
    throw: bool,
    reg: float | Array,
    relative_reg: bool,
    preserve_trace: bool,
    peak_normalized: bool,
) -> tuple[Array, Array]:
    """Times and packed parameters at `n_save + 1` equally spaced points from 0 to `t_final`."""
    velocity = partial(
        _velocity,
        state,
        couplings=couplings,
        reg=reg,
        relative_reg=relative_reg,
        preserve_trace=preserve_trace,
        peak_normalized=peak_normalized,
    )
    ts, theta = jnp.linspace(0.0, t_final, n_save + 1, dtype=jnp.float64), _pack(state, peak_normalized)
    if integrator != "rk4":
        options = {"rtol": rtol, "atol": atol, "max_steps": max_steps, "throw": throw}
        solution = dynamics.diffeqsolve(
            lambda theta, _: velocity(theta), theta, 0.0, t_final, dt, solver=integrator, ts=ts, **options
        )
        return ts, solution.ys

    def step(theta: Array, _) -> Array:
        # Scanned stages trace the velocity twice instead of four times, which shortens compilation.
        theta = dynamics.rk4_step(velocity, theta, t_final / (n_save * sub_steps), scan_stages=True)
        if not preserve_trace:
            return theta
        trace = jnp.sum(_unpack(state, theta, peak_normalized).c)
        target = 0.5 if state.even_parity else 1.0
        return theta.at[:, 0].multiply(jnp.where(jnp.abs(trace) > 1e-12, target / trace, 1.0))

    steps, _ = dynamics.strided(n_save * sub_steps, sub_steps)
    return ts, dynamics.record_steps(step, theta, steps, lambda theta: theta)[1]


def vmg_metric_and_force(
    state: WignerGaussianSum,
    spec: KerrLatticeSpec,
) -> tuple[Array, Array]:
    r"""Compute exact Wigner Dirac–Frenkel quantum geometric tensor $T$ and force vector $\mathbf{V}$.

    Exploits component-pair block differentiation ($T_{mn} = \nabla_{\theta_m}\nabla_{\theta'_n} I(\theta_m, \theta'_n)$,
    $V_m = \sum_n \nabla_{\theta_m} J_{\mathcal{L}}(\theta_m, \theta'_n)$), achieving $O(N_{\mathrm{G}}^2 p_{\mathrm{comp}}^2)$
    scaling instead of $O(N_{\mathrm{G}}^4 p_{\mathrm{comp}}^2)$.

    Returns
    -------
    tuple[Array, Array]
        Symmetric positive-semidefinite metric `T` of shape `(P, P)` and force `V` of shape `(P,)`,
        where $P = N_{\mathrm{G}} \cdot p_{\mathrm{comp}}$.
    """
    theta = state.pack_per_component()
    return _metric(state, theta, False), _force(state, theta, _couplings(spec), False).ravel()


def vmg_tdvp_rhs(
    state: WignerGaussianSum,
    spec: KerrLatticeSpec,
    *,
    reg: float = 1e-7,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
) -> Array:
    r"""Evaluate regularized Dirac–Frenkel velocity $\dot{\boldsymbol{\theta}}$ of shape `(N_G, p_comp)`.

    The options are those of `evolve_wigner_vmg`. Solves
    $(T + \lambda_{\mathrm{eff}} I)\dot{\boldsymbol{\theta}} = \mathbf{V}$ by a Cholesky factorization of the metric,
    or mode by mode without the metric if the modes are uncorrelated and numerous. With `relative_reg=True` the shift
    is $\lambda_{\mathrm{eff}} = \mathrm{reg}\cdot\mathrm{Tr}(T)/\dim(T)$. With `preserve_trace=True` the velocity is
    projected onto $\sum_{i=1}^{N_{\mathrm{G}}} \dot{c}_i = 0$, so that $\mathrm{Tr}\,\hat{\rho}(t) = 1$ is conserved
    to machine precision.
    """
    return _velocity(
        state,
        _pack(state, peak_normalized),
        _couplings(spec),
        reg=reg,
        relative_reg=relative_reg,
        preserve_trace=preserve_trace,
        peak_normalized=peak_normalized,
    )


def evolve_wigner_vmg(
    state0: WignerGaussianSum,
    spec: KerrLatticeSpec,
    *,
    t_final: float,
    dt: float = 0.01,
    n_save: int = 100,
    reg: float = 1e-7,
    relative_reg: bool = True,
    preserve_trace: bool = True,
    peak_normalized: bool = False,
    integrator: str = "rk4",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 100000,
    throw: bool = True,
    observe: Callable[[WignerGaussianSum], Any] | None = None,
) -> tuple[WignerGaussianSum, Array, Any]:
    r"""Propagate a `WignerGaussianSum` state under the Lindblad master equation.

    Parameters
    ----------
    state0 : WignerGaussianSum
        Initial Wigner VMG state.
    spec : KerrLatticeSpec
        Driven-dissipative Kerr / Bose–Hubbard model specification.
    t_final : float
        Final evolution time $T$.
    dt : float, optional
        Fixed time step (for ``integrator="rk4"``) or initial step (adaptive integrators).
    n_save : int, optional
        Number of saved time intervals (returns `n_save + 1` points from `0` to `t_final`).
    reg : float, optional
        Diagonal Tikhonov regularization $\lambda$ added to the quantum geometric tensor $T$.
        Relative shifts below about $10^{-8}$ let rounding errors change a Kerr trajectory completely.
    relative_reg : bool, optional
        When `True` (default), scales `reg` relative to $\mathrm{Tr}(T) / \dim(T)$ so multi-mode
        $M \ge 4$ runs with `peak_normalized=True` stay scale-invariant and well-conditioned.
    preserve_trace : bool, optional
        If `True`, project $\dot{\boldsymbol{\theta}}$ onto $\sum_i \dot{c}_i = 0$.
    peak_normalized : bool, optional
        If `True`, integrate the weights $c_i e^{\frac{1}{2}\boldsymbol{\beta}_i^{\mathsf{T}}\Sigma_i^{-1}\boldsymbol{\beta}_i}$
        in place of $c_i$, which bounds the pair integrals of components with large imaginary centers.
    integrator : str, optional
        ``"rk4"`` (JIT `lax.scan` 4th-order Runge–Kutta with trace retraction after each step),
        or adaptive ``"dopri5"`` / ``"tsit5"`` (`diffrax.Dopri5` / `diffrax.Tsit5`, saved by dense output).
    rtol, atol : float, optional
        Adaptive tolerances when ``integrator`` is ``"dopri5"`` or ``"tsit5"``.
    max_steps : int, optional
        Maximum adaptive steps when ``integrator`` is ``"dopri5"`` or ``"tsit5"``.
    throw : bool, optional
        If `False`, an integration that reaches `max_steps` returns infinite parameters from there on
        instead of raising an error.
    observe : callable, optional
        Optional pure-JAX observable callback `state -> PyTree` evaluated at saved times.

    Returns
    -------
    tuple[WignerGaussianSum, Array, Any]
        Final state, saved time array `ts` of shape `(n_save + 1,)`, and stacked
        observable trajectory (or `None` if `observe is None`).
    """
    if integrator not in ("rk4", "dopri5", "tsit5"):
        raise ValueError(f"Unknown integrator {integrator!r}; expected 'rk4', 'dopri5', or 'tsit5'.")
    ts, trajectory = _trajectory(
        state0,
        _couplings(spec),
        t_final,
        dt,
        n_save=n_save,
        sub_steps=max(1, math.ceil(t_final / n_save / dt)) if integrator == "rk4" else 1,
        integrator=integrator,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        throw=bool(throw),
        reg=reg,
        relative_reg=bool(relative_reg),
        preserve_trace=bool(preserve_trace),
        peak_normalized=bool(peak_normalized),
    )

    def state_of(theta: Array) -> WignerGaussianSum:
        return _unpack(state0, theta, peak_normalized)

    observed = None if observe is None else jax.vmap(lambda theta: observe(state_of(theta)))(trajectory)
    return state_of(trajectory[-1]), ts, observed


__all__ = [
    "KerrLatticeSpec",
    "evolve_wigner_vmg",
    "vmg_metric_and_force",
    "vmg_tdvp_rhs",
]
