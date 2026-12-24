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


def _metric_and_force(
    like: WignerGaussianSum, theta: Array, couplings: dict[str, Any], peak_normalized: bool
) -> tuple[Array, Array]:
    """Metric `(P, P)` and force `(P,)` at the packed parameters `theta`, from derivatives of the pair integrals."""
    options = {"hilbert_schmidt": True, "peak_normalized": peak_normalized}

    def component(row: Array) -> tuple[Array, Array, Array]:
        one = like.unpack_per_component(row[None])
        return one.c[0], one.alpha[0] + 1j * one.beta[0], one.covariances()[0]

    def real_pair(integral, row_a: Array, row_b: Array) -> Array:
        """Integral over the product of the real parts of two components."""
        c_a, mu_a, S_a = component(row_a)
        c_b, mu_b, S_b = component(row_b)
        # Real covariances give Re[f(mu_a^*, mu_b)] = Re[f(mu_a, mu_b^*)]. The generator is even under
        # xi -> -xi, so even parity only adds the images -mu_b. Mapping over the images traces f once.
        images, weight = [mu_b, mu_b.conj()], 0.5
        if like.even_parity:
            images, weight = images + [-mu for mu in images], 1.0
        values = jax.vmap(lambda mu: integral(mu_a, S_a, mu, S_b).real)(jnp.stack(images))
        return c_a * c_b * weight * jnp.sum(values)

    def pairs(f):
        """`f` at every pair of rows."""
        return jax.vmap(jax.vmap(f, in_axes=(None, 0)), in_axes=(0, None))

    overlap = partial(real_pair, partial(wigner.pair_overlap, **options))
    generator = partial(real_pair, partial(wigner.liouvillian_pair, **couplings, **options))
    T = pairs(jax.jacfwd(jax.grad(overlap), argnums=1))(theta, theta)
    T = T.transpose((0, 2, 1, 3)).reshape((theta.size, theta.size))
    V = jax.grad(lambda rows: jnp.sum(pairs(generator)(rows, theta)))(theta)
    return 0.5 * (T + T.T), V.ravel()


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
    T, V = _metric_and_force(like, theta, couplings, peak_normalized)
    if relative_reg:
        reg = reg * jnp.maximum(jnp.trace(T) / len(T), 1e-30)
    factor = jax.scipy.linalg.cho_factor(T + reg * jnp.eye(len(T)), lower=True)
    if not preserve_trace:
        return jax.scipy.linalg.cho_solve(factor, V).reshape(theta.shape)
    # The velocity is orthogonal to the gradient of the trace, which adds one right-hand side and a Lagrange multiplier.
    a = jax.grad(lambda x: jnp.sum(_unpack(like, x, peak_normalized).c))(theta).ravel()
    u, w = jax.scipy.linalg.cho_solve(factor, jnp.stack([V, a], axis=1)).T
    overlap = a @ w
    multiplier = (a @ u) / jnp.where(jnp.abs(overlap) > 1e-30, overlap, 1.0)
    return (u - multiplier * w).reshape(theta.shape)


@partial(
    jax.jit,
    static_argnames=(
        "n_save", "sub_steps", "integrator", "max_steps", "relative_reg", "preserve_trace", "peak_normalized"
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
        options = {"rtol": rtol, "atol": atol, "max_steps": max_steps}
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
    return _metric_and_force(state, state.pack_per_component(), _couplings(spec), False)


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

    The options are those of `evolve_wigner_vmg`. Solves $(T + \lambda_{\mathrm{eff}} I)\dot{\boldsymbol{\theta}} = \mathbf{V}$ via Cholesky
    factorization (with scale-invariant $\lambda_{\mathrm{eff}} = \mathrm{reg}\cdot\mathrm{Tr}(T)/\dim(T)$
    when `relative_reg=True`), and when `preserve_trace=True` applies the exact rank-1 KKT
    projection onto $\sum_{i=1}^{N_{\mathrm{G}}} \dot{c}_i = 0$ so $\mathrm{Tr}\,\hat{\rho}(t) \equiv 1$
    is conserved to machine precision.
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
