"""Deterministic time-evolution drivers in real and imaginary time.

Each variational state defines its own tangent geometry and retraction, which
the integration loop queries.
"""

from collections.abc import Callable
from copy import replace
from dataclasses import dataclass, field
from functools import partial
import inspect
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from .. import dynamics, minimizers
from ..geometry.phase import PhasedState, berry_phase_rhs, needs_retraction
from ..geometry.projection import project_flow
from ..geometry.tangent import real_chart
from ..vqs.gaussian import FermionGaussian
from ..vqs.matter_backend import is_traced


def _path(
    state,
    H,
    t0,
    dt,
    counts,
    stride,
    reference,
    args,
    *,
    rhs,
    observe,
    timed: bool,
    integrator: str,
    retract_every: int,
    retract_fn,
):
    """Run `len(counts)` intervals of `counts[i]` steps through `dynamics.record_steps`.

    `rhs(y, t, H, *args)` when `timed`, else `rhs(y, H, *args)`. Step `k` starts at
    `t0 + k dt`. With `retract_every > 0`, `retract_fn` (default `state.retract()`) runs
    after every `retract_every * stride` steps. `observe` is `None` (no samples),
    `observe(y, t, H, reference)` when `timed`, or `observe(y, H, reference)`.
    """
    if retract_fn is None and hasattr(state, "retract"):
        retract_fn = type(state).retract
    periodic = retract_every > 0 and retract_fn is not None
    rhs_t = rhs if timed else (lambda y, _t, *a: rhs(y, *a))

    def step(carry, _):
        y, k = carry
        y = dynamics.step(integrator, rhs_t, y, t0 + k * dt, dt, H, *args)
        if periodic:
            y = jax.lax.cond((k + 1) % (retract_every * stride) == 0, retract_fn, lambda x: x, y)
        return y, k + 1

    def sample(carry):
        y, k = carry
        if observe is None:
            return None
        if timed:
            return observe(y, t0 + k * dt, H, reference)
        return observe(y, H, reference)

    start = (state, jnp.zeros((), jnp.int32))
    (last, _), samples = dynamics.record_steps(step, start, None, sample, counts=counts)
    return last, samples


# Only the unbound tangent method or hashable RHS descriptor, observer and integrator options
# are static. A bound method would capture the initial state, embedding arrays in the
# executable and defeating reuse; the number of steps per interval is traced.
_STATIC = ("rhs", "observe", "timed", "integrator", "retract_every", "retract_fn")
_run = jax.jit(_path, static_argnames=_STATIC)
_run_donating = jax.jit(_path, static_argnames=_STATIC, donate_argnums=0)


def _real_velocity(R, H):
    def energy(x):
        return H.energy(FermionGaussian.from_real_majorana_block(x))

    A = -2 * jax.grad(getattr(H, "real_block_energy", energy))(R)
    return A - (R @ A.T) @ R


def _real_polish(R):
    # Two Newton-Schulz steps. The error in orthogonality is squared
    # at each step when R is close to the orthogonal group.
    def step(x):
        return 1.5*x - 0.5*(x @ x.T) @ x
    return step(step(R))


def _real_spin_polish(R):
    S = jnp.repeat(jnp.array([1, -1], dtype=R.dtype), len(R) // 2)
    x = _real_polish(R)
    return (x + S[:, None] * x.T * S[None, :]) / 2


@partial(jax.jit, static_argnames=("conserve_imbalance",))
def relax_real_fermions(
    state: FermionGaussian, H, *, dt: float, tol: float, max_steps: int,
    conserve_imbalance: bool = False,
):
    r"""Imaginary-time relaxation on real pure Gaussian states.

    The energy must be invariant under complex conjugation. In a real
    Majorana block $R$ the full covariance equation reduces to
    $\dot R=A-RA^T R$, $A=-2\nabla_R E$. The second term accounts for
    the orthogonality constraint. Integrate with fourth-order Runge–Kutta
    and restore orthogonality by two Newton–Schulz steps at each update.

    When both the input covariance and the Hamiltonian commute with the
    spin imbalance, set `conserve_imbalance=True` to retain the symmetry
    even at unstable stationary points. In this sector $R=S R^T S$, where
    $S$ is $+1$ on down spins and $-1$ on up spins.

    Return the final state, total energy and maximum absolute entry of
    the Majorana velocity in a SolveResult. A large step can take the
    matrix outside the convergence region of the polar iteration. Check
    both the residual and the final orthogonality defect. The objective
    is undefined (`nan`) if the input is mixed, the final block has lost
    orthogonality or the requested spin constraint fails.
    """
    R0 = state.real_majorana_block
    if R0.ndim != 2:
        raise ValueError("Pass one pure state or vmap the solver.")
    if conserve_imbalance and len(R0) % 2:
        raise ValueError("An even number of spin orbitals is required.")

    threshold = 100 * jnp.finfo(R0.dtype).eps * len(R0)

    def defect(x):
        return jnp.max(jnp.abs(x @ x.T - jnp.eye(len(x), dtype=x.dtype)))

    def energy(x):
        out = FermionGaussian.from_real_majorana_block(x)
        valid = state.is_pure() & (defect(x) <= threshold)
        if conserve_imbalance:
            block = FermionGaussian.from_spin_block(state.spin_block)
            valid &= jnp.max(jnp.abs(state.Gamma_f - block.Gamma_f)) <= threshold
            valid &= jnp.abs(jnp.trace(state.spin_block - out.spin_block)) <= threshold * len(x)
        return jnp.where(valid, H.energy(out), jnp.nan)

    problem = replace(
        minimizers.ManifoldProblem.from_state(energy, R0),
        flow_fn=lambda x: _real_velocity(x, H),
    )
    solver = minimizers.ImaginaryTimeFlow(
        dt, tol, max_steps,
        retract_every=1, retract_fn=_real_spin_polish if conserve_imbalance else _real_polish,
    )
    result = minimizers.minimize(problem, R0, solver)
    return replace(
        result,
        value=FermionGaussian.from_real_majorana_block(result.value),
        aux={"orthogonality": defect(result.value)},
    )


@dataclass(frozen=True, slots=True)
class _GeometricRhs:
    """Hashable static callable descriptor for geometric/phased TDVP RHS.

    Replaces per-call Python closures in `_Driver._rhs` so repeated `.run()`,
    `.trajectory()`, and `.solve()` calls hit the XLA executable cache with
    zero recompilation.
    """

    use_geom: bool
    use_phase: bool
    principle: str
    conserve_static: tuple
    has_T: bool
    n_conserve_dyn: int
    real_time: bool

    def _eval_base(self, raw, H, *params):
        T_params = params[:1] if self.has_T else ()
        dyn_obs = params[1:] if self.has_T else params

        if not self.use_geom:
            return (
                raw.real_time_rhs(H)
                if self.real_time
                else raw.imaginary_time_rhs(H, *T_params)
            )

        x0, restore = real_chart(raw)

        def objective(x):
            st = restore(x)
            E = H.energy(st)
            if T_params:
                return E - T_params[0] * st.entropy()
            return E

        dE = jax.grad(objective)(x0)
        geom = raw.tangent_geometry()
        f_im = raw.imaginary_force(H) if self.principle == "mclachlan" else None
        constraints = None
        all_conserve = (*self.conserve_static, *dyn_obs)
        if all_conserve:
            cols = []
            for obs in all_conserve:
                fn = obs.energy if hasattr(obs, "energy") else obs
                cols.append(jax.grad(lambda x, _f=fn: _f(restore(x)))(x0))
            constraints = jnp.stack(cols, axis=-1)
        xdot = project_flow(
            geom, dE, principle=self.principle, f_im=f_im, constraints=constraints
        )
        return restore(xdot)

    def __call__(self, state, H, *params):
        if not self.use_phase:
            return self._eval_base(state, H, *params)
        raw = state.state
        d_raw = self._eval_base(raw, H, *params)
        xdot = real_chart(d_raw)[0]
        A_conn = raw.berry_connection()
        gauge = (
            raw.gauge_connection(d_raw) if hasattr(raw, "gauge_connection") else 0.0
        )
        dphi = berry_phase_rhs(A_conn, xdot, H.energy(raw), gauge_connection=gauge)
        return PhasedState(d_raw, dphi)


@dataclass(frozen=True, slots=True)
class _CallableTimeRhs:
    """Hashable static wrapper evaluating a non-PyTree callable `H_of_t(t)` inside `_step_t`."""

    base_rhs: Any
    hamiltonian_fn: Callable[[Any], Any]

    def __call__(self, state, t, _H_unused, *params):
        return self.base_rhs(state, self.hamiltonian_fn(t), *params)


@dataclass(frozen=True, slots=True)
class _PyTreeTimeRhs:
    """Hashable static wrapper evaluating a PyTree callable `H_of_t(t)` inside `_step_t`."""

    base_rhs: Any

    def __call__(self, state, t, H_callable, *params):
        return self.base_rhs(state, H_callable(t), *params)


@dataclass(frozen=True, slots=True)
class _TimeObserve:
    """Hashable static observer adapter for non-autonomous `RealTime.trajectory`."""

    observe: Callable
    hamiltonian_fn: Callable[[Any], Any] | None
    pass_t: bool

    def __call__(self, state, t, H_dyn, initial):
        H_t = H_dyn(t) if self.hamiltonian_fn is None else self.hamiltonian_fn(t)
        if self.pass_t:
            return self.observe(state, t, H_t, initial)
        return self.observe(state, H_t, initial)


def _is_pytree_callable(obj: Any) -> bool:
    """Return True if `obj` is a registered JAX PyTree container (not an opaque leaf callable)."""
    return not jax.tree_util.treedef_is_leaf(jax.tree.structure(obj))


def _observe_accepts_time(observe: Callable) -> bool:
    """Return True if `observe` expects 4 positional arguments `(state, t, H_t, initial)`."""
    try:
        sig = inspect.signature(observe)
    except (TypeError, ValueError):
        return False
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(pos_params) == 4


def _fails(test) -> bool:
    """Return True if a test of the input fails. Values that `jit`, `vmap` or `lax.map` trace cannot be tested."""
    return not is_traced(test) and not test


def _sectors_compatible(state_sector: object, op_sector: object) -> bool:
    """Return True if a state in `state_sector` can evolve under an operator in `op_sector`."""
    if state_sector == op_sector:
        return True
    if state_sector == "spin_fermion" and op_sector == "fermion":
        return True
    if isinstance(state_sector, tuple) and isinstance(op_sector, tuple):
        return len(state_sector) == len(op_sector) and all(
            _sectors_compatible(s, o) for s, o in zip(state_sector, op_sector, strict=True)
        )
    return False


@dataclass(frozen=True, slots=True, eq=False)
class _Driver[S]:
    hamiltonian: object
    variational_state: S
    dt: float = 0.05
    principle: str = field(default="auto", kw_only=True)
    conserve: tuple = field(default=(), kw_only=True)
    track_phase: bool = field(default=False, kw_only=True)
    integrator: str = field(default="rk4", kw_only=True)
    t0: float = field(default=0.0, kw_only=True)
    _real_time: ClassVar[bool] = False

    @property
    def _is_time_dependent(self) -> bool:
        return callable(self.hamiltonian) and not hasattr(self.hamiltonian, "energy")

    def _probe_hamiltonian(self):
        return self.hamiltonian(self.t0) if self._is_time_dependent else self.hamiltonian

    def __post_init__(self):
        state = self.variational_state
        raw_state = state.state if isinstance(state, PhasedState) else state
        if _fails(self.dt > 0):
            raise ValueError("Use a positive integration step.")
        if self._is_time_dependent:
            if not self._real_time:
                raise TypeError(
                    "Time-dependent callable hamiltonian H(t) is only supported for RealTime drivers."
                )
        dynamics.stepper(self.integrator)
        H = self._probe_hamiltonian()
        if not _sectors_compatible(raw_state.sector, H.sector):
            raise TypeError(f"{type(H).__name__} requires the {H.sector} sector.")
        if self.principle == "auto" and not self.conserve:
            method = "real_time_rhs" if self._real_time else "imaginary_time_rhs"
            if not hasattr(raw_state, method) or (
                self._real_time and not getattr(raw_state, "supports_real_time", True)
            ):
                mode = "real time" if self._real_time else "imaginary time"
                raise TypeError(f"This variational manifold does not implement {mode}.")
        else:
            if not hasattr(raw_state, "tangent_geometry"):
                raise TypeError(
                    f"principle={self.principle!r} / conserve requires state.tangent_geometry()."
                )
            if self.principle == "mclachlan" and not hasattr(raw_state, "imaginary_force"):
                raise TypeError(
                    "McLachlan TDVP requires Tier-2 state.imaginary_force(H); "
                    "refusing to silently fall back to Lagrangian TDVP."
                )
        if self.track_phase and not self._real_time:
            raise ValueError("track_phase=True is only supported for RealTime drivers.")
        if getattr(H, "pure_only", False) and (isinstance(self, FreeEnergy) or _fails(raw_state.is_pure())):
            raise TypeError("This Hamiltonian reduction assumes a pure state.")

    def _split_conserve(self) -> tuple[tuple, tuple]:
        if not self.conserve:
            return (), ()
        static_obs: list = []
        dyn_obs: list = []
        for obs in self.conserve:
            leaves = jax.tree.leaves(obs)
            has_arr = any(isinstance(x, jax.Array) for x in leaves)
            if has_arr:
                dyn_obs.append(obs)
            else:
                try:
                    hash(obs)
                except TypeError:
                    dyn_obs.append(obs)
                else:
                    static_obs.append(obs)
        return tuple(static_obs), tuple(dyn_obs)

    def _dynamic_args(self) -> tuple:
        _, dyn_obs = self._split_conserve()
        return (*self._args(), *dyn_obs)

    def _time_dispatch(self, state):
        """Return `(rhs_t, H_dyn, H_static_fn)` for non-autonomous `RealTime(H_of_t, ...)`."""
        base_rhs = self._rhs(state)
        if _is_pytree_callable(self.hamiltonian):
            return _PyTreeTimeRhs(base_rhs), self.hamiltonian, None
        return _CallableTimeRhs(base_rhs, self.hamiltonian), None, self.hamiltonian

    def _record(
        self, counts, stride, observe, *, reference=None, donate=False, retract_every=0, retract_fn=None
    ):
        state = self._initial_state()
        if self._is_time_dependent:
            rhs, H, H_static_fn = self._time_dispatch(state)
            if observe is not None:
                observe = _TimeObserve(
                    observe=observe,
                    hamiltonian_fn=H_static_fn,
                    pass_t=_observe_accepts_time(observe),
                )
        else:
            rhs, H = self._rhs(state), self.hamiltonian
        return (_run_donating if donate else _run)(
            state,
            H,
            self.t0,
            self.dt,
            counts,
            stride,
            state if reference is None else reference,
            self._dynamic_args(),
            rhs=rhs,
            observe=observe,
            timed=self._is_time_dependent,
            integrator=self.integrator,
            retract_every=retract_every,
            retract_fn=retract_fn,
        )

    def run(
        self,
        n_iter: int,
        *,
        donate: bool = False,
        retract_every: int = 0,
        retract_fn=None,
    ) -> S:
        """Return the final state. With donate=True the input is consumed.

        Only donate uniquely owned state buffers. Do not reuse the driver,
        initial state or any other references to its leaves after donation.
        Hamiltonian buffers are never marked for donation. The number of steps is
        traced, so runs of different lengths share one executable.
        """
        if n_iter < 0:
            raise ValueError("n_iter must be nonnegative.")
        if n_iter == 0:
            return self.variational_state
        counts = jnp.full((1,), n_iter, jnp.int32)
        return self._record(
            counts, 1, None, donate=donate, retract_every=retract_every, retract_fn=retract_fn
        )[0]

    def trajectory[O](
        self,
        n_iter: int,
        observe: Callable[..., O],
        *,
        stride: int = 1,
        reference=None,
        retract_every: int = 0,
        retract_fn=None,
    ) -> tuple[S, O]:
        """Return the last state and a PyTree of observables at steps 0, stride, …, n_iter.

        Pass a pure JAX function `observe(state, H, initial)` (or
        `observe(state, t, H_t, initial)` for time-dependent `RealTime(H_of_t, ...)`)
        returning arrays. The callback is static; use its arguments instead of
        capturing large device arrays. `reference`, by default the initial state, is
        passed as `initial`; pass the original initial state to continue an overlap
        across chunks. Only observations acquire a leading time axis. A single compiled
        scan runs `n_iter / stride` intervals; `retract_every` counts intervals.
        """
        if stride < 1 or n_iter < 0 or n_iter % stride:
            raise ValueError(
                "n_iter must be a nonnegative multiple of positive stride."
            )
        counts = jnp.full((n_iter // stride,), stride, jnp.int32)
        return self._record(
            counts,
            stride,
            observe,
            reference=reference,
            retract_every=retract_every,
            retract_fn=retract_fn,
        )

    def diffeqsolve(self, solver, *, t1, **options):
        """Integrate from `t0` (default `0.0`) to `t1` with Diffrax, returning its native `Solution`.

        Uses the driver's `dt` as `dt0` and `dynamics.diffeqsolve`. Supply the Diffrax
        solver, step-size controller, `SaveAt`, and other options directly. For
        `SaveAt.fn`, the dynamic `args` tuple is `(H, initial_state[, T])`; use
        `initial_state` from `args` for overlap calculations instead of capturing large
        arrays in closures.

        Requires the `solvers` optional dependency. Variational charts that
        require a per-step manifold retraction are unsupported because Diffrax
        dense output interpolates in ambient Euclidean coordinates without
        applying retractions.
        """
        state = self._initial_state()
        if needs_retraction(state):
            raise TypeError(
                "This chart requires a per-step retraction; use run or trajectory."
            )
        if self._is_time_dependent:
            rhs, H, _ = self._time_dispatch(state)
        else:
            base, H = self._rhs(state), self.hamiltonian

            def rhs(y, _t, H, *params):
                return base(y, H, *params)

        def field(y, t, H, _initial, *params):
            return rhs(y, t, H, *params)

        return dynamics.diffeqsolve(
            field,
            state,
            self.t0,
            t1,
            self.dt,
            H,
            state,
            *self._dynamic_args(),
            solver=solver,
            **options,
        )

    def _rhs(self, state):
        use_geom = self.principle != "auto" or bool(self.conserve)
        use_phase = self.track_phase or isinstance(state, PhasedState)
        if not use_geom and not use_phase:
            return (
                type(state).real_time_rhs
                if self._real_time
                else type(state).imaginary_time_rhs
            )

        principle = (
            ("lagrangian" if self._real_time else "imaginary_time")
            if self.principle == "auto"
            else self.principle
        )
        conserve_static, conserve_dyn = self._split_conserve()
        return _GeometricRhs(
            use_geom=use_geom,
            use_phase=use_phase,
            principle=principle,
            conserve_static=conserve_static,
            has_T=bool(self._args()),
            n_conserve_dyn=len(conserve_dyn),
            real_time=self._real_time,
        )

    def _args(self):
        return ()

    def _initial_state(self):
        state = self.variational_state
        H_probe = self._probe_hamiltonian()
        if isinstance(state, PhasedState):
            inner = (
                state.state.evolution_state(H_probe, real_time=self._real_time)
                if hasattr(state.state, "evolution_state")
                else state.state
            )
            return PhasedState(inner, state.phase)
        if hasattr(state, "evolution_state"):
            state = state.evolution_state(H_probe, real_time=self._real_time)
        if self.track_phase:
            return PhasedState(state, jnp.zeros((), dtype=jnp.float64))
        return state


class RealTime[S](_Driver[S]):
    """Isospectral flow in real time, supporting autonomous `H` and non-autonomous `H(t)`."""

    __slots__ = ()
    _real_time = True


class ImaginaryTime[S](_Driver[S]):
    """Imaginary time on the pure variational manifold.

    For the ground state, use `minimizers.minimize(H, state, "flow")`.
    """

    __slots__ = ()


@dataclass(frozen=True, slots=True, eq=False)
class FreeEnergy[S](_Driver[S]):
    """Free-energy descent at fixed temperature, starting strictly inside the mixed manifold.

    For the minimum, use `minimizers.minimize(H, state, "flow", T=T)`.
    """

    T: float = 0.0

    def _args(self):
        return (self.T,)

    def __post_init__(self):
        _Driver.__post_init__(self)
        if _fails(self.T > 0):
            raise ValueError("Use ImaginaryTime for a pure state at T=0.")
        if _fails(self.variational_state.is_mixed_interior()):
            raise ValueError(
                "Free-energy descent requires a strictly mixed starting state."
            )
