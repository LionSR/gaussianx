"""Deterministic time-evolution and relaxation drivers.

Each variational state defines its own tangent geometry and retraction, which
the integration loop queries.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp

from .. import minimizers
from ..geometry.phase import PhasedState, berry_phase_rhs
from ..geometry.projection import project_flow
from ..geometry.tangent import real_chart
from ._loops import (
    _needs_retraction,
    _run,
    _run_donating,
    _run_t,
    _run_t_donating,
    _sample_path,
    _sample_path_t,
    _stationary,
    _validate_integrator,
    _validate_integrator_t,
)

_VALID_RELAX_SOLVERS = (
    "flow",
    "riemannian_bb",
    "riemannian_armijo",
    "rcg",
    "lbfgs",
)


def evolve(
    rhs,
    state,
    H,
    dt,
    n_iter: int,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Pure vmap/jit-safe autonomous evolution entry point (no host syncs)."""
    _validate_integrator(integrator)
    return _run(
        state,
        rhs,
        H,
        dt,
        n_iter,
        *args,
        integrator=integrator,
        retract_every=retract_every,
        retract_fn=retract_fn,
    )


def sample_path(
    rhs,
    state,
    H,
    dt,
    n_iter: int,
    observe,
    *args,
    stride: int = 1,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Pure vmap/jit-safe autonomous trajectory scan for `rhs(state, H, *args)`.

    Evaluates `observe(state, H, initial)` at `n_iter // stride + 1` sample steps
    `0, stride, ..., n_iter`.
    """
    if stride < 1 or n_iter < 0 or n_iter % stride:
        raise ValueError(
            "n_iter must be a nonnegative multiple of positive stride."
        )
    _validate_integrator(integrator)
    return _sample_path(
        state,
        rhs,
        H,
        dt,
        n_iter // stride,
        stride,
        observe,
        *args,
        integrator=integrator,
        retract_every=retract_every,
        retract_fn=retract_fn,
    )


def sample_path_t(
    rhs,
    state,
    H,
    dt,
    n_iter: int,
    observe,
    *args,
    stride: int = 1,
    t0: float = 0.0,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Pure vmap/jit-safe non-autonomous trajectory scan for `rhs(state, t, H, *args)`.

    Evaluates `observe(state, t, H, initial)` at `n_iter // stride + 1` sample
    times `t0, t0 + stride * dt, ..., t0 + n_iter * dt`.
    """
    if stride < 1 or n_iter < 0 or n_iter % stride:
        raise ValueError(
            "n_iter must be a nonnegative multiple of positive stride."
        )
    _validate_integrator_t(integrator)
    return _sample_path_t(
        state,
        rhs,
        H,
        t0,
        dt,
        n_iter // stride,
        stride,
        observe,
        *args,
        integrator=integrator,
        retract_every=retract_every,
        retract_fn=retract_fn,
    )


def relax_stationary(
    rhs,
    state,
    H,
    dt,
    tol: float,
    max_steps: int,
    *args,
    integrator: str = "rk4",
    retract_every: int = 0,
    retract_fn=None,
):
    """Pure vmap/jit-safe relaxation returning (state, steps, residual)."""
    _validate_integrator(integrator)
    return _stationary(
        state,
        rhs,
        H,
        dt,
        tol,
        max_steps,
        *args,
        integrator=integrator,
        retract_every=retract_every,
        retract_fn=retract_fn,
    )


class StationaryPoint[S](NamedTuple):
    """Stationary point of the projected flow (local stationarity only; does not certify a global minimum)."""

    state: S
    steps: int
    residual: float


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

    def _uses_flow_rhs(self) -> bool:
        return True

    def __post_init__(self):
        state = self.variational_state
        raw_state = state.state if isinstance(state, PhasedState) else state
        if self.dt <= 0:
            raise ValueError("Use a positive integration step.")
        if self._is_time_dependent:
            if not self._real_time:
                raise TypeError(
                    "Time-dependent callable hamiltonian H(t) is only supported for RealTime drivers."
                )
            _validate_integrator_t(self.integrator)
        else:
            _validate_integrator(self.integrator)
        H = self._probe_hamiltonian()
        if not _sectors_compatible(raw_state.sector, H.sector):
            raise TypeError(f"{type(H).__name__} requires the {H.sector} sector.")
        if self._uses_flow_rhs():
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
        if getattr(H, "pure_only", False) and (
            isinstance(self, FreeEnergy) or not raw_state.is_pure()
        ):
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
        Hamiltonian buffers are never marked for donation.
        """
        if n_iter < 0:
            raise ValueError("n_iter must be nonnegative.")
        if n_iter == 0:
            return self.variational_state
        state = self._initial_state()
        if self._is_time_dependent:
            rhs_t, H_dyn, _ = self._time_dispatch(state)
            run_t = _run_t_donating if donate else _run_t
            return run_t(
                state,
                rhs_t,
                H_dyn,
                self.t0,
                self.dt,
                n_iter,
                *self._dynamic_args(),
                integrator=self.integrator,
                retract_every=retract_every,
                retract_fn=retract_fn,
            )
        run = _run_donating if donate else _run
        return run(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            n_iter,
            *self._dynamic_args(),
            integrator=self.integrator,
            retract_every=retract_every,
            retract_fn=retract_fn,
        )

    def trajectory[O](
        self,
        n_iter: int,
        observe: Callable[..., O],
        *,
        stride: int = 1,
        retract_every: int = 0,
        retract_fn=None,
    ) -> tuple[S, O]:
        """Return the last state and a PyTree of observables at steps 0, stride, …, n_iter.

        Pass a pure JAX function `observe(state, H, initial)` (or
        `observe(state, t, H_t, initial)` for time-dependent `RealTime(H_of_t, ...)`)
        returning arrays. The callback is static; use its arguments instead of
        capturing large device arrays. Only observations acquire a leading time
        axis. A single compiled scan runs `n_iter / stride` intervals.
        """
        if stride < 1 or n_iter < 0 or n_iter % stride:
            raise ValueError(
                "n_iter must be a nonnegative multiple of positive stride."
            )
        state = self._initial_state()
        if self._is_time_dependent:
            rhs_t, H_dyn, H_static_fn = self._time_dispatch(state)
            obs_adapter = _TimeObserve(
                observe=observe,
                hamiltonian_fn=H_static_fn,
                pass_t=_observe_accepts_time(observe),
            )
            return _sample_path_t(
                state,
                rhs_t,
                H_dyn,
                self.t0,
                self.dt,
                n_iter // stride,
                stride,
                obs_adapter,
                *self._dynamic_args(),
                integrator=self.integrator,
                retract_every=retract_every,
                retract_fn=retract_fn,
            )
        return _sample_path(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            n_iter // stride,
            stride,
            observe,
            *self._dynamic_args(),
            integrator=self.integrator,
            retract_every=retract_every,
            retract_fn=retract_fn,
        )

    def diffeqsolve(self, solver, *, t1, **options):
        """Integrate from `t0` (default `0.0`) to `t1` with Diffrax, returning its native `Solution`.

        Uses the driver's `dt` as `dt0`. Supply the Diffrax solver, step-size
        controller, `SaveAt`, and other options directly. For `SaveAt.fn`, the
        dynamic `args` tuple is `(H, initial_state[, T])`; use `initial_state`
        from `args` for overlap calculations instead of capturing large arrays
        in closures.

        Requires the `solvers` optional dependency. Variational charts that
        require a per-step manifold retraction are unsupported because Diffrax
        dense output interpolates in ambient Euclidean coordinates without
        applying retractions.
        """
        try:
            import diffrax
        except ImportError as exc:
            raise ImportError(
                "diffeqsolve requires Diffrax; install with `pip install 'gaussianx[solvers]'`."
            ) from exc

        state = self._initial_state()
        if _needs_retraction(state):
            raise TypeError(
                "This chart requires a per-step retraction; use run or trajectory."
            )
        if self._is_time_dependent:
            rhs_t, H_dyn, _ = self._time_dispatch(state)

            def field(t, y, args):
                H, _, *params = args
                return rhs_t(y, t, H, *params)

            args_val = (H_dyn, state, *self._dynamic_args())
        else:
            rhs = self._rhs(state)

            def field(t, y, args):
                H, _, *params = args
                return rhs(y, H, *params)

            args_val = (self.hamiltonian, state, *self._dynamic_args())

        return diffrax.diffeqsolve(
            diffrax.ODETerm(field),
            solver,
            t0=self.t0,
            t1=t1,
            dt0=self.dt,
            y0=state,
            args=args_val,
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
    """Imaginary time on the pure variational manifold."""

    __slots__ = ()


def _validate_relax_solver(solver: str | minimizers.AbstractMinimizer) -> None:
    if isinstance(solver, minimizers.AbstractMinimizer):
        return
    if not isinstance(solver, str):
        raise TypeError(
            f"Expected solver name or AbstractMinimizer, got {type(solver).__name__}."
        )
    if solver not in _VALID_RELAX_SOLVERS:
        raise ValueError(
            f"Unknown solver {solver!r}; expected one of {_VALID_RELAX_SOLVERS} "
            "or an AbstractMinimizer instance."
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Relaxation[S](_Driver[S]):
    solver: str | minimizers.AbstractMinimizer = field(default="flow", kw_only=True)
    retract_every: int = field(default=0, kw_only=True)
    retract_fn: Any = field(default=None, kw_only=True)

    def _uses_flow_rhs(self) -> bool:
        return self.solver == "flow"

    def __post_init__(self):
        _validate_relax_solver(self.solver)
        _Driver.__post_init__(self)

    def _build_minimizer(self, tol: float, max_steps: int) -> minimizers.AbstractMinimizer:
        if isinstance(self.solver, minimizers.AbstractMinimizer):
            return self.solver
        if self.solver == "riemannian_bb":
            return minimizers.RiemannianBB(
                tol=tol, max_steps=max_steps, alpha0=self.dt
            )
        if self.solver == "riemannian_armijo":
            return minimizers.RiemannianArmijo(
                tol=tol,
                max_steps=max_steps,
                dt=self.dt,
                dt_max=max(2.0, 4.0 * self.dt),
            )
        if self.solver == "rcg":
            return minimizers.RiemannianCG(
                gtol=tol, max_steps=max_steps, alpha0=self.dt
            )
        if self.solver == "lbfgs":
            return minimizers.LBFGS(gtol=tol, max_steps=max_steps)
        raise ValueError(f"Unsupported minimizer solver {self.solver!r}.")

    def _solve_with_minimizer(self, *, tol: float, max_steps: int) -> StationaryPoint[S]:
        state = self._initial_state()
        T_args = self._args()
        T_val = T_args[0] if T_args else None
        solver_obj = self._build_minimizer(tol=tol, max_steps=max_steps)
        res = minimizers.minimize(
            self.hamiltonian,
            state,
            solver=solver_obj,
            T=T_val,
            tol=tol,
            max_steps=max_steps,
        )
        steps, residual, converged = jax.device_get(
            (res.steps, res.residual, res.converged)
        )
        if not bool(converged):
            raise RuntimeError(
                f"{type(self).__name__}(solver={self.solver!r}) failed after {int(steps)} steps: "
                f"residual={float(residual):.3g}."
            )
        return StationaryPoint(res.value, int(steps), float(residual))

    def solve(self, *, tol: float, max_steps: int) -> StationaryPoint[S]:
        """Find a stationary point via flow integration (`solver='flow'`) or a pluggable minimizer."""
        if self.solver != "flow":
            return self._solve_with_minimizer(tol=tol, max_steps=max_steps)
        state = self._initial_state()
        result, i, residual = _stationary(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            tol,
            max_steps,
            *self._dynamic_args(),
            integrator=self.integrator,
            retract_every=self.retract_every,
            retract_fn=self.retract_fn,
        )
        i, residual = jax.device_get((i, residual))
        if not residual <= tol:
            raise RuntimeError(
                f"{type(self).__name__} failed after {i} steps: residual={residual:.3g}."
            )
        return StationaryPoint(result, int(i), float(residual))


@dataclass(frozen=True, slots=True, eq=False)
class GroundState[S](_Relaxation[S]):
    """Run pure imaginary-time flow or a pluggable Riemannian / quasi-Newton minimizer to stationarity."""

    method: str = field(default="flow", kw_only=True)
    normal_only: bool = field(default=False, kw_only=True)

    def _uses_flow_rhs(self) -> bool:
        return self.solver == "flow" and self.method == "flow"

    def __post_init__(self):
        if self.method not in ("flow", "cayley_bb"):
            raise ValueError(
                f"Unknown GroundState method {self.method!r}; expected 'flow' or 'cayley_bb'."
            )
        if self.method == "cayley_bb" and self.solver != "flow":
            raise ValueError(
                "Specify either `solver` or legacy `method='cayley_bb'`, not both."
            )
        _Relaxation.__post_init__(self)
        if self.method == "cayley_bb" and not hasattr(self.variational_state, "Gamma_f"):
            raise TypeError(
                "GroundState(method='cayley_bb') requires a pure FermionGaussian state."
            )

    def solve(self, *, tol: float, max_steps: int) -> StationaryPoint[S]:
        use_fermion_cayley = self.method == "cayley_bb" or (
            self.normal_only
            and self.solver == "riemannian_bb"
            and hasattr(self.variational_state, "Gamma_f")
        )
        if use_fermion_cayley:
            state = self._initial_state()
            sol = minimizers.fermion_cayley_bb(
                self.hamiltonian,
                state,
                alpha0=self.dt,
                tol=tol,
                max_steps=max_steps,
                normal_only=self.normal_only,
            )
            steps, residual, converged = jax.device_get(
                (sol.steps, sol.gradient, sol.converged)
            )
            if not bool(converged):
                label = (
                    "method='cayley_bb'"
                    if self.method == "cayley_bb"
                    else f"solver={self.solver!r}"
                )
                raise RuntimeError(
                    f"GroundState({label}) failed after {int(steps)} steps: "
                    f"residual={float(residual):.3g}."
                )
            return StationaryPoint(sol.x, int(steps), float(residual))
        return super().solve(tol=tol, max_steps=max_steps)


@dataclass(frozen=True, slots=True, eq=False)
class FreeEnergy[S](_Relaxation[S]):
    """Fixed-temperature descent or pluggable Riemannian minimization, starting strictly inside the mixed manifold."""

    T: float = 0.0

    def _args(self):
        return (self.T,)

    def __post_init__(self):
        _Relaxation.__post_init__(self)
        if self.T <= 0:
            raise ValueError("Use ImaginaryTime for a pure state at T=0.")
        if not self.variational_state.is_mixed_interior():
            raise ValueError(
                "Free-energy descent requires a strictly mixed starting state."
            )
