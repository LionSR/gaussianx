"""Deterministic time-evolution and relaxation drivers.

Each variational state defines its own tangent geometry and retraction, which
the integration loop queries.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from .. import minimizers
from .._compat import replace
from ..results import SolveResult
from ..geometry.phase import PhasedState, berry_phase_rhs
from ..geometry.projection import project_flow
from ..geometry.tangent import real_chart
from ..vqs.gaussian import FermionGaussian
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

_VALID_RELAX_SOLVERS = ("flow", "lbfgs")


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
    both the residual and the final orthogonality defect.
    """
    R0 = state.real_majorana_block
    if R0.ndim != 2:
        raise ValueError("Pass one pure state or vmap the solver.")
    if conserve_imbalance and len(R0) % 2:
        raise ValueError("An even number of spin orbitals is required.")
    R, steps, _ = relax_stationary(
        _real_velocity, R0, H, dt, tol, max_steps,
        retract_every=1, retract_fn=_real_spin_polish if conserve_imbalance else _real_polish,
    )
    out = FermionGaussian.from_real_majorana_block(R)
    velocity = jnp.max(jnp.abs(_real_velocity(R, H)))
    identity = jnp.eye(len(R), dtype=R.dtype)
    defect = jnp.max(jnp.abs(R @ R.T - identity))
    energy = H.energy(out)
    ok = state.is_pure() & (velocity <= tol) & jnp.isfinite(energy)
    threshold = 100 * jnp.finfo(R.dtype).eps * len(R)
    ok &= defect <= threshold
    if conserve_imbalance:
        block = FermionGaussian.from_spin_block(state.spin_block)
        ok &= jnp.max(jnp.abs(state.Gamma_f - block.Gamma_f)) <= threshold
        ok &= jnp.abs(jnp.trace(state.spin_block - out.spin_block)) <= threshold * len(R)
    return SolveResult(out, velocity, steps, ok, energy, aux={"orthogonality":defect})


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

    def _solve_with_minimizer(self, *, tol: float, max_steps: int) -> SolveResult:
        state = self._initial_state()
        args = self._args()
        res = minimizers.minimize(
            self.hamiltonian,
            state,
            solver=self.solver,
            T=args[0] if args else None,
            normal_only=isinstance(self, GroundState) and self.normal_only,
            tol=tol,
            max_steps=max_steps,
        )
        steps, residual, converged = jax.device_get(
            (res.steps, res.residual, res.converged)
        )
        return replace(
            res, steps=int(steps), residual=float(residual), converged=bool(converged)
        )

    def solve(self, *, tol: float, max_steps: int) -> SolveResult:
        r"""Find a stationary point via flow integration (`solver='flow'`) or a pluggable minimizer.

        Returns an unchecked `SolveResult` whose `value` is the final state; call
        `checked()` to raise if it did not converge. Flow integration leaves
        `objective` as `None`.
        """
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
        return SolveResult(result, float(residual), int(i), bool(residual <= tol))


@dataclass(frozen=True, slots=True, eq=False)
class GroundState[S](_Relaxation[S]):
    r"""Find a stationary pure state by imaginary-time flow or minimization.

    For `solver="lbfgs"`, `normal_only=True` restricts the solve to rotations
    of the one-body density of a number-conserving fermionic state.
    """

    normal_only: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        _Relaxation.__post_init__(self)
        if self.normal_only:
            if self.solver != "lbfgs" and not isinstance(self.solver, minimizers.LBFGS):
                raise ValueError("normal_only requires L-BFGS.")
            if not isinstance(self.variational_state, FermionGaussian):
                raise TypeError("normal_only requires a FermionGaussian state.")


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
