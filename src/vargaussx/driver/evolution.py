"""Deterministic drivers. Variational geometry belongs to the state, not the loop."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar, NamedTuple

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
    _sample_path,
    _sample_path_t,
    _stationary,
    _validate_integrator,
    _validate_integrator_t,
)


def evolve(rhs, state, H, dt, n_iter: int, *args, integrator: str = "rk4"):
    """Pure vmap/jit-safe autonomous evolution entry point (no host syncs)."""
    _validate_integrator(integrator)
    return _run(state, rhs, H, dt, n_iter, *args, integrator=integrator)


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


def _hamiltonian_flow(t, state, args):
    H, _ = args
    return state.real_time_rhs(H)


def _descent(t, state, args):
    H, _, *params = args
    return state.imaginary_time_rhs(H, *params)


class StationaryPoint[S](NamedTuple):
    """Projected stationary point, not a certificate of a global minimum."""

    state: S
    steps: int
    residual: float


@dataclass(frozen=True, slots=True, eq=False)
class _Driver[S]:
    hamiltonian: object
    variational_state: S
    dt: float
    principle: str = field(default="auto", kw_only=True)
    conserve: tuple = field(default=(), kw_only=True)
    track_phase: bool = field(default=False, kw_only=True)
    integrator: str = field(default="rk4", kw_only=True)
    _real_time: ClassVar[bool] = False

    def __post_init__(self):
        H, state = self.hamiltonian, self.variational_state
        raw_state = state.state if isinstance(state, PhasedState) else state
        if self.dt <= 0:
            raise ValueError("Use a positive integration step.")
        _validate_integrator(self.integrator)
        if raw_state.sector != H.sector:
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
        if getattr(H, "pure_only", False) and (
            isinstance(self, FreeEnergy) or not raw_state.is_pure()
        ):
            raise TypeError("This Hamiltonian reduction assumes a pure state.")

    def run(self, n_iter: int, *, donate: bool = False) -> S:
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
        run = _run_donating if donate else _run
        return run(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            n_iter,
            *self._args(),
            integrator=self.integrator,
        )

    def trajectory[O](
        self,
        n_iter: int,
        observe: Callable[[S, object, S], O],
        *,
        stride: int = 1,
        retract_every: int = 0,
        retract_fn=None,
    ) -> tuple[S, O]:
        """Return the last state and a PyTree of observables at steps 0, stride, …, n_iter.

        Pass a pure JAX function `observe(state, H, initial)` returning arrays.
        The callback is static; use its arguments instead of capturing large
        device arrays. Only observations acquire a leading time axis. A single
        compiled scan runs n_iter / stride intervals. No history of full states
        is kept unless the callback itself returns them.
        """
        if stride < 1 or n_iter < 0 or n_iter % stride:
            raise ValueError(
                "n_iter must be a nonnegative multiple of positive stride."
            )
        state = self._initial_state()
        return _sample_path(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            n_iter // stride,
            stride,
            observe,
            *self._args(),
            integrator=self.integrator,
            retract_every=retract_every,
            retract_fn=retract_fn,
        )

    def diffeqsolve(self, solver, *, t1, **options):
        """Integrate from 0 to t1 with Diffrax, returning its native Solution.

        Use the driver's dt as dt0. Supply the Diffrax solver, step-size
        controller, SaveAt and other options directly. For SaveAt.fn the
        arguments are (H, initial_state[, T]); use this dynamic initial
        state for overlaps rather than capturing large arrays in closures.

        Requires the solvers extra. Charts requiring a retraction after
        every accepted step are unsupported: dense output is not a retraction.
        """
        try:
            import diffrax
        except ImportError as exc:
            raise ImportError(
                "diffeqsolve requires Diffrax; install with `pip install 'VarGaussX[solvers]'`."
            ) from exc

        state = self._initial_state()
        if _needs_retraction(state):
            raise TypeError(
                "This chart requires a per-step retraction; use run or trajectory."
            )
        rhs = self._rhs(state)

        def field(t, y, args):
            H, _, *params = args
            return rhs(y, H, *params)

        return diffrax.diffeqsolve(
            diffrax.ODETerm(field),
            solver,
            t0=0.0,
            t1=t1,
            dt0=self.dt,
            y0=state,
            args=(self.hamiltonian, state, *self._args()),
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
        conserve = self.conserve
        real_time = self._real_time

        def _base_rhs(raw, H, *params):
            if not use_geom:
                return raw.real_time_rhs(H) if real_time else raw.imaginary_time_rhs(H, *params)

            x0, restore = real_chart(raw)

            def objective(x):
                st = restore(x)
                E = H.energy(st)
                if params:
                    return E - params[0] * st.entropy()
                return E

            dE = jax.grad(objective)(x0)
            geom = raw.tangent_geometry()
            f_im = raw.imaginary_force(H) if principle == "mclachlan" else None
            constraints = None
            if conserve:
                cols = []
                for obs in conserve:
                    fn = obs.energy if hasattr(obs, "energy") else obs
                    cols.append(jax.grad(lambda x, _f=fn: _f(restore(x)))(x0))
                constraints = jnp.stack(cols, axis=-1)
            xdot = project_flow(
                geom, dE, principle=principle, f_im=f_im, constraints=constraints
            )
            return restore(xdot)

        if not use_phase:
            return _base_rhs

        def _phased_rhs(phased: PhasedState, H, *params):
            raw = phased.state
            d_raw = _base_rhs(raw, H, *params)
            xdot = real_chart(d_raw)[0]
            A_conn = raw.berry_connection()
            gauge = (
                raw.gauge_connection(d_raw) if hasattr(raw, "gauge_connection") else 0.0
            )
            dphi = berry_phase_rhs(A_conn, xdot, H.energy(raw), gauge_connection=gauge)
            return PhasedState(d_raw, dphi)

        return _phased_rhs

    def _args(self):
        return ()

    def _initial_state(self):
        state = self.variational_state
        if isinstance(state, PhasedState):
            inner = (
                state.state.evolution_state(self.hamiltonian, real_time=self._real_time)
                if hasattr(state.state, "evolution_state")
                else state.state
            )
            return PhasedState(inner, state.phase)
        if hasattr(state, "evolution_state"):
            state = state.evolution_state(self.hamiltonian, real_time=self._real_time)
        if self.track_phase:
            return PhasedState(state, jnp.zeros((), dtype=jnp.float64))
        return state


class RealTime[S](_Driver[S]):
    """Isospectral flow in real time."""

    __slots__ = ()
    _real_time = True


class ImaginaryTime[S](_Driver[S]):
    """Imaginary time on the pure variational manifold."""

    __slots__ = ()


class _Relaxation[S](_Driver[S]):
    __slots__ = ()

    def solve(self, *, tol: float, max_steps: int) -> StationaryPoint[S]:
        """Stop on the infinity norm of the projected velocity in chart coordinates."""
        state = self._initial_state()
        result, i, residual = _stationary(
            state,
            self._rhs(state),
            self.hamiltonian,
            self.dt,
            tol,
            max_steps,
            *self._args(),
            integrator=self.integrator,
        )
        i, residual = jax.device_get((i, residual))
        if not residual <= tol:
            raise RuntimeError(
                f"{type(self).__name__} failed after {i} steps: residual={residual:.3g}."
            )
        return StationaryPoint(result, int(i), float(residual))


@dataclass(frozen=True, slots=True, eq=False)
class GroundState[S](_Relaxation[S]):
    """Run pure imaginary-time projection or Riemannian Cayley-BB to stationarity."""

    method: str = field(default="flow", kw_only=True)
    normal_only: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if self.method not in ("flow", "cayley_bb"):
            raise ValueError(
                f"Unknown GroundState method {self.method!r}; expected 'flow' or 'cayley_bb'."
            )
        _Driver.__post_init__(self)
        if self.method == "cayley_bb" and not hasattr(self.variational_state, "Gamma_f"):
            raise TypeError(
                "GroundState(method='cayley_bb') requires a pure FermionGaussian state."
            )

    def solve(self, *, tol: float, max_steps: int) -> StationaryPoint[S]:
        if self.method == "cayley_bb":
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
                raise RuntimeError(
                    f"GroundState(method='cayley_bb') failed after {int(steps)} steps: "
                    f"residual={float(residual):.3g}."
                )
            return StationaryPoint(sol.x, int(steps), float(residual))
        return super().solve(tol=tol, max_steps=max_steps)


@dataclass(frozen=True, slots=True, eq=False)
class FreeEnergy[S](_Relaxation[S]):
    """Fixed-temperature descent, starting strictly inside the mixed manifold."""

    T: float

    def _args(self):
        return (self.T,)

    def __post_init__(self):
        _Driver.__post_init__(self)
        if self.T <= 0:
            raise ValueError("Use ImaginaryTime for a pure state at T=0.")
        if not self.variational_state.is_mixed_interior():
            raise ValueError(
                "Free-energy descent requires a strictly mixed starting state."
            )
