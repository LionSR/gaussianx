"""Deterministic drivers. Variational geometry belongs to the state, not the loop."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp

from .dynamics import max_abs, rk4_step


def _hamiltonian_flow(t, state, args):
    H, _ = args
    return state.real_time_rhs(H)


def _descent(t, state, args):
    H, _, *params = args
    return state.imaginary_time_rhs(H, *params)


def _step(rhs, state, dt, args, *, velocity=None):
    z = rk4_step(rhs, state, dt, *args, k1=velocity)
    return z.retract() if hasattr(z, "retract") else z


def _integrate(state, rhs, H, dt, n_iter, *args):
    return jax.lax.fori_loop(
        0, n_iter, lambda _, y: _step(rhs, y, dt, (H, *args)), state
    )


@jax.jit(static_argnames=("rhs", "observe", "count"))
def _sample_path(state, rhs, H, dt, count, stride, observe, *args):
    # The first sample is at t=0. Only the current state and the values
    # returned by observe need to survive the scan, not all covariances.
    def record(y, _):
        y = _integrate(y, rhs, H, dt, stride, *args)
        return y, observe(y, H, state)

    first = observe(state, H, state)
    last, samples = jax.lax.scan(record, state, length=count)
    series = jax.tree.map(
        lambda a, b: jnp.concatenate((jnp.asarray(a)[None], b)), first, samples
    )
    return last, series


class StationaryPoint[S](NamedTuple):
    """Projected stationary point, not a certificate of a global minimum."""

    state: S
    steps: int
    residual: float


@jax.jit(static_argnames="rhs")
def _stationary(state, rhs, H, dt, tol, max_steps, *args):
    def running(carry):
        _, i, v = carry
        return (i < max_steps) & (max_abs(v) > tol)

    def advance(carry):
        y, i, v = carry
        y = _step(rhs, y, dt, (H, *args), velocity=v)
        return y, i + 1, rhs(y, H, *args)

    init = (state, 0, rhs(state, H, *args))
    state, i, velocity = jax.lax.while_loop(running, advance, init)
    return state, i, max_abs(velocity)


# Only the unbound tangent method is static. A bound method would capture
# the initial state, embedding arrays in the executable and defeating reuse.
_run = jax.jit(_integrate, static_argnames="rhs")
_run_donating = jax.jit(_integrate, static_argnames="rhs", donate_argnums=0)


@dataclass(frozen=True, slots=True, eq=False)
class _Driver[S]:
    hamiltonian: object
    variational_state: S
    dt: float
    _real_time: ClassVar[bool] = False

    def __post_init__(self):
        H, state = self.hamiltonian, self.variational_state
        if self.dt <= 0:
            raise ValueError("Use a positive integration step.")
        if state.sector != H.sector:
            raise TypeError(f"{type(H).__name__} requires the {H.sector} sector.")
        method = "real_time_rhs" if self._real_time else "imaginary_time_rhs"
        if not hasattr(state, method) or (
            self._real_time and not getattr(state, "supports_real_time", True)
        ):
            mode = "real time" if self._real_time else "imaginary time"
            raise TypeError(f"This variational manifold does not implement {mode}.")
        if getattr(H, "pure_only", False) and (
            isinstance(self, FreeEnergy) or not state.is_pure()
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
            state, self._rhs(state), self.hamiltonian, self.dt, n_iter, *self._args()
        )

    def trajectory[O](
        self, n_iter: int, observe: Callable[[S, object, S], O], *, stride: int = 1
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
        import diffrax

        state = self._initial_state()
        if hasattr(state, "retract"):
            raise TypeError(
                "This chart requires a per-step retraction; use run or trajectory."
            )
        field = _hamiltonian_flow if self._real_time else _descent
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
        return (
            type(state).real_time_rhs
            if self._real_time
            else type(state).imaginary_time_rhs
        )

    def _args(self):
        return ()

    def _initial_state(self):
        state = self.variational_state
        if hasattr(state, "evolution_state"):
            return state.evolution_state(self.hamiltonian, real_time=self._real_time)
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
            type(state).imaginary_time_rhs,
            self.hamiltonian,
            self.dt,
            tol,
            max_steps,
            *self._args(),
        )
        i, residual = jax.device_get((i, residual))
        if not residual <= tol:
            raise RuntimeError(
                f"{type(self).__name__} failed after {i} steps: residual={residual:.3g}."
            )
        return StationaryPoint(result, int(i), float(residual))


class GroundState[S](_Relaxation[S]):
    """Run pure imaginary-time projection to a specified stationarity tolerance."""

    __slots__ = ()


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
