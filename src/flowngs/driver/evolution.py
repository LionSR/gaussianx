"""Deterministic drivers. Variational geometry belongs to the state, not the loop."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import jax

from ._loops import _run, _run_donating, _sample_path, _stationary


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
