"""Deterministic drivers. Variational geometry belongs to the state, not the loop."""

from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import jax

from .dynamics import max_abs, rk4_step


def _step(rhs, state, dt, args, *, velocity=None):
    z = rk4_step(rhs, state, dt, *args, k1=velocity)
    return z.retract() if hasattr(z, "retract") else z


def _integrate(state, rhs, H, dt, n_iter, *args):
    return jax.lax.fori_loop(
        0, n_iter, lambda _, y: _step(rhs, y, dt, (H, *args)), state
    )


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
        if not hasattr(state, method):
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
        rhs = (
            type(state).real_time_rhs
            if self._real_time
            else type(state).imaginary_time_rhs
        )
        run = _run_donating if donate else _run
        return run(state, rhs, self.hamiltonian, self.dt, n_iter, *self._args())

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
