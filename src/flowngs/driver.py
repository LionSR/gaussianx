"""Deterministic drivers. Variational geometry belongs to the state, not the loop."""

from dataclasses import dataclass
from typing import ClassVar

import jax

from .dynamics import rk4_step


def _integrate(state, rhs, H, dt, n_iter, *args):
    def step(_, y):
        z = rk4_step(rhs, y, dt, H, *args)
        return z.retract() if hasattr(z, "retract") else z

    return jax.lax.fori_loop(0, n_iter, step, state)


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
        if self._real_time and not hasattr(state, "real_time_rhs"):
            raise TypeError("This variational manifold does not implement real time.")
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
        state, H = self.variational_state, self.hamiltonian
        if n_iter == 0:
            return state
        if hasattr(state, "evolution_state"):
            state = state.evolution_state(H, real_time=self._real_time)
        rhs = (
            type(state).real_time_rhs
            if self._real_time
            else type(state).imaginary_time_rhs
        )
        run = _run_donating if donate else _run
        args = (self.T,) if isinstance(self, FreeEnergy) else ()
        return run(state, rhs, H, self.dt, n_iter, *args)


class RealTime[S](_Driver[S]):
    """Isospectral flow in real time."""

    __slots__ = ()
    _real_time = True


class ImaginaryTime[S](_Driver[S]):
    """Imaginary time on the pure variational manifold."""

    __slots__ = ()


@dataclass(frozen=True, slots=True, eq=False)
class FreeEnergy[S](_Driver[S]):
    """Fixed-temperature descent, starting strictly inside the mixed manifold."""

    T: float

    def __post_init__(self):
        _Driver.__post_init__(self)
        if self.T <= 0:
            raise ValueError("Use ImaginaryTime for a pure state at T=0.")
        if not self.variational_state.is_mixed_interior():
            raise ValueError(
                "Free-energy descent requires a strictly mixed starting state."
            )
