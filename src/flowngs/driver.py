"""Fixed-step deterministic drivers. The state defines the projected equations."""

from dataclasses import dataclass
from functools import partial

import jax

from .dynamics import rk4_step


@partial(jax.jit, static_argnames=("rhs",))
def _run(rhs, state, H, dt, T, n_iter):
    def step(_, y):
        z = rk4_step(rhs, y, dt, H, T)
        return z.retract() if hasattr(z, "retract") else z

    initial = state.evolution_state() if hasattr(state, "evolution_state") else state
    return jax.lax.fori_loop(0, n_iter, step, initial)


def _real(state, H, T):
    return state.real_time_rhs(H)


def _imaginary(state, H, T):
    return state.imaginary_time_rhs(H, T)


@dataclass(frozen=True)
class _Driver:
    hamiltonian: object
    variational_state: object
    dt: float

    def __post_init__(self):
        H = self.hamiltonian
        sector = getattr(H, "sector", None)
        if sector is not None and self.variational_state.sector != sector:
            raise TypeError(f"{type(H).__name__} requires the {sector} sector.")
        if getattr(H, "pure_only", False) and not self.variational_state.is_pure():
            raise TypeError("This Hamiltonian reduction assumes a pure state.")
        if self.dt <= 0:
            raise ValueError("Use a positive integration step.")


class RealTime(_Driver):
    """Real time at fixed Hamiltonian. For the parity and LLP frames use pure inputs."""

    def run(self, n_iter):
        if not hasattr(self.variational_state, "real_time_rhs"):
            raise TypeError("This variational manifold does not implement real time.")
        return _run(
            _real, self.variational_state, self.hamiltonian, self.dt, None, n_iter
        )


class ImaginaryTime(_Driver):
    """Imaginary time on the pure Gaussian manifold."""

    def run(self, n_iter):
        return _run(
            _imaginary, self.variational_state, self.hamiltonian, self.dt, None, n_iter
        )


@dataclass(frozen=True)
class FreeEnergy(_Driver):
    """Fixed-T projection for strictly mixed Gaussian references only."""

    T: float

    def run(self, n_iter):
        if getattr(self.hamiltonian, "pure_only", False):
            raise TypeError("This Hamiltonian reduction assumes a pure state.")
        if not self.variational_state.is_mixed_interior():
            raise ValueError(
                "Free-energy descent requires a strictly mixed starting state."
            )
        if self.T <= 0:
            raise ValueError("Use ImaginaryTime for a pure state at T=0.")
        return _run(
            _imaginary,
            self.variational_state,
            self.hamiltonian,
            self.dt,
            self.T,
            n_iter,
        )
