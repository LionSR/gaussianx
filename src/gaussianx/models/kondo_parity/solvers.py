"""Variational ground-state and real-time quench drivers for parity-decoupled impurity models."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ... import driver, minimizers
from ...minimizers import project_pure_fermion
from ...vqs import FermionGaussian
from .anderson import AndersonParityHamiltonian
from .d4 import D4BlockFermionState, D4SCKondoHamiltonian, solve_d4_ground
from .kondo import ParityKondoHamiltonian, TwoImpurityKondoHamiltonian


# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _RealFrameProxy:
    """Internal real-frame wrapper preserving `float64` purity during imaginary-time flow."""

    inner: object
    sector = "fermion"
    complex_frame = False

    def energy(self, state: FermionGaussian) -> Array:
        return self.inner.energy(state)


def solve_parity_ground(
    H: ParityKondoHamiltonian | AndersonParityHamiltonian | TwoImpurityKondoHamiltonian | D4SCKondoHamiltonian,
    init: FermionGaussian | D4BlockFermionState,
    *,
    dt: float = 0.05,
    tol: float = 1e-8,
    max_steps: int = 4000,
    retract_every: int = 200,
    method: str = "cayley_bb",
    raise_on_unconverged: bool = False,
) -> driver.StationaryPoint:
    r"""Relax `init` to a variational ground state of `H` via gaussianx imaginary-time TDVP.

    **Methods:**

    - `"cayley_bb"` (default): Barzilai–Borwein adaptive imaginary-time descent along
      exact connected Cayley geodesics (preserves purity and fermion parity identically
      with $10\times$–$100\times$ fewer RHS evaluations than fixed-step RK4).
    - `"rk4"`: fixed-step RK4 via `driver.relax_stationary` with optional periodic
      spectral re-projection (`retract_every`).

    When both `H` and `init` are purely real, uses a real-frame proxy (`float64`) so
    every step stays strictly block-off-diagonal in Majorana coordinates, unlocking
    the exact $O(m^3)$ SVD fast path and real BLAS GEMMs.
    """
    if isinstance(H, D4SCKondoHamiltonian):
        return solve_d4_ground(
            H,
            init,
            dt=dt,
            tol=tol,
            max_steps=max_steps,
            raise_on_unconverged=raise_on_unconverged,
        )

    is_real_problem = not jnp.iscomplexobj(init.Gamma_f) and not any(
        jnp.iscomplexobj(x) for x in jax.tree.leaves(H)
    )
    H_run = _RealFrameProxy(H) if is_real_problem else H
    state = init if is_real_problem else init.evolution_state(H, real_time=False)

    if method == "cayley_bb":
        res = minimizers.fermion_cayley_bb_jit(
            H_run,
            state,
            normal_only=False,
            tol=tol,
            max_steps=max_steps,
            alpha0=max(dt, 0.2),
            history=8,
            alpha_max=15.0,
        )
        sp = driver.StationaryPoint(res.x, int(res.steps), float(res.gradient))
        if raise_on_unconverged and sp.residual > tol:
            raise RuntimeError(
                f"solve_parity_ground(cayley_bb) did not reach tol={tol:.3g} in {sp.steps} steps "
                f"(residual={sp.residual:.3g})."
            )
        return sp

    if method != "rk4":
        raise ValueError(f"Unknown method {method!r}; expected 'cayley_bb' or 'rk4'.")

    rhs = type(state).imaginary_time_rhs
    ret_period = retract_every if (0 < retract_every < max_steps) else 0
    res_state, steps, residual = driver.relax_stationary(
        rhs,
        state,
        H_run,
        dt,
        tol,
        max_steps,
        retract_every=ret_period,
        retract_fn=project_pure_fermion,
    )
    if ret_period == 0:
        res_state = project_pure_fermion(res_state)
    steps, residual = jax.device_get((steps, residual))
    steps_i, res_f = int(steps), float(residual)
    if raise_on_unconverged and res_f > tol:
        raise RuntimeError(
            f"solve_parity_ground did not reach tol={tol:.3g} in {steps_i} steps "
            f"(residual={res_f:.3g})."
        )
    return driver.StationaryPoint(res_state, steps_i, res_f)


def evolve_parity_quench[O](
    H: ParityKondoHamiltonian | AndersonParityHamiltonian | TwoImpurityKondoHamiltonian,
    state0: FermionGaussian,
    dt: float,
    n_steps: int,
    observe: Callable[[FermionGaussian, object, FermionGaussian], O],
    *,
    stride: int = 1,
) -> tuple[FermionGaussian, O]:
    r"""Real-time quench evolution using gaussianx `driver.RealTime.trajectory`."""
    return driver.RealTime(H, state0, dt=dt).trajectory(n_steps, observe, stride=stride)


