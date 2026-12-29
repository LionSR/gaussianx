"""Verified stationary roots of `two_sublattice` and their order labels.

A matrix-free Newton search with exact derivatives finds a root next to its
start, and an independent evaluation checks the raw residual. Roots are
stationary points whose local stability and thermodynamic phase selection must
be assessed separately. Use `x64`; fillings are per spin and energies are per
site.
"""

from typing import Literal

import jax

from ... import solvers
from . import two_sublattice as two
from .model import Model

type Root = tuple[two.State, jax.Array | float]


def _at_mu(x, model, T, target):
    state, mu = x
    return two.fixed_fields(state, model, T, mu), target - mu


_EQUATIONS = {"filling": two.at_filling, "mu": _at_mu}


@jax.jit
def _measure(x, model, T):
    state, mu = x
    _, residual, gap = two.correction(state, model, T, mu)
    obs = two.observables(state, model, T, mu)
    keys = "filling", "rho_s", "Delta_0", "Delta_pi", "free_energy"
    return {"mu": mu, "residual": residual, "gap": gap} | {k: obs[k] for k in keys}


def root(
    x: Root,
    model: Model,
    T: float,
    target: float,
    *,
    coordinate: Literal["filling", "mu"] = "filling",
    atol: float = 1e-11,
    raw_atol: float = 1e-9,
    max_steps: int = 100,
) -> tuple[Root, dict[str, float]]:
    r"""Move `(state, mu)` to a stationary root at which the filling per spin or $\mu$ equals `target`.

    Convergence requires the preconditioned residual and the error of the
    coordinate to lie within `atol`, the raw Bloch-field and
    $\lambda$-gradient residual to lie within `raw_atol`, and (at $T = 0$) the
    fermion gap to exceed `raw_atol`. Returns `(root, measurements)` with the
    number of Newton iterations stored under `'steps'`, and raises
    `RuntimeError` if the search or any check fails. A search usually takes
    about 10 steps, but several times as many where two branches meet and the
    equations are nearly singular.
    """
    x, steps = solvers.root(_EQUATIONS[coordinate], x, model, T, target, atol=atol, max_steps=max_steps)
    row = {name: float(value) for name, value in jax.device_get(_measure(x, model, T)).items()}
    if not (
        row["residual"] < raw_atol
        and abs(row[coordinate] - target) < atol
        and (T > 0 or row["gap"] > raw_atol)
    ):
        raise RuntimeError(f"g={model.g} {T=} {coordinate}={target}: invalid root {row}")
    return x, {**row, "steps": steps}


def order(row: dict[str, float], tol: float = 1e-7) -> str:
    r"""Classify a stationary point as `'normal'`, `'SC'`, `'CDW'`, or `'mixed'` from its order parameters.

    Charge order corresponds to $|\rho_s| > \text{tol}$ and pairing to
    $|\Delta_0| > \text{tol}$. This classification applies to the given
    stationary point independently of thermodynamic phase stability.
    """
    charge = abs(row["rho_s"]) > tol
    paired = abs(row["Delta_0"]) > tol
    return ("normal", "SC", "CDW", "mixed")[2 * charge + paired]
