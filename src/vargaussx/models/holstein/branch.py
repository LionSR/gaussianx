"""Checked stationary roots of the checkerboard chart and their order labels.

Continuation for two_sublattice: a matrix-free Newton search with exact
derivatives of the equations, then an independent test of the raw residual.
A root is a stationary point. It is neither a minimum nor a selected phase.
Use x64 on CPU. Fillings are per spin and energies per site.
"""

from fractions import Fraction
from math import ceil
from typing import Literal

import jax

from ... import dynamics, solvers
from . import two_sublattice as two
from .model import Model

type Root = tuple[two.State, jax.Array | float]
type Coordinate = Literal["filling", "rho_s", "mu"]

ORDERS = ("rho_s", "Delta_0", "Delta_pi")


def _at_mu(x, model, T, target):
    state, mu = x
    return two.fixed_fields(state, model, T, mu), target - mu


_EQUATIONS = {
    "filling": two.at_filling,
    "rho_s": two.at_charge_order,
    "mu": _at_mu,
}


@jax.jit
def _measure(x, model, T):
    state, mu = x
    _, residual, gap = two.correction(state, model, T, mu)
    obs = two.observables(state, model, T, mu)
    keys = ("filling", *ORDERS, "free_energy")
    return dict(mu=mu, residual=residual, gap=gap, **{k: obs[k] for k in keys})


def measure(x: Root, model: Model, T: float) -> dict[str, float]:
    r"""Raw residual, fermion gap, and the scalar observables of `(state, mu)` at chemical potential $\mu$."""
    return {k: float(v) for k, v in jax.device_get(_measure(x, model, T)).items()}


def root(
    x: Root,
    model: Model,
    T: float,
    target: float,
    *,
    coordinate: Coordinate = "filling",
    atol: float = 1e-11,
    raw_atol: float = 1e-9,
    max_steps: int = 35,
) -> tuple[Root, dict[str, float]]:
    r"""Continue `(state, mu)` to a root with one scalar coordinate held at `target`.

    The coordinate is `'filling'`, the signed staggered density `'rho_s'`, or
    `'mu'`. All fields and $\mu$ are free; no external source is applied. Require
    the preconditioned equations within `atol`, the raw Bloch field and
    $\lambda$-gradient residual within `raw_atol`, the coordinate within `atol` and, at
    $T = 0$, a nonzero gap. Return the root and its measurements, with the
    number of Newton steps as `'steps'`. A failed search or check raises.
    """
    x, steps = solvers.root(
        _EQUATIONS[coordinate], x, model, T, target, atol=atol, max_steps=max_steps
    )
    row = measure(x, model, T)
    if not (
        row["residual"] < raw_atol
        and abs(row[coordinate] - target) < atol
        and (T > 0 or row["gap"] > raw_atol)
    ):
        raise RuntimeError(
            f"g={model.g} {T=} {coordinate}={target}: invalid root {row}"
        )
    return x, {**row, "steps": steps}


def order(row: dict[str, float], tol: float = 1e-7) -> str:
    r"""Label measurements `'normal'`, `'SC'`, `'CDW'`, or `'mixed'` by nonzero orders.

    Charge order means $|\rho_s| > \text{tol}$ and pairing $|\Delta_0| > \text{tol}$. The label
    describes one stationary point; it does not select a thermodynamic phase.
    """
    charge = abs(row["rho_s"]) > tol
    paired = abs(row["Delta_0"]) > tol
    return ("normal", "SC", "CDW", "mixed")[2 * charge + paired]


@jax.jit
def warm_start(
    state: two.State, model: Model, T: float, mu: float, steps: int = 100
) -> two.State:
    r"""Apply damped field updates at fixed $\mu$, as a warm start only.

    Unlike a root search this moves away from an unstable symmetric point,
    so it also probes whether a small seeded order grows or decays. The
    result is generally not stationary: follow it with `root`.
    """
    return dynamics.fixed_point(two.correction, state, 0.6, 0.0, steps, model, T, mu)[0]


def follow(
    x: Root,
    model: Model,
    T: float,
    target: float,
    to: tuple[float, float],
    *,
    step: tuple[float, float] = (0.05, 0.01),
    coordinate: Coordinate = "filling",
    max_jump: float = 0.05,
    halvings: int = 6,
) -> tuple[Root, Model, dict[str, float]]:
    r"""Continue a root along the straight segment to coupling and temperature `to`.

    Start from a root of `model` at $T$ and take substeps no longer than
    `step` in $(g, T)$. Shift the trial $\mu$ by the change of $-2g^2/\omega_b$. Halve a
    substep when the search fails or an order in `ORDERS` moves by more than
    `max_jump`, at most `halvings` times. At the smallest substep a failed
    search raises, but a converged jump is accepted: the family has ended or
    merged, and the returned measurements show which root was reached.
    Return the root, the model at the final coupling, and its measurements.
    """
    start = model.g, T
    pieces = max(
        1,
        *(ceil(abs(b - a) / h - 1e-9) for a, b, h in zip(start, to, step, strict=True)),
    )
    done, size, floor = (
        Fraction(0),
        Fraction(1, pieces),
        Fraction(1, pieces << halvings),
    )
    row = measure(x, model, T)
    while done < 1:
        s = min(Fraction(1), done + size)
        g, t = (
            b if s == 1 else a + float(s) * (b - a)
            for a, b in zip(start, to, strict=True)
        )
        trial = x[0], x[1] + 2 * (model.g**2 - g**2) / model.omega_b
        moved = model._replace(g=g)
        try:
            y, new = root(trial, moved, t, target, coordinate=coordinate)
        except RuntimeError:
            if size <= floor:
                raise
            size /= 2
            continue
        if size > floor and max(abs(new[k] - row[k]) for k in ORDERS) > max_jump:
            size /= 2
            continue
        x, model, row, done = y, moved, new, s
    return x, model, row
